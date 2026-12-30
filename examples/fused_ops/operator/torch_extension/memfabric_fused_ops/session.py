"""TP=2 FP16 矩阵乘与 inline reduce 的共享池会话。

在首次融合调用之前创建会话。Host 库、设备头与
AICPU kernel 使用同一次 MemFabric 构建的产物。两端按相同顺序调用，
同一会话的发射使用同一条流。对端读取的局部积隔轮复用，本端接收区在本轮完成后复用。
"""

import ctypes
import os
import threading

import torch
import torch_npu

from . import native_ops

# ---- 池契约（程序化导出，同源 op_kernel tiling.h 布局推导段） ----
POOL_FLOOR_BYTES = int(native_ops.pool_floor_bytes())
KERNEL_WIDTH = int(native_ops.kernel_width())
KERNEL_MAX_ROWS = int(native_ops.kernel_max_rows())
KERNEL_MIN_ROWS = int(native_ops.kernel_min_rows())
KERNEL_ROWS_ALIGN = int(native_ops.kernel_rows_align())

# ---- host I/O 通道尺寸（非池内布局；kernel 侧写出区上限） ----
# status：kernel 校验失败时写入的 64 位错误码，64 字节足够；
# trace：调度批次计时与诊断区，kernel 按 4096 字节（512 个 int64）封顶
# 写入，通道过小会造成越界写，大一点无害。
STATUS_BYTES = 64
TRACE_WORDS = 512

# 保留原有 64 MiB 默认分配，布局下限包含 SDK 的 SDMA 保留区。
DEFAULT_POOL_BYTES = max(64 << 20, POOL_FLOOR_BYTES)

_EPOCH_BASE = 1000
_SDMA_DATA_OP = 2  # smem_shm_create 的 dataOpType：SDMA 池
_RTLD_NOW = 0x2  # glibc：RTLD_NOW（ctypes 默认 RTLD_LAZY）


def _smem_lib_path() -> str:
    """定位 libmf_smem.so（MemFabric SDK 输出目录）。"""
    for root in (os.environ.get("MIXFABRIC_SDK_OUT", ""), "/usr/local/memfabric_hybrid"):
        if not root:
            continue
        for sub in ("smem/lib64", "aarch64-linux/lib64", "lib64"):
            p = os.path.join(root, sub, "libmf_smem.so")
            if os.path.exists(p):
                return p
    raise RuntimeError(
        "libmf_smem.so not found; set MIXFABRIC_SDK_OUT to the memfabric "
        "output root (containing smem/lib64/libmf_smem.so)"
    )


class _SmemApi:
    """memfabric smem 会话 API 的 ctypes 绑定。"""

    def __init__(self, so_path: str):
        self.lib = ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL | _RTLD_NOW)

        class SmemConfig(ctypes.Structure):
            _fields_ = [
                ("shmInitTimeout", ctypes.c_uint32),
                ("shmCreateTimeout", ctypes.c_uint32),
                ("controlOperationTimeout", ctypes.c_uint32),
                ("startConfigStoreServer", ctypes.c_bool),
                ("sdmaProducerMask", ctypes.c_uint16),
                ("flags", ctypes.c_uint32),
            ]

        self.SmemConfig = SmemConfig
        lib = self.lib
        lib.smem_init.argtypes = [ctypes.c_uint32]
        lib.smem_shm_config_init.argtypes = [ctypes.POINTER(SmemConfig)]
        lib.smem_shm_init.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint16,
            ctypes.POINTER(SmemConfig),
        ]
        lib.smem_shm_create.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.smem_shm_create.restype = ctypes.c_void_p
        lib.smem_shm_sdma_get_workspace.argtypes = [ctypes.c_void_p]
        lib.smem_shm_sdma_get_workspace.restype = ctypes.c_void_p
        lib.smem_shm_get_symmetric_size.argtypes = [ctypes.c_void_p]
        lib.smem_shm_get_symmetric_size.restype = ctypes.c_uint64
        lib.smem_shm_control_allgather.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        lib.smem_shm_control_barrier.argtypes = [ctypes.c_void_p]
        lib.smem_shm_destroy.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.smem_shm_uninit.argtypes = [ctypes.c_uint32]
        lib.smem_uninit.argtypes = []
        lib.smem_uninit.restype = None


class SmemSession:
    """smem 对称池会话：建池、几何校验、通道分配、epoch 内管、发射。

    一个进程一个会话（get_or_create 单例）；两侧 rank 各持一个进程，
    以相同分配序列各自建池。
    """

    _SESSION = None
    _SESSION_LOCK = threading.Lock()

    def __init__(
        self, device: int, rank: int, world_size: int = 2, store_url: str | None = None, pool_bytes: int | None = None
    ):
        if world_size != 2:
            raise ValueError("inline reduce requires exactly two ranks")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank {rank} out of range [0, {world_size})")
        self.device = int(device)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self._store_url = store_url or os.environ.get("SMEM_MM_310P3_STORE_URL", "tcp://127.0.0.1:8730")
        self._pool_bytes = DEFAULT_POOL_BYTES if pool_bytes is None else int(pool_bytes)
        if self._pool_bytes < POOL_FLOOR_BYTES:
            raise ValueError(
                f"pool_bytes={self._pool_bytes} below operator pool floor "
                f"{POOL_FLOOR_BYTES} (derived from the kernel layout)"
            )
        self._epoch = _EPOCH_BASE
        # 在会话内按行数缓存执行器，用于即时执行的 Prefill。
        reuse = os.getenv("PREFILL_REUSE_EXECUTOR", "1") == "1"
        self._plans = {} if reuse else None
        self._pool = None
        self._gva = 0
        self._peer_gva = 0
        self._symm = 0
        self._lock = threading.Lock()
        self._bootstrap()

    # ---- 生命周期 -------------------------------------------------------

    @classmethod
    def get_or_create(
        cls, device: int, rank: int, world_size: int = 2, store_url: str | None = None, pool_bytes: int | None = None
    ) -> "SmemSession":
        with cls._SESSION_LOCK:
            if cls._SESSION is None:
                cls._SESSION = cls(
                    device=device, rank=rank, world_size=world_size, store_url=store_url, pool_bytes=pool_bytes
                )
            return cls._SESSION

    def _bootstrap(self) -> None:
        import numpy as np  # 仅用于几何 allgather 的暂存缓冲

        # 库加载顺序纪律：先 libmf_smem.so、再 libascendcl.so，均
        # RTLD_NOW|RTLD_GLOBAL——与既有 m2 / serve 会话序列完全一致。
        api = _SmemApi(_smem_lib_path())
        self._api = api
        acl = ctypes.CDLL("libascendcl.so", mode=ctypes.RTLD_GLOBAL | _RTLD_NOW)
        self._acl = acl
        lib = api.lib

        rc = lib.smem_init(0)
        if rc != 0:
            raise RuntimeError(f"smem_init rc={rc}")
        cfg = api.SmemConfig()
        rc = lib.smem_shm_config_init(ctypes.byref(cfg))
        if rc != 0:
            raise RuntimeError(f"smem_shm_config_init rc={rc}")
        # rank 0 承担配置存储服务端角色，两端经 store_url 会合。
        cfg.startConfigStoreServer = self.rank == 0
        cfg.sdmaProducerMask = native_ops.producer_mask()
        rc = lib.smem_shm_init(self._store_url.encode(), self.world_size, self.rank, self.device, ctypes.byref(cfg))
        if rc != 0:
            raise RuntimeError(f"smem_shm_init rc={rc} (store_url={self._store_url})")

        base = ctypes.c_void_p()
        pool = lib.smem_shm_create(
            0, self.world_size, self.rank, self._pool_bytes, _SDMA_DATA_OP, 0, ctypes.byref(base)
        )
        if not pool or not base.value or not lib.smem_shm_sdma_get_workspace(pool):
            raise RuntimeError("SDMA pool not ready (orch deploy failed?)")
        self._pool = pool
        self._gva = base.value
        self._symm = lib.smem_shm_get_symmetric_size(pool)
        if self._symm < POOL_FLOOR_BYTES:
            raise RuntimeError(f"symmetric window {self._symm} below operator pool floor {POOL_FLOOR_BYTES}")

        # 首次使用前清零本端通知和各核序号。随后 allgather 确保对端也已就绪。
        acl.aclrtMemset.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t]
        size = native_ops.control_bytes()
        control = self._gva + self.rank * self._symm + native_ops.control_offset()
        rc = acl.aclrtMemset(control, size, 0, size)
        if rc:
            raise RuntimeError(f"reset inline-reduce control area rc={rc}")

        geo = np.zeros((self.world_size, 4), dtype=np.uint64)
        mine = np.array([self._gva, self._symm, 0, self._symm], dtype=np.uint64)
        rc = lib.smem_shm_control_allgather(pool, mine.ctypes.data, 32, geo.ctypes.data, 32 * self.world_size)
        if rc != 0:
            raise RuntimeError(f"geometry allgather rc={rc}")
        self._peer_gva = int(geo[1 - self.rank][0])
        # 对称窗口强校验：kernel 以 gva + symm*(1-rank) 推算对端池地址，
        # 两端窗口基址必须一致，否则对端地址推导全部失效。
        if self._peer_gva == 0 or int(geo[1 - self.rank][1]) != self._symm or self._peer_gva != self._gva:
            raise RuntimeError(f"peer geometry invalid (expected same-base symmetric window): {geo.tolist()}")

        # 通道缓冲在建池之后分配（保持“池是本会话首个设备分配”的时序）。
        dev = torch.device(f"npu:{self.device}")
        self._status = torch.zeros(STATUS_BYTES, dtype=torch.uint8, device=dev)
        self._trace = torch.zeros(TRACE_WORDS, dtype=torch.int64, device=dev)

    def barrier(self) -> None:
        """两端 rank 会合点（池控制操作，与 kernel 协议无关）。"""
        rc = self._api.lib.smem_shm_control_barrier(self._pool)
        if rc != 0:
            raise RuntimeError(f"smem_shm_control_barrier rc={rc}")

    def teardown(self) -> None:
        """排空并销毁池（幂等）。缺省此步则进程退出时 smem 库静态析构会
        core dump，因此会话退出前必须调用。
        """
        if self._pool is not None:
            self._api.lib.smem_shm_control_barrier(self._pool)
            if self._plans:
                torch.npu.current_stream(self.device).synchronize()
                self._plans.clear()
            self._api.lib.smem_shm_destroy(self._pool, 0)
            self._api.lib.smem_shm_uninit(0)
            self._api.lib.smem_uninit()
            self._pool = None
            SmemSession._SESSION = None

    # ---- 发射 -----------------------------------------------------------

    def launch(self, x: torch.Tensor, w_nz: torch.Tensor, rows: int, out: torch.Tensor = None) -> torch.Tensor:
        """发射一次融合调度批次（MatMul + AllReduce）。

        x：本 rank 激活 [rows, 2048] fp16 ND 连续；w_nz：本 rank 权重分片
        [2048, 2048] fp16（npu_format_cast(29) 的 NZ 物理布局）；
        out：预分配输出（缺省则分配）。返回写出 AllReduce 结果的 y。
        host epoch 保留用于诊断。通知序号由每次实际执行的 kernel 在设备上递增。
        """
        self._check_launch(x, w_nz, rows, out)
        if out is None:
            out = torch.empty(rows, KERNEL_WIDTH, dtype=torch.float16, device=x.device)
        with self._lock:
            self._epoch += 1
            epoch = self._epoch
            if self._plans is not None:
                plan = self._plans.get(rows)
                if plan is None:
                    plan = native_ops.PrefillPlan(
                        self._gva, self._symm, self._status.data_ptr(), self._trace.data_ptr(), self.rank, rows
                    )
                    self._plans[rows] = plan
                plan.submit(x, w_nz, out)
                return out
        # status 在创建会话时清零，设备端失败会停止当前 kernel 并保留错误码。
        torch_npu.npu_memfabric_matmul_all_reduce(
            x, w_nz, out, self._gva, self._symm, self._status.data_ptr(), self._trace.data_ptr(), self.rank, epoch, rows
        )
        return out

    def _check_launch(self, x, w_nz, rows, out) -> None:
        if x.device.index != self.device or w_nz.device != x.device or (out is not None and out.device != x.device):
            raise ValueError("projection tensors must be on the session device")
        if rows % KERNEL_ROWS_ALIGN != 0:
            raise ValueError(f"rows={rows} not {KERNEL_ROWS_ALIGN}-aligned")
        if not KERNEL_MIN_ROWS <= rows <= KERNEL_MAX_ROWS:
            raise ValueError(f"rows={rows} outside kernel range [{KERNEL_MIN_ROWS}, {KERNEL_MAX_ROWS}]")
        if x.dim() != 2 or x.shape[0] != rows or x.shape[1] != KERNEL_WIDTH:
            raise ValueError(f"x must be [rows={rows}, {KERNEL_WIDTH}], got {tuple(x.shape)}")
        if x.dtype != torch.float16 or not x.is_contiguous():
            raise ValueError(f"x dtype={x.dtype} contiguous={x.is_contiguous()}")
        if w_nz.dim() != 2 or tuple(w_nz.shape) != (KERNEL_WIDTH, KERNEL_WIDTH):
            raise ValueError(f"w_nz must be [{KERNEL_WIDTH}, {KERNEL_WIDTH}], got {tuple(w_nz.shape)}")
        if w_nz.dtype != torch.float16:
            raise ValueError(f"w_nz dtype={w_nz.dtype}")
        if out is not None and (
            out.dim() != 2
            or tuple(out.shape) != (rows, KERNEL_WIDTH)
            or out.dtype != torch.float16
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"out must be [rows={rows}, {KERNEL_WIDTH}] fp16 contiguous, got {tuple(out.shape)} dtype={out.dtype}"
            )

    # ---- 观测接口 -------------------------------------------------------

    @property
    def gva(self) -> int:
        """本端对称池设备虚拟地址。"""
        return self._gva

    @property
    def symm(self) -> int:
        """对称池单侧字节数（对端地址 = gva + symm*(1-rank)）。"""
        return self._symm

    @property
    def epoch(self) -> int:
        """最近一次已发射的调度批次编号。"""
        return self._epoch

    def wait_diagnostics(self) -> list[dict]:
        """同一计算流同步后读取各核的首次长等待与最终超时，诊断记录随会话保留。"""
        if not self._pool:
            raise RuntimeError("MemFabric session is closed")
        offset, size, cores = native_ops.wait_log_layout()
        data = (ctypes.c_uint64 * (size // 8))()
        copy = self._acl.aclrtMemcpy
        copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        src = self._gva + self.rank * self._symm + offset
        rc = copy(data, size, src, size, 2)  # ACL_MEMCPY_DEVICE_TO_HOST
        if rc:
            raise RuntimeError(f"read wait diagnostics rank={self.rank} rc={rc}")
        result = []
        for slot in range(2 * cores):
            code, epoch, expected, observed, flag, windows, moe = data[8 * slot : 8 * slot + 7]
            if code:
                result.append(dict(rank=self.rank, core=slot % cores, terminal=slot >= cores,
                                   op="moe" if moe else "matmul", code=code, epoch=epoch,
                                   expected=expected, observed=observed, flag_offset=flag, windows=windows))
        return result

    @property
    def status(self) -> torch.Tensor:
        """kernel 错误码通道（uint8，首 8 字节为 64 位错误码，0 = 正常）。"""
        return self._status

    @property
    def trace(self) -> torch.Tensor:
        """串行对照路径保留的诊断数据通道。"""
        return self._trace
