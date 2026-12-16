---
name: memfabric-host-rdma-setup
description: "在 Ascend + ConnectX-7（RoCE v2）节点上把 host_rdma 传输环境从裸机配到 MemFabric Hybrid 真正跑通：按内核选 DOCA-OFED 包并编译安装、编译加载 npu_peermem、逐级验证（模块 / 符号 / MR 注册 / kprobe / 端到端）、MF 侧构建开关与 nic 配置、日志判据与失败速查。当用户要求配置或落地 host_rdma 环境，或现象为 ibv_reg_mr 返回 EFAULT=14、No matched ip found、Failed to get proper gid、Failed to parse nic、npu_peermem 加载失败、OFED 装错内核时使用。"
---

# memfabric-host-rdma-setup — host_rdma 环境落地

目标只有一个：**让 MemFabric Hybrid 在这台机器上真的跑 `host_rdma`**（host 侧 RDMA 直读 NPU HBM，跳过 swap）。
这不是「能把进程拉起来」，而是「`ibv_reg_mr(HBM)` 成功 + 跨机 `RESULT: PASS`」。

## 适用范围与反触发

- 只适用 **`host_rdma`**（HCOM `C_SERVICE_RDMA`）。
- `device_rdma` / `device_urma` / `sdma` **不需要** OFED + `npu_peermem` 这一套（走设备侧 / AICPU），不要套用本文。
- 本文负责「把环境配好 + 判据」。定位库内 BUG 转 `memfabric-troubleshoot`。

## 交付判据（DoD，八项全绿才算配好）

| # | 层 | 判据 | 查法 |
|---|---|---|---|
| 1 | 驱动 | `ib_core` / `mlx5_ib` 从当前内核 `extra/mlnx-ofa_kernel/` 加载 | `modinfo ib_core \| grep filename` |
| 2 | 驱动 | `peer_memory` 符号来自 `[ib_core]`（不是 `[ib_uverbs]`） | `grep ib_register_peer_memory_client /proc/kallsyms` |
| 3 | 驱动 | `npu_peermem` 已加载且 `lsmod` 里 `ib_uverbs` 引用它 | `lsmod \| grep ib_uverbs` |
| 4 | 驱动 | `ibv_reg_mr(HBM)` 返回非 NULL | 见「阶段 4」最小程序 |
| 5 | MF | 安装产物里有 `libhcom`（构建时 `--build_hcom ON`） | `ldconfig -p \| grep hcom` |
| 6 | MF | 运行日志出现 `Create hcom service successful, nic: tcp://<本机RoCE IP>:<port>` | `MF_LOG_LEVEL=0` |
| 7 | MF | 跨机 transfer 脚本打印 `RESULT: PASS` | 见「阶段 5.4」 |
| 8 | MF | 日志无 MR 注册降级 WARN、无 `ret: 212`、无 `No matched ip found` | 见「阶段 6」 |

第 4 项不过就别往下走：库层再怎么配都是「能起来但数据面悄悄降级」。

## 阶段 0：基线采集（不可跳过）

```bash
uname -r                                  # 内核串，决定阶段 1 选包（不是 os-release！）
grep PRETTY_NAME /etc/os-release          # 仅作记录，不可作为选包依据
ibv_devices                               # 期望 mlx5_0
ibv_devinfo -d mlx5_0 | grep -E "state|link_layer|fw_ver|active_mtu"
cat /sys/class/infiniband/mlx5_0/ports/1/rate        # 期望 200 Gb/sec (4X HDR)
npu-smi info                              # 机型：A3=910C
ip -4 addr show <RoCE 网口>                # 拿 RoCE IPv4，阶段 5 的 nic 用它
```

判据：`link_layer = Ethernet` + 200G ⇒ **RoCE v2**（不是 IB HDR），GID 按 RoCE v2 选，取 IPv4-mapped 那条
（`192.168.100.2 → c0a8:6402`，形如 `gid[3] ... type=RoCE v2`）。完整基线表见 `references/driver-ofed.md` §1。

## 阶段 1：按内核选 DOCA-OFED 包

**旧的 MLNX_OFED 已并入 DOCA-Host（改名 DOCA-OFED），`content.mellanox.com/ofed/*` 全部 404，不要再用 5.9。**

选包规则（唯一硬规则：认 `uname -r` 里的 `oeXXXX`，**不认 `os-release`**）：

| `uname -r` 含 | 包后缀 | 最低 OFED 版本 |
|---|---|---|
| `oe2403`（6.6 内核） | `openeuler2403` | **2610（26.10）**，必须带 379 个 backports |
| `oe2203`（5.10 内核） | `openeuler2203` | 5.9 可，建议 ≥24.10 |
| 其他 | 查 <https://developer.nvidia.com/doca-downloads> | — |

```bash
KREL=$(uname -r)
case "$KREL" in
  *oe2403*) DISTRO=openeuler2403 ;;
  *oe2203*) DISTRO=openeuler2203 ;;
  *) echo "未知内核 $KREL，先查 DOCA 下载页确认"; exit 1 ;;
esac

VER=DOCA_v3.6.1
PKG=doca-host-3.6.1-016000_26.10_${DISTRO}.aarch64.rpm
PKG_PATH=/path/to/doca_pkgs/${PKG}          # 后续一律用绝对路径引用
curl -L -o ${PKG_PATH} "https://www.mellanox.com/downloads/DOCA/${VER}/host/${PKG}"
ls -l ${PKG_PATH}                            # openeuler2403: 417270733；openeuler2203: 420560421
rpm --checksig ${PKG_PATH}                   # 期望 "... OK"；只报 NOKEY 说明缺公钥，补 key 再验
```

`sp4` 这类 Service Pack 后缀**不要**拼进包名。详见 `references/driver-ofed.md` §2（含「怎么判断某版本支不支持当前内核」四种方法）。

## 阶段 2：编译并装进 `extra/`

```bash
set -euo pipefail                                            # 本段任一命令失败即停，别在错目录里继续编

EXTRACT=/path/to/doca_extract
rpm2cpio ${PKG_PATH} | cpio -idmv -D ${EXTRACT}              # 只解包，不装 rpm
SRC_RPM=$(ls ${EXTRACT}/usr/share/doca-host-3.6.1/repo/Packages/mlnx-ofa_kernel-source-*.rpm)
rpm -ivh ${SRC_RPM}                                          # 装了才有 /usr/src/ofa_kernel-*/source

cd /usr/src/ofa_kernel-2610.0.77-1/source
./configure --kernel-version=$(uname -r) > /tmp/ofa_configure.log 2>&1   # 20~30 分钟，前台等它结束
tail -5 /tmp/ofa_configure.log                               # 必须见 "config.status: creating config.h"

make -j$(nproc) modules 2>&1 | tee /tmp/ofa_make.log         # 必须见 LD [M] .../ib_core.ko

KVER=$(uname -r)
make install-modules DESTDIR=/ INSTALL_MOD_DIR=extra/mlnx-ofa_kernel kernelver=$KVER
depmod -a
```

> 要后台跑就把 configure 行改成 `nohup ./configure ... & CFG_PID=$!`，`make` 前加 `wait $CFG_PID`
> 并校验 `tail -5 /tmp/ofa_configure.log`；configure 没结束时不要 `make`。

三条硬门槛：

1. `configure` rc=0 **不代表**能编——5.9 的 configure 在 6.6 上也 rc=0，`make` 秒挂在 `uuid_le` / `blk_mq_map_queues`。
2. 预编译 rpm（`mlnx-ofa_kernel-*.rpm`，36 KB）**不含 `.ko`**，必须 DKMS 或 `mlnx-ofa_kernel-source` 现场编译。
3. 必须装到 `extra/mlnx-ofa_kernel/` 才能压过内核原生模块。

## 阶段 3：`npu_peermem`（最容易踩坑的一环）

`host_rdma` 要把 HBM 注册成 MR，靠 `npu_peermem.ko` 通过 `ib_register_peer_memory_client()` 挂到
`peer_memory_list`；没它，或 `mlx5_ib` 是内核原生版不遍历链表，`ibv_reg_mr` 就是 `EFAULT`。

```bash
KVER=$(uname -r); WORK=/home/$(whoami)/npu_peermem_build; SRC=/usr/src/davinci_ascend-1.0/ndr
mkdir -p $WORK && cd $WORK
cp -f $SRC/*.c $SRC/*.h $SRC/Makefile $SRC/find_ofed_symvers.sh $WORK/ && chmod +w $WORK/*

SYMDIR=$WORK/ofa_symvers; mkdir -p $SYMDIR/include/rdma
cp -f /usr/src/kernels/$KVER/Module.symvers $SYMDIR/Module.symvers      # 必须是当前内核的，不是 OFED 的
grep ib_register_peer_memory_client $SYMDIR/Module.symvers             # 期望 CRC 0x7dc59de6

make -C /lib/modules/$KVER/build M=$WORK \
  HIAI_DKMS_DIR=/usr/src/davinci_ascend-1.0 DRIVER_KERNEL_DIR=/usr/src/davinci_ascend-1.0 \
  OFA_SYMVERS_DIR=$SYMDIR OFA_SYMVERS_FILE=$SYMDIR/Module.symvers \
  KBUILD_MODPOST_WARN=1 modules
```

三个产物属性必须同时满足，缺一个就是白编：

```bash
modinfo npu_peermem.ko | grep -E "vermagic|depends"   # depends: ib_uverbs（空 = 宏没定义）
modprobe --dump-modversions npu_peermem.ko | grep ib_register_peer_memory_client  # 0x7dc59de6
```

加载 + 持久化（`updates/` 下的 5736 字节是空壳，重启会被还原覆盖）：

```bash
modprobe ib_uverbs && insmod $WORK/npu_peermem.ko && sleep 2
grep peermem /proc/modules; lsmod | grep ib_uverbs      # 引用计数应含 npu_peermem

cp -f $WORK/npu_peermem.ko /tmp/ && xz -f -k /tmp/npu_peermem.ko
cp -f /tmp/npu_peermem.ko.xz /lib/modules/$KVER/updates/npu_peermem.ko.xz
chmod 444 /lib/modules/$KVER/updates/npu_peermem.ko.xz && depmod -a
printf 'ib_uverbs\nnpu_peermem\nib_umad\n' >> /etc/modules-load.d/rdma.conf
```

完整版（含只读目录处理、`IB_PEER_MEM_SYMBOLS_PRESENT` 宏与三个产物检查的解释）见 `references/driver-ofed.md` §5。

## 阶段 4：验证链（逐级过，不许跳）

| 级 | 命令 | 期望 | 失败含义 |
|---|---|---|---|
| 1 模块 | `grep peermem /proc/modules`；`ls /dev/infiniband/` | Live；`umad0 uverbs0` | 没加载 / 设备节点缺 |
| 2 符号 | `grep -c peer_memory /proc/kallsyms`；`modinfo ib_core \| grep filename` | ≈15；含 `extra/mlnx-ofa_kernel` | OFED 没生效（阶段 2 没做对） |
| 3 MR | 最小 C 程序：`aclrtMalloc` HBM → `ibv_reg_mr(pd, hbm, len, LOCAL_WRITE\|REMOTE_WRITE)` | 返回非 NULL | `errno=14 EFAULT` = 没有 client 认领这段地址（peermem 没加载，或 `mlx5_ib` 是内核原生版） |
| 4 kprobe | 见下 | `npu_get_pages` 命中 >0 | 0 次但对照 >0 ⇒ 回调真没被调 |
| 5 端到端 | 阶段 5.4 | `RESULT: PASS` | — |

kprobe 必须有**对照组**，否则 0 次命中分不清「没调用」和「probe 没生效」：

```bash
cd /sys/kernel/debug/tracing
echo 'p:kprobes/npu_gp npu_get_pages' >> kprobe_events
echo 'p:kprobes/ctl2  __kmalloc'      >> kprobe_events     # 对照必须是内核函数
echo 1 > events/kprobes/npu_gp/enable; echo 1 > events/kprobes/ctl2/enable
echo > trace; ./ibvtest; echo 0 > tracing_on
grep -c npu_gp trace; grep -c ctl2 trace                   # 对照必须 > 0
```

> 对照组不能选 `ibv_get_device_list` —— 用户态库函数，kprobe 永远 0，会把你带沟里。

最小验证程序（第 3 级）骨架见 `references/driver-ofed.md` §6。

## 阶段 5：MF 侧

### 5.1 构建（不开 `--build_hcom` 就没有 `libhcom`，`host_rdma` 起不来）

```bash
bash script/build_and_pack_run.sh --build_hcom ON --build_hcom_rdma ON
```

- 两个开关都要显式给：`build_hcom` 默认 **OFF**（`:38`），`build_hcom_rdma` 默认 ON（`:39`）；
  只给 `--build_hcom ON` 会得到不带 RDMA 后端的 hcom。
- 构建机需要能访问 `https://atomgit.com/openeuler/ubs-comm.git`（`cmake/config_hcom.cmake:33-37`
  用 `FetchContent` 克隆），并预装 RDMA 用户态开发包（`libibverbs` 头文件/库）。
- 配置阶段需要网络可达 atomgit 拉 ubs-comm，并需要 `libibverbs-dev`；缺了会在 build 阶段才会暴露。

### 5.2 `nic` 规则（写错就跨不了机，或同机进程互撞）

| 规则 | 依据 |
|---|---|
| 格式 `tcp://<本机RoCE IPv4>:<basePort>`，scheme **必须** `tcp://` | `host_hcom_helper.cpp:62` |
| `basePort ≥ 1024`（`MIN_VALID_PORT`） | `host_hcom_helper.cpp:22,71` |
| `basePort + 1023 + 63 ≤ 65535` ⇒ **base ≤ 64449** | rank 窗口 1024（`smem_trans_def.h:22`）+ bind 重试窗口 64（`OOB_PORT_ATTEMPTS`），校验在 `host_hcom_transport_manager.cpp:1089-1094` |
| 同机多实例按 **+1088** 平移 base（1024 rank 窗口 + 64 重试窗口；或换网卡 IP），不要只 +1/+2、也不要只 +1024 | 有效占用区间是 `[base, base+1086]`（`host_hcom_transport_manager.cpp:1089-1094`），+1024 会让冲突重试抢到邻居 |
| `nic` 为空 → 回落 `tcp://127.0.0.1:11000+entityId` | `smem_trans_entry.cpp:376`；单机通、跨机必失败 |
| IP 必须是本机 **RoCE 网口**地址，且能让 hcom 匹配到 RDMA 设备（内部按 `<ip>/32` 匹配） | 否则 hcom 报 `No matched ip found with 'x.x.x.x/32'`，不是 MF 的错 |

当前 `master`（`baf94525`）**没有** `MF_HCOM_URL` / `ASCEND_MF_HCOM_URL` 兜底，必须显式传 `nic`。
若现场版本日志出现「缺 nic 直接 `SM_INVALID_PARAM`」，说明是带 fail-fast 的分支，行为更严格但 `nic` 规则不变。

### 5.3 Python 调用签名（7 参，第 5 个是协议，第 7 个是 nic）

```python
engine.initialize(store_url, unique_id, role, npu_id,
                  TransDataOpType.HOST_RDMA,   # 默认是 SDMA，必须显式换
                  "Decode",                    # store_server_role
                  "tcp://192.168.100.1:9000")  # nic，不传就回落 127.0.0.1
```

签名依据 `pytransfer.cpp:47,487-490`（`data_op_type` 默认 `SDMA`、`nic` 默认 `""`）。

### 5.4 跑通跨机（推荐脚本：默认就是 `HOST_RDMA`，`--nic` 必填）

```bash
# D 机（先启动）
python3 examples/transfer/test_transfer_pd_separate_hbm_dp.py --role Decode --dp-size 1 \
    --local-ip <D_IP> --prefill-ip <P_IP> --npu-id 0 \
    --data-op-type HOST_RDMA --nic "tcp://<D_RoCE_IP>:9000" --remote-peer

# P 机
python3 examples/transfer/test_transfer_pd_separate_hbm_dp.py --role Prefill --dp-size 1 \
    --local-ip <P_IP> --npu-id 0 \
    --data-op-type HOST_RDMA --nic "tcp://<P_RoCE_IP>:7000" --remote-peer
```

判据：两侧最后一行 **`RESULT: PASS`**（逐 buffer 校验读写值），不是「进程没崩」。
P/D 不许共卡；同机多实例的端口偏移与手动模式差异见 `references/mf-config.md` §3。

`examples/transfer/test_transfer_engine.py` **不传** `nic` 也不传协议（`initialize` 只给 4 个参数），
拿来验证 `host_rdma` 必然落环回 —— 别用它当判据。

### 5.5 池化（`smem_bm`）路径

`smem_bm` 的 `hcomUrl` **没有**环回兜底：C 侧 `smem_bm_config_t.hcomUrl`，Python 侧 `cfg.set_nic("tcp://<ip>:<port>")`，
为空时 `AnalysisNic` 直接 `BM_INVALID_PARAM`。示例见 `examples/memory_pool/01_basic/04_no_xpu_host_rdma_dram_pool/`。

## 阶段 6：失败速查（先看这里，别急着改代码）

| 现象 | 根因 | 处置 |
|---|---|---|
| `ibv_reg_mr` EFAULT/14 | peermem 没加载，或 `mlx5_ib` 是内核原生版 | 阶段 2 + 阶段 3 全部重做 |
| `disagrees about version of symbol` | 用了跨版本的 `Module.symvers`（5.9 的 `0x364bb41f` 对应 5.10 内核） | 换与运行时同版本的（现场用当前内核，`0x7dc59de6`） |
| `ib_register_peer_memory_client is NULL` | `IB_PEER_MEM_SYMBOLS_PRESENT` 没定义，走了 `#else` | 正确传 `OFA_SYMVERS_DIR/FILE`，看 `depends: ib_uverbs` |
| `Failed to get proper gid for ip 127.0.0.1` | 没传 `nic`，回落环回 | 显式传 `tcp://<RoCE IP>:<port>` |
| `No matched ip found with 'x/32'` | `nic` 的 IP 不是能匹配 RDMA 设备的网口 | 换 RoCE 网口 IP |
| `Failed to parse nic` | scheme 不是 `tcp://`，或端口 <1024 / 缺端口 | 按 5.2 重写 |
| `maybe hdk not support (ret: 212)` | HBM MR 注册失败降级（HDK 老 / 非 NDR 卡 / peermem 未加载） | 本文阶段 2-4 |
| `modprobe npu_peermem: Invalid argument` | 用的 5736 字节空壳 ko | 自编译并替换 `updates/` |
| host_rdma 单机通、跨机不通 | `nic` 落环回 / 两侧网段不通 / base 端口错 | 日志确认 `Create hcom service successful, nic: tcp://<真实IP>` |

完整 13 条现场踩坑（含顺序与「当时怎么发现的」）见 `references/pitfalls.md`。

## 阶段 7：一键自检

```bash
bash .agents/skills/memfabric-host-rdma-setup/scripts/rdma_health.sh
```

驱动层全 PASS 但 MF 层没过时，先查 §5.2 的 `nic` 三条约束，再考虑库问题。

## 边界（不要越界宣称）

- **HBM MR 注册失败是降级、不是失败**：`host_hcom_transport_manager.cpp:323` 只打 WARN 返回成功，后续 Copy 走 swap 缓冲
  （`MF_HYBM_RDMA_SWAP_SPACE_SIZE`，`host_rdma` 默认 1 GB）。所以「能起来」不等于「走 RDMA 直读」，性能会悄悄掉。
- **「宿主直读 HBM」的性能本文不背书**：数据面带宽/时延需现场实测，环境配通只是前提。
- 旧文档 `docs/zh/wiki/user_guide/basic_configuration/installation_cx7_ndr.md` 基于 openEuler 22.04 SP3 + OFED 24.10，
  与 6.6 内核 / DOCA 现场不符，只作历史参考；以本 skill 为准。
- `pinned memory`（`pin_memory()`）注册不了，必须 `aclrtMallocHost` 分配的 host 内存。
- 未闭环项（现场遗留）：OFED 2610 + peermem 全绿后，HBM/host 地址的 `ibv_reg_mr` 结果未复测，先按阶段 4 第 3 级复跑。

## references

- `references/driver-ofed.md` — 驱动层全量现场记录：基线值、选包决策方法、编译/安装、peermem、kprobe、最小 C 程序。
- `references/mf-config.md` — MF 侧：构建、`nic`/端口语义、示例矩阵、日志判据、BM 路径、环境变量。
- `references/pitfalls.md` — 13 条踩坑 + 与旧文档差异对照。
- `scripts/rdma_health.sh` — 自检脚本（驱动层 PASS/FAIL + MF 层可选检查）。
