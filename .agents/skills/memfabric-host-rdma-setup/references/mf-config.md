# MF 侧：构建、`nic` 语义、运行判据

> 代码事实按 `master` `baf94525` 核对；行号随提交会漂移，先按函数名定位。

## §1 构建

```bash
bash script/build_and_pack_run.sh --build_hcom ON --build_hcom_rdma ON
```

- `build_hcom` **默认 OFF**（`script/build_and_pack_run.sh:38`）。不开它就没有 `libhcom`，`host_rdma`
  在 `ServiceCreate` 阶段直接失败；`build_hcom_rdma` 才默认 ON（`:39`），两个都要显式给。
- hcom 由 CMake `FetchContent` 在配置期克隆：`https://atomgit.com/openeuler/ubs-comm.git`
  （`cmake/config_hcom.cmake:33-37`，tag `tag_release_20260930_1`）⇒ 构建机需要可达该地址的网络。
  `build_hcom_rdma OFF` 会传 `hcom_enable_rdma=0`，得到的是不带 RDMA 后端的 hcom。
- 产物除 `libhcom.so` 还有运行期依赖 `libboundscheck.so`（`run_ut.sh:116`），打包/搬运时别漏。
- 无加速器机器可编但无法真机验证（`HOST_RDMA` 依赖真实 RDMA 网卡）。
- 产物：`output/memfabric_hybrid-*_linux_*.run`、`*.whl`；安装后 `ldconfig -p | grep hcom` 应有 `libhcom.so`。

## §2 `nic` 语义（host 路径唯一地址入口）

### 2.1 解析与约束

`HostHcomHelper::AnalysisNic`（`src/hybm/csrc/transport/wrapper/ubs_comm/host_hcom_helper.cpp:50`）：

| 约束 | 值 | 源码 |
|---|---|---|
| scheme | 只接受 `tcp://`（`ubc://` 属 host_urma） | `:62` |
| 端口下限 | `MIN_VALID_PORT = 1024` | `:22,71` |
| 端口上限 | 65535 | `:23,71` |
| 支持掩码写法 | `tcp://<ip>/<mask>:<port>`，按网段用 `getifaddrs` 选本机 IP | `:83-113` |
| IP 校验 | 严格 IPv4 | `:76` |

### 2.2 base 端口上限（容易算错）

trans 每个进程持 **两个 entity**（rank `0` 接收、rank `1023` 发送，`smem_trans_def.h:22`），
OOB 端口 = `basePort + rankId`，bind 失败再在 `+1` 起的窗口内重试（`OOB_PORT_ATTEMPTS = 64`，
`host_hcom_transport_manager.h:133`）。所以代码的门槛是（`host_hcom_transport_manager.cpp:1089-1094`）：

```
basePort + (rankCount - 1) + (OOB_PORT_ATTEMPTS - 1) <= 65535
rankCount = 1024, OOB_PORT_ATTEMPTS = 64
⇒ basePort <= 64449
```

超出直接 `BM_INVALID_PARAM`：`base port ... leaves no room for 1024 rank ports and the port retry window`。

### 2.3 同机多实例

- 单实例实际占 `base` 与 `base+1023`，但 bind 冲突时会在 `base+rankId` 起 `+63` 内重试 ⇒ 有效占用区间是 **`[base, base+1086]`**。
- 因此同机第二个实例的 base 必须 **≥ 前一个 + 1088**（1024 rank 窗口 + 64 重试窗口）；只 `+1/+2` 或只 `+1024` 都会在冲突重试时抢到邻居端口。
- 参考做法：`base = 7000 + gpu_id * 1088`（须同时满足 §2.2 的上限 `base ≤ 64449`）。

### 2.4 为空时的行为（当前 master）

```cpp
// src/smem/csrc/smem_trans/smem_trans_entry.cpp:369-380
if (config_.nic[0] != '\0') { options.transUrl = config_.nic; }
else { url = "tcp://127.0.0.1:" + std::to_string(11000 + entityId); options.transUrl = url; }
```

⇒ 单机通、跨机必失败。日志出现 `tcp://127.0.0.1:11000` 就是「nic 没传进来」的指纹。

当前 master **没有** `MF_HCOM_URL` / `ASCEND_MF_HCOM_URL` 环境变量兜底；若现场版本是带 fail-fast 的分支，
表现为缺 nic 直接 `SM_INVALID_PARAM`，`nic` 规则不变。

### 2.5 IP 的两处用途（不是「配了 tcp 就走 TCP 数据面」）

1. OOB 控制通道 bind 地址：`localNic_ = "tcp://" + localIp_ + ":" + port`（`:1098`）。
2. 告诉 hcom 用哪张 RDMA 卡：`ServiceSetDeviceIpMask(rpcService_, "<ip>/32")`（`:1127-1128`）——
   hcom 在本机按该掩码匹配设备，匹配失败报 `No matched ip found with 'x.x.x.x/32'`，
   **错误源在 hcom 而非 MF**。所以 IP 必须是本机 RoCE 网口地址。

数据面是否 RDMA 由 `ServiceCreate` 的 `Service_Type` 决定（`host_rdma → C_SERVICE_RDMA`），与 `tcp://` 前缀无关。

### 2.6 失败矩阵

| 配置 | 后果 |
|---|---|
| `tcp://10.1.2.3`（无端口） | `Failed to parse nic` → `BM_INVALID_PARAM` |
| 端口 <1024 | `Failed to check port` → `BM_INVALID_PARAM` |
| `rdma://` / `roce://` | `Failed to parse nic`（host 路径只认 `tcp://`） |
| IP 是管理网/非 RoCE 口 | hcom `No matched ip found with '.../32'`，host_rdma 起不来 |
| 两机 base 不同/填错 | OOB 连不上 → 跨机失败，数据面本身没问题 |
| 两机同 base | 正常（端口各自主机占用）；只有同机多进程需平移 |
| 空 nic | 回落 `127.0.0.1:11000+n`，单机可用、跨机失败 |

## §3 跑起来：两条路径

### 3.1 Python 适配器签名（7 参）

```python
# src/smem/csrc/python_wrapper/mk_transfer_adapter/csrc/pytransfer.cpp:47,487-490
engine.initialize(store_url, session_id, role, device_id,
                  data_op_type=TransDataOpType.SDMA,   # 第 5 参，默认 SDMA
                  store_server_role="Decode",          # 第 6 参
                  nic="")                              # 第 7 参，默认空 → 环回
```

`host_rdma` 必须显式给 `data_op_type` 与 `nic` 两处。

### 3.2 推荐：`test_transfer_pd_separate_hbm_dp.py`（默认 HOST_RDMA，`--nic` 必填）

单机 1P×1D（先起 D）：

```bash
python3 examples/transfer/test_transfer_pd_separate_hbm_dp.py --role Decode --dp-size 1 \
    --npu-id 0 --nic "tcp://<RDMA_IP>:9000"
python3 examples/transfer/test_transfer_pd_separate_hbm_dp.py --role Prefill --dp-size 1 \
    --npu-id 0 --nic "tcp://<RDMA_IP>:7000"
```

跨机（两台各一条，先起 D；两侧都要 `--remote-peer` 与各自的 `--nic`）：

```bash
# D
python3 examples/transfer/test_transfer_pd_separate_hbm_dp.py --role Decode --dp-size 1 \
    --local-ip <D_IP> --prefill-ip <P_IP> --npu-id 0 \
    --data-op-type HOST_RDMA --nic "tcp://<D_RoCE_IP>:9000" --remote-peer
# P
python3 examples/transfer/test_transfer_pd_separate_hbm_dp.py --role Prefill --dp-size 1 \
    --local-ip <P_IP> --npu-id 0 \
    --data-op-type HOST_RDMA --nic "tcp://<P_RoCE_IP>:7000" --remote-peer
```

判据与坑（脚本头部注释已写，这里提炼）：

- 终结判据是最后一行 **`RESULT: PASS`**（逐 buffer 校验读写值），`pairs x/y` 只是进度。
- launcher 模式会按 `P_r = base+r`、`D_j = base+dp_size+j` 自动平移 nic 端口
  （`offset_nic_port()`），所以 launcher 跑通**不能**证明你的 base 配置无冲突。
- 显式传 `--p-rank/--dp-rank` 即手动单实例模式：不给端口偏移、仍按 `--dp-size` 等齐对端，
  `--dp-size 2` 只起一对会等到 `--timeout` 后 `RESULT: FAIL`——那是矩阵不完整，不是端口问题。
- P/D 不许共卡；`--npu-id` 在 launcher 是「整块起始号」，手动模式才是真实卡号。
- `--log-level` 只影响脚本自身 Python 日志；库侧要看 `MF_LOG_LEVEL=0`。

### 3.3 不要用这两个当判据

| 文件 | 原因 |
|---|---|
| `examples/transfer/test_transfer_engine.py` | `initialize()` 只给 4 个参数，协议落默认 SDMA、nic 落环回 |
| `benchmark/transfer/perf_python/transfer_performance.py` | 未传 nic / op type，走不到 host_rdma 的 OOB 路径 |

## §4 日志判据

`MF_LOG_LEVEL=0`（Python 接口下 0=DEBUG）时，`host_rdma` 真正起来必有两行：

```
hcom base port: <basePort>, hcom auto port with rank: <base+rankId>
Create hcom service successful, nic: tcp://<RoCE IP>:<port> type: <C_SERVICE_RDMA>
```

源码：`host_hcom_transport_manager.cpp:1097`、`:1115`。

| 日志 | 含义 |
|---|---|
| 没有 `hcom base port` | 根本没走 host transport（协议没传到、被白名单改判、或 `libhcom` 没加载） |
| `nic: tcp://127.0.0.1:...` | nic 没传进来 |
| `type:` 不是 `C_SERVICE_RDMA` | `data_op_type` 不是 `HOST_RDMA` |
| `Failed to register hbm mem region, maybe hdk not support (ret: 212)` | HBM MR 注册失败**降级**（WARN，仍返回成功），后续 Copy 走 swap |
| `No matched ip found with '.../32'` | nic 的 IP 匹配不到 RDMA 设备 |

## §5 BM（池化）路径

```python
cfg = bm.SmemBmConfig()
cfg.set_nic("tcp://<RoCE IP>:10005")      # C 侧：smem_bm_config_t.hcomUrl
data_op_type=bm.BmDataOpType.HOST_RDMA
```

`smem_bm` 的 `hcomUrl` **没有环回兜底**：`smem_bm_entry_manager.h:119` 直取 `config_.hcomUrl`，
为空时 `AnalysisNic("")` 失败 → `BM_INVALID_PARAM`，建池直接失败。
可参考 `examples/memory_pool/01_basic/04_no_xpu_host_rdma_dram_pool/`。

## §6 相关环境变量（`host_rdma` 会用的）

| 变量 | 默认 | 作用 |
|---|---|---|
| `MF_HYBM_RDMA_SWAP_SPACE_SIZE` | `host_rdma` 1 GB（NPU/GPU），4 GB（CPU） | MR 注册失败时的中转缓冲；设 0 则无中转，Copy 时报 `Swap space is disabled and memory not registered` |
| `MF_LOG_LEVEL` | — | 0 DEBUG / 1 INFO / 2 WARN / 3 ERROR / 4 OFF；Python 接口下生效 |
| `MF_TRANS_THREAD_NUM` | 4 | TRANS 异步批量拷贝线程数 |
| `MF_GROUP_JOIN_MAX_TIMEOUT` | 600 | 集群 join 超时（秒） |
| `MF_CONFIG_STORE_HEARTBEAT_TIMEOUT_S` | 60 | store 心跳超时 |

`host_rdma` **没有** `MF_HCOM_URL` 类变量可替代 `nic`（当前 master）。
变量名以 `docs/zh/wiki/user_guide/basic_configuration/environment_variables.md` 为准。

## §7 DoD 速查（MF 侧）

```bash
ldconfig -p | grep hcom                              # 有 libhcom.so
python3 -c "import memfabric_hybrid as m; print(m.__file__)"
# 跑 3.2 的 1P1D，MF_LOG_LEVEL=0，确认：
#   hcom base port: ...
#   Create hcom service successful, nic: tcp://<RoCE IP>:...
#   无 Failed to register hbm mem region / No matched ip found
# 跨机跑 3.2 的 remote-peer 两条，确认 RESULT: PASS
```
