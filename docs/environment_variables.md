# 环境变量说明

本文档仅列出310P AICore×AICPU设备发起SDMA协同特性使用的环境变量。

## 运行时环境变量

| 环境变量名 | 默认值 | 说明 |
|-----------|-------|------|
| `ASCEND_HOME_PATH` | 无（NPU必填） | CANN安装根目录，用于加载运行时库及查找AICPU交叉编译工具链。 |
| `MF_SDMA_ORCH_DIR` | 空 | 310P SDMA编排产物目录。设置后在目录树中查找 `libmf_sdma_orch.so`、`libmf_sdma_orch.json`、`libmf_sdma_orch_launch.json` 三件套；必须恰好找到一套完整产物。目录无效、产物不完整、找到多套或扫描失败时初始化失败，不回退其他路径。目录自身可为符号链接，子目录符号链接不递归跟随。须在加载库前设置。未设置时依次从Host库安装目录旁的 `../hybm/aicpu_kernel`、`../_kernel/hybm`、`../aicpu_kernel` 和当前工作目录自动发现。 |
| `MF_SDMA_ORCH_EPOCH_BUDGET_S` | 15 | AICPU编排kernel每轮运行时长上限，单位秒。`1～4294967294` 设置定时换轮；`4294967295` 为常驻诊断模式，可能阻塞全设备同步；未设置、为空、为0或非法值时使用默认15秒。 |
| `MF_SDMA_ORCH_DISABLE` | 空 | 仅诊断使用。设为 `1` 或 `on` 时禁用310P设备发起SDMA协同，此时显式请求协同的初始化会失败；其他取值不禁用。 |

## 构建和示例环境变量

| 环境变量名 | 默认值 | 说明 |
|-----------|-------|------|
| `MF_BUILD_310P_SDMA` | OFF | 设为 `ON` 后，独立 OPS 构建会额外生成 310P 编排产物，打包脚本会将其随原有 OPS 一同发布。 |
| `MF_SDMA_DBG_MAIL` | OFF | 配置独立 OPS 时控制是否编译SDMA逐请求诊断记录。可设为 `ON`/`OFF` 或 `1`/`0`，仅影响 310P 编排 kernel。 |
| `MF_BUILD_DIR` | 仓库根目录下的 `build` | 08/09示例 `run.sh` 使用的主构建目录。可指向独立CMake构建目录，脚本从该目录链接主库并查找AICPU三件套；主库静态库缺失时在该目录执行配置和构建。 |
| `TEST_DEVICE_BASE` | 0 | 08/09示例rank0的设备索引，其余rank依次递增。08使用同一张Atlas 300I Duo的两个die；09使用两张Atlas 300I Duo、每卡两个die，共4个rank。 |

08/09示例的 `run.sh` 保留 `--build-only` 和 `--run-only`。运行时若未显式设置
`MF_SDMA_ORCH_DIR`，脚本将其设为 `${MF_BUILD_DIR}/hybm_ops/hybm_kernel`。

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export MF_BUILD_DIR=/path/to/independent/build
TEST_DEVICE_BASE=0 bash examples/memory_pool/01_basic/08_310p_aicore_aicpu_sdma/run.sh --build-only
TEST_DEVICE_BASE=0 bash examples/memory_pool/01_basic/08_310p_aicore_aicpu_sdma/run.sh --run-only
```
