# 310P AICPU SDMA 相关用例

本目录集中存放与 AICPU SDMA 编排 kernel（`libmf_sdma_orch.so`，消费设备侧通过请求环提交的
put/get/signal/quiet 请求）相关的集成用例。

功能测试：

| 目录 | 测试内容 |
|---|---|
| shmem_signal | kernel 内 signal 通知：全部比较算子、同步/NBI、零长度通知、GET ADD 与两阶段 AllReduce、非法参数 |
| kernel_get | kernel 内 get 与 ready 通知协议、跨轮源缓冲复用，兼验证 AICPU kernel 自动发现 |
| shmem_vector | Vector 队列生产者掩码、每队列游标与完成序号、未授权队列拒绝提交、epoch 重启观察 |
| get_sum | GET 的 COPY 与 FP16/FP32 ADD 及 PUT 既有语义回归，同步/NBI/上下文与 GVA 接口、非法请求拒绝 |
| mail_loss_repro | 批量 put NBI 与 quiet 完成语义、跨轮缓冲复用、epoch 重启 |

安装测试：

| 目录 | 测试内容 |
|---|---|
| aicpu_deploy | AICPU kernel 自动部署、SO 逐字节校验、释放清理与部署失败后重启 |
| package_install | 安装包与 wheel 交付验证，含 AICPU 产物安装、自动部署与清理日志检查 |

稳定性测试：

| 目录 | 测试内容 |
|---|---|
| sdma_stability | SDMA 收发长稳压测、AICPU kernel 运行期间设备同步、退出码回归 |

不经过 AICPU 编排 kernel 的用例不在本目录：TRANS 直拷位于 `test/python/trans/`，
BM 主机直拷与设备内存回退位于 `../bm/`。
各用例的设备、拓扑、构建与运行要求见对应子目录 README。
