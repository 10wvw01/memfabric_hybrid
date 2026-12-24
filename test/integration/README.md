# 集成测试 (Integration Tests)

集成测试目录，用于验证各组件在真实环境下的功能和性能。

## 目录说明

```
test/integration/
├── decrypt/              # 自定义解密库示例
├── etcd_backend/         # Etcd 后端测试工具
├── config_store/         # 配置存储与集群发现测试
├── aicpu_sdma/           # 310P AICPU SDMA 相关用例（7 个，见组内 README）
├── bm_host_direct/       # 310P Host 与对端设备内存直接拷贝（ACL 直连与 BM 接口对比）
├── bm_pool_fallback/     # 310P BM 设备内存分配回退验证
└── 310p3_trans_test/     # 310P3 TRANS 模式同步/异步双向读写与失败退出验证
```

## 组件列表

| **名称** | **介绍** | **路径** |
|---------|---------|----------|
| decrypt | 自定义解密库示例，用于 TLS 私钥密码解密 | [decrypt](./decrypt/README.md) |
| etcd_backend | Etcd 后端存储的并发 PrefixGet 性能测试 | [etcd_backend](./etcd_backend/README.md) |
| config_store | 配置存储自动选举、多进程 rendezvous、多集群隔离验证 | [config_store](./config_store/README.md) |
| sdma_stability | 310P 设备发起 SDMA 长稳压测（换轮零丢失 + serve 死因防回归） | [sdma_stability](./aicpu_sdma/sdma_stability/README.md) |
| mail_loss_repro | 310P 批量传输完成、缓冲区复用、epoch 重启及错误退出检查 | [mail_loss_repro](./aicpu_sdma/mail_loss_repro/README.md) |
| bm_pool_fallback | 310P BM 同卡与跨卡设备内存回退、四rank混合分配及主机DRAM回归 | [bm_pool_fallback](./bm_pool_fallback/README.md) |
| bm_host_direct | 310P Host（pinned/pageable）与对端设备池直接拷贝，对比 ACL 直连与 BM 接口 | [bm_host_direct](./bm_host_direct/README.md) |
| aicpu_deploy | AICPU 自动部署、失败后重新启动与设备文件清理 | [aicpu_deploy](./aicpu_sdma/aicpu_deploy/README.md) |
| package_install | 安装包及 wheel 的 Python SHMEM 通信验证 | [package_install](./aicpu_sdma/package_install/README.md) |
| kernel_get | kernel 内生产数据、ready 通知、get 校验与跨轮缓冲复用 | [kernel_get](./aicpu_sdma/kernel_get/README.md) |
| shmem_signal | kernel 内 signal 通知：全部比较算子、同步/NBI、零长度通知 | [shmem_signal](./aicpu_sdma/shmem_signal/README.md) |
| shmem_vector | Vector 请求队列与生产者掩码验证 | [shmem_vector](./aicpu_sdma/shmem_vector/README.md) |
| 310p3_trans_test | 310P3 TRANS 模式注册、同步/异步双向读写、注销及单 rank 失败退出回归 | [310p3_trans_test](./310p3_trans_test/README.md) |

## 运行步骤

1. 在上表选择测试，阅读对应 README 的设备、拓扑及依赖要求。
2. 加载 CANN 等运行环境，并按对应 README 构建所需主库、安装包或测试程序。
3. 选择空闲设备，按对应 README 指定的环境变量和命令运行，日志放入独立目录。
4. 检查各项数据及状态校验、进程退出码和日志；超时或任一检查失败均需排查。
