# MatMul + AllReduce 历史实现

当前可运行的融合算子及测试入口见[主方案](../README.md)。以下两个目录用于对照通信和归约流程，依赖旧版 SDMA 接口。

| 目录 | 跨 die 通信 | 结果生成 |
|---|---|---|
| [local_reduce](local_reduce/op_kernel/local_reduce.cpp) | SDMA 将局部积复制到对端接收区 | 独立 Vector 核将本端和对端的局部积相加 |
| [inline_reduce](inline_reduce/op_kernel/inline_reduce.cpp) | SDMA 将半区结果累加到对端，再将已归约的半区回传 | 独立 Vector 核等待完成信号并搬出结果 |

每个目录的 `op_host/` 保留输入约束和分块参数生成逻辑，`op_kernel/` 保留设备入口、分块参数结构、同步协议和传输函数。
归档源码不提供独立打包、安装或 Python 调用入口。
