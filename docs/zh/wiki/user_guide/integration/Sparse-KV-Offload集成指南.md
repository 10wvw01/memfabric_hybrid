# vLLM Ascend / SGLang 稀疏 KV Offload 集成

MemFabric 提供的底层能力见[特性简介 · 稀疏拷贝](../../quick_start/feature.md#31-稀疏拷贝kv-cache卸载等)。两种框架如何按需读取 KV 行，见[应用案例](../examples/sparse-kv-offload/sparse-kv-offload.md)。

## vLLM Ascend HiSparse

参见 [HiSparse on Ascend 用户指南](https://docs.vllm.ai/projects/ascend/en/main/user_guide/feature_guide/hisparse.html)，在 `HiSparseConnector` 中选择 MemFabric Host 内存分配器。

## SGLang NPU 稀疏 KV 卸载

以单实例部署为例，先参考 [SGLang 官方 GLM-5.3 昇腾部署指南](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/glm_5_3)准备环境和模型启动命令，
并按 [MemFabric 安装指南](../../quick_start/installation.md)安装 NPU 版 wheel 和 Acc Offload 扩展。

启动服务前，在所有 worker 的运行环境中同时设置以下变量，启用 NPU 稀疏 KV 卸载并选择使用 MemFabric 共享 Host 池的原生 LIM + CopySFA 路径。

```bash
export SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD=1
export SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA=1
```

Host 内存需容纳并发请求的完整主 KV。建议根据最大上下文长度和可用 Host 内存设置 `--max-running-requests`，限制并发请求数。
