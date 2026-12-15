# vLLM Ascend / SGLang Engram Offload 集成

vLLM Ascend 与 SGLang 已各自提供 Engram 的用户配置入口，底层通过 MemFabric Hybrid 的共享池、`join`/`synchronize`、
`register_memory`、`entry_gather` 与 `get_mapped_pool` 接入。

MemFabric 侧的能力、后端矩阵与使用流程见[特性简介 · 稀疏查表（Engram 权重卸载等）](../../quick_start/feature.md#32-稀疏查表engram-权重卸载等)。

- [vLLM Ascend `engram_config`](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/configuration/additional_config.html#engram_config)
- [SGLang Engram Tables — Ascend host pools](https://docs.sglang.io/docs/advanced_features/engram#ascend-host-pools)
