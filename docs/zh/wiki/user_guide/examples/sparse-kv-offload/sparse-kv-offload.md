# 稀疏 KV Cache 卸载到 Host 内存

## 背景介绍

- **模型特点**：以 GLM-5.3 为例，索引器在解码时从历史 token 中选出 Top-K 个位置，稀疏注意力只读取这些位置的主 KV。
- **内存开销**：上下文越长，保存完整历史 KV 所需的空间就越大。即使每步只访问少量 KV 条目，全部常驻 HBM 仍会限制可用的上下文长度和并发请求数。
- **卸载思路**：将完整主 KV 保存在 Host DRAM，在 HBM 中保留近期生成或已回填的 KV 条目。每步解码先检查本卡缓存，只从 Host 读取未命中的 KV。

## memfabric_hybrid 的实现方案

- **共享内存与统一编址**。Acc Offload 通过 GVA 映射让 TP 组内多个 NPU 共享一份 Host KV，减少重复存储。硬件和后端支持同址映射时，`HVA = GVA = DVA`。若 HVA 与 DVA 不同，可通过 `offload.get_dva` 获取设备地址。
- **稀疏数据搬移**。推理框架可调用 `offload.sparse_copy` 批量搬移离散的 KV 条目，也可由卡侧算子直接读取映射的 Host 内存，按需加载未命中的 KV。
- **传输与卸载共用内存**。PD 分离时，Decode 端的 TransferEngine 直接注册 Acc Offload 分配的 Host 缓冲区，接收 Prefill 端发来的主 KV，省去中间缓冲区和额外拷贝。

## 应用场景 1：PD 混部

Prefill（P）和 Decode（D）在同一实例中运行。下图以 SGLang 同机、同一注意力 TP 组的两个 rank 为例。
两张卡共享一份 Host KV，各自维护 HBM 缓存。虚线表示地址映射，实线箭头表示数据搬移。

![MemFabric 将一份 Host KV 映射到共享地址空间。rank 0 写入 KV 0，rank 1 从 Host 读取 KV 2 和 KV 5，并直接复用本卡已命中的 KV 6。](./mf-sparse-kv-offload.svg)

1. **分配与映射。** 各 rank 使用 `offload.Scene.SHARED` 初始化内存池。rank 0 贡献 DRAM，通过 `offload.empty` 分配各层的 KV 缓冲区并广播地址，rank 1 的 `alloc_size` 为 0。
   MemFabric 将同一份物理内存映射到组内各 rank 的全局虚拟地址（GVA）空间。
2. **写入新增 KV（D2H）。** rank 0 将新生成的 KV 0 写入 Host DRAM。写入多个离散的 KV 条目时，框架将源地址、目标地址和字节数放入设备侧数组，调用 `offload.sparse_copy` 批量搬移。写入完成并在组内同步后，其他 rank 即可读取。
3. **读取未命中的 KV（H2D）。** rank 1 选中 KV 2、KV 5 和 KV 6，KV 6 已在本卡 HBM 中。[CopySFA](https://github.com/sgl-project/sglang/blob/5cd87a12cb71d413754905c440c560dcaa811499/python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/fused_manager.py) 只需通过映射地址读取 KV 2 和 KV 5，再与 KV 6 一起参与注意力计算。

## 应用场景 2：PD 分离

P 节点生成 KV 后，D 节点需要完整的历史主 KV 供后续解码使用。下图以 D 侧使用共享池为例。
**TransferEngine 写入的 Host 缓冲区，就是 Acc Offload 映射给 D 侧 NPU 的主 KV 缓冲区。**
因此，D 侧无需先用 HBM 接收完整主 KV，再将其拷贝到 Host DRAM。

![P 侧主 KV 通过 TransferEngine 直接传入 D 侧 Host 池，Indexer KV 传入 D 侧 HBM。Acc Offload 映射同一份 Host KV，D 侧 NPU 按需读取 KV 2 和 KV 5。](./mf-sparse-kv-pd.svg)

1. **注册接收区。** D 侧先通过 Acc Offload 分配并映射 Host KV 缓冲区，再将这段内存的地址和长度注册到 TransferEngine。Indexer KV 的接收区单独分配在 D 侧 HBM。
2. **跨节点传输。** 主 KV 从 P 侧 HBM 传入 D 侧 DRAM，Indexer KV 从 P 侧 HBM 传入 D 侧 HBM（D2D）。主 KV 的传输可由 P 侧发起推送（Push，D2RH），也可由 D 侧发起拉取（Pull，RD2H）。两种方式的主 KV 落点相同。
3. **复用接收区。** 传输完成并按需在 Host 侧重排数据后，D 侧索引器选出 Top-K 位置。卡侧算子通过映射地址读取本卡未命中的 KV 条目，如图中的 KV 2 和 KV 5。共享池的物理内存由 D 节点提供，P 节点无需加入该池。

以 [vLLM Ascend HiSparse](https://github.com/vllm-project/vllm-ascend/blob/c8c0106bf35ea39613321db3e6abbac0f7113a26/vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py) 为例，Mooncake V2 的 MemFabric 后端支持 D 侧拉取或 P 侧逐层推送，主 KV 存入 Host 镜像（Source）。
解码时，HiSparse 只从 Source 回填未命中近期缓存（Resident）和热缓存（Hot）的 KV 条目。
[SGLang NPU](https://github.com/sgl-project/sglang/blob/5cd87a12cb71d413754905c440c560dcaa811499/python/sglang/srt/hardware_backend/npu/memory_pool_npu.py) 的原生 LIM + CopySFA 路径也将 Host KV 池用作主 KV 的接收区。

框架配置见[集成指南](../../integration/Sparse-KV-Offload集成指南.md)。底层接口示例见[稀疏拷贝](../../../quick_start/feature.md#31-稀疏拷贝kv-cache卸载等)、[D2RH 推送](https://gitcode.com/Ascend/memfabric_hybrid/blob/master/examples/transfer/test_transfer_engine_d2rh_shared.py)和 [RD2H 拉取](https://gitcode.com/Ascend/memfabric_hybrid/blob/master/examples/transfer/test_transfer_engine_rd2h.py)。
