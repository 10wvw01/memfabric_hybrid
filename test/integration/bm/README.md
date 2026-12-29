# BM 接口相关用例

本目录集中存放验证 BM 内存池接口行为的集成用例。

| 目录 | 测试内容 |
|---|---|
| 310p_host_direct | 310P Host（pinned/pageable）与对端设备池直接拷贝，对比 ACL 直连与 BM 接口 |
| 310p_pool_fallback | 310P BM 同卡与跨卡设备内存回退、四rank混合分配及主机DRAM回归 |

各用例的设备、拓扑、构建与运行要求见对应子目录 README。
