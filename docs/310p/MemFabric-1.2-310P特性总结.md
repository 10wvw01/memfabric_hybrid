我重新拉取并检查了 [trunk_for_escc_v1.2.0](https://gitcode.com/GDD_ESCC/memfabric_hybrid/tree/trunk_for_escc_v1.2.0) 最新主干，以原生 `v1.2.0` 为基线，按照最终合入的代码进行整理。

整体来看，fork 后的工作可以归纳为 **310P 内存池化、Host 发起数据搬运、设备侧发起数据搬运、通算融合、推理框架集成** 五个主要方向。

除此之外，还包括拓扑管理、资源生命周期管理、性能优化以及硬件能力验证等工作。

# 一、整体代码变化

| 统计项 | 数量 |
|---|---:|
| 原生 v1.2.0 | `999034e9` |
| 最新 trunk | `08ea96cd` |
| 新增提交 | 464 |
| 变化文件 | 533 |
| 新增代码及文档 | 85,688 行 |
| 删除代码及文档 | 492 行 |
| `src/` 变化文件 | 78 |
| `src/` 新增代码 | 6,887 行 |
| `src/` 删除代码 | 343 行 |

最新合入的是 [PR #129](https://gitcode.com/GDD_ESCC/memfabric_hybrid/pull/129)，主要解决 310P HWTS 硬件队列的命令对齐和资源释放问题。

以下分析已经包含 #124 和 #129 的修改。

# 二、整体特性架构图

- 🔵 蓝色：原生 1.2 已有模块
- 🟡 黄色：fork 修改或扩展的模块
- 🟢 绿色：fork 新增的模块
- 🟣 紫色：上层应用及融合算子

```mermaid
flowchart TB
    subgraph APP["应用与算子层"]
        VLLM["vLLM Ascend 适配"]
        MC["MemCache 集成"]
        MOON["Mooncake 集成"]
        FUSED["310P 通算融合算子"]
    end

    subgraph SMEM["SMEM 接口层"]
        BM["BM<br/>内存池管理"]
        TRANS["TRANS<br/>用户内存注册与传输"]
        SHM["SHMEM<br/>设备共享内存"]
        DEV["AICore 设备侧 API<br/>put / get / quiet / signal"]
        TOPO["310P 拓扑预检"]
    end

    subgraph HYBM["HYBM 核心层"]
        ENTITY["MemEntityDefault<br/>实体管理"]

        subgraph MM["Global Memory Manager"]
            VMM["VMM 内存段"]
            HOST["HostShm 内存段"]
            USER["用户内存注册"]
            VA["全局虚拟地址管理"]
            REG["VMM 句柄注册表"]
        end

        subgraph DATA["Data Operation"]
            COMPOSE["HostComposeDataOp"]
            SDMA["HostDataOpSDMA"]
            HWTS["HwtsSdmaEngine"]
        end

        subgraph TM["Transport Manager"]
            ORIG["原有传输管理器"]
        end

        ORCH["SdmaOrchestrator<br/>AICPU 编排器"]
    end

    subgraph OPS["HYBM OPS"]
        KERNEL["AICPU SDMA Kernel"]
    end

    subgraph DRIVER["驱动与硬件"]
        HAL["HAL / ACL Runtime"]
        OS["Linux 共享内存"]
        ENGINE["SDMA 硬件队列"]
    end

    VLLM --> FUSED
    MC --> BM
    MOON --> TRANS
    FUSED --> DEV

    BM --> ENTITY
    TRANS --> ENTITY
    SHM --> ENTITY
    BM --> TOPO
    TRANS --> TOPO

    ENTITY --> MM
    ENTITY --> DATA
    ENTITY --> ORIG
    ENTITY --> ORCH

    USER --> REG
    VMM --> VA
    HOST --> VA

    COMPOSE --> SDMA
    SDMA --> HWTS

    DEV -->|提交搬运请求| KERNEL
    ORCH -->|部署与管理| KERNEL

    VMM --> HAL
    USER --> HAL
    HOST --> OS
    HWTS --> ENGINE
    KERNEL --> ENGINE

    style VLLM fill:#e8daef
    style MC fill:#e8daef
    style MOON fill:#e8daef
    style FUSED fill:#e8daef
    style BM fill:#fcf3cf
    style TRANS fill:#fcf3cf
    style SHM fill:#fcf3cf
    style DEV fill:#abebc6
    style TOPO fill:#abebc6
    style ENTITY fill:#fcf3cf
    style VMM fill:#fcf3cf
    style HOST fill:#fcf3cf
    style USER fill:#fcf3cf
    style VA fill:#fcf3cf
    style REG fill:#abebc6
    style COMPOSE fill:#fcf3cf
    style SDMA fill:#fcf3cf
    style HWTS fill:#abebc6
    style ORIG fill:#d6eaf8
    style ORCH fill:#abebc6
    style KERNEL fill:#abebc6
    style HAL fill:#fcf3cf
```

# 三、310P 内存池化能力

这是 fork 后最基础的一部分工作，后面的 Host 搬运、设备侧搬运和通算融合都依赖内存的跨设备访问能力。

## 3.1 HBM 设备内存池

扩展原有 `HybmVmmBasedSegment`，支持 310P 的设备内存申请、共享和映射。

| 特性 | 具体实现 | 实用价值 |
|---|---|---|
| 设备物理内存申请 | HAL VMM | 创建 310P 设备内存池 |
| 虚拟地址预留 | 预留连续 VA 空间 | 统一管理多个 rank 的地址 |
| 物理内存映射 | 建立 VA 与物理页映射 | 允许按地址访问内存 |
| 共享句柄导出 | HAL Shareable Handle | 跨进程交换内存信息 |
| 共享句柄导入 | 导入对端物理内存句柄 | 访问对端设备内存 |
| 同卡双 die 共享 | 识别同卡设备关系 | 支持单卡双 die |
| 跨卡共享 | P2P_DDR 及 P2P 资源管理 | 支持多卡场景 |
| 内存释放 | 解除映射、释放句柄及 P2P 引用 | 支持重复创建销毁 |

主要源码：

- [hybm_vmm_based_segment.cpp](https://gitcode.com/GDD_ESCC/memfabric_hybrid/blob/08ea96cd/src/hybm/csrc/mm/hybm_vmm_based_segment.cpp)
- [hybm_gva.cpp](https://gitcode.com/GDD_ESCC/memfabric_hybrid/blob/08ea96cd/src/hybm/csrc/driver/hybm_gva.cpp)
- [hybm_va_manager.cpp](https://gitcode.com/GDD_ESCC/memfabric_hybrid/blob/08ea96cd/src/hybm/csrc/mm/hybm_va_manager.cpp)

## 3.2 DRAM 主机内存池

扩展原有 `HybmHostShmSegment`，支持同机多个进程共享服务器内存。

主要完成了：

- Linux 共享内存创建。
- 跨进程共享信息交换。
- 本地及对端内存映射。
- 大页和普通页管理。
- 双池场景下 DRAM 动态扩容。
- 扩容失败回滚。
- 内存映射和共享资源释放。

## 3.3 HBM + DRAM 双池

这是近期 [PR #122](https://gitcode.com/GDD_ESCC/memfabric_hybrid/pull/122) 和 [PR #124](https://gitcode.com/GDD_ESCC/memfabric_hybrid/pull/124) 重点完善的能力。

```mermaid
flowchart TB
    APP["应用程序"]
    BM["一个 BM 句柄<br/>每个 rank 一次 Join"]
    ENTITY["MemEntityDefault"]

    HBM["hbmSegment_<br/>HybmVmmBasedSegment"]
    DRAM["dramSegment_<br/>HybmHostShmSegment"]

    D0["Device 0 内存"]
    D1["Device 1 内存"]
    H0["Rank 0 主机内存"]
    H1["Rank 1 主机内存"]

    APP --> BM --> ENTITY
    ENTITY --> HBM
    ENTITY --> DRAM

    HBM --> D0
    HBM --> D1
    DRAM --> H0
    DRAM --> H1

    style HBM fill:#fcf3cf
    style DRAM fill:#fcf3cf
```

目前形成了三种池化场景。

| 场景 | HBM | DRAM | 典型用途 |
|---|---|---|---|
| 单设备内存池 | 有 | 无 | 多设备数据交换、设备缓存 |
| 单主机内存池 | 无 | 有 | 跨进程共享缓存 |
| 双池 | 有 | 有 | 分层缓存、模型数据卸载与恢复 |

双池提供两类内存资源和搬运能力。数据冷热判断、淘汰策略、自动分层等仍由上层应用负责。

# 四、多 rank 拓扑及 P2P 资源管理

这一部分属于独立的基础能力，之前容易被归入双 die 内存池特性中。

310P3 的物理结构需要区分卡和 die。

```mermaid
flowchart TB
    subgraph CARD0["物理卡 0"]
        D0["Die 0<br/>Rank 0"]
        D1["Die 1<br/>Rank 1"]
    end

    subgraph CARD1["物理卡 1"]
        D2["Die 2<br/>Rank 2"]
        D3["Die 3<br/>Rank 3"]
    end

    D0 <-->|同卡| D1
    D2 <-->|同卡| D3

    D0 <-->|跨卡 P2P| D2
    D0 <-->|跨卡 P2P| D3
    D1 <-->|跨卡 P2P| D2
    D1 <-->|跨卡 P2P| D3
```

fork 新增和完善了以下能力。

| 特性 | 作用 |
|---|---|
| 物理设备识别 | 区分逻辑设备编号和物理设备编号 |
| 同卡 die 判断 | 判断两个 rank 是否位于同一张卡 |
| 多 rank 拓扑收集 | 收集整个通信组的设备分布 |
| 双 die 配对检查 | 检查要求整卡配对的 BM 场景 |
| P2P 槽位预检 | 提前判断跨卡共享资源是否充足 |
| Peer Access 管理 | 建立及维护跨设备访问关系 |
| P2P 引用管理 | 避免重复释放、提前释放共享资源 |
| 非法拓扑检查 | 在初始化阶段识别不支持的组合 |

例如，当前 P2P 预检代码按照以下公式计算每张卡需要的跨卡槽位。

\[
\text{required}=r(N-r)
\]

其中 \(N\) 为总 rank 数，\(r\) 为当前物理卡上的 rank 数。

| rank 数 | 每卡 rank 数 | 每卡需要的跨卡槽位 |
|---:|---:|---:|
| 2 | 2 | 0 |
| 4 | 2 | 4 |
| 6 | 2 | 8 |
| 8 | 2 | 12 |

当前代码按每卡 8 个槽位进行预检。这也解释了为什么 2-rank、4-rank 场景通过后，仍需要单独检查更多 rank 的配置。

主要源码：

- [hybm_device_topology.h](https://gitcode.com/GDD_ESCC/memfabric_hybrid/blob/08ea96cd/src/hybm/csrc/common/hybm_device_topology.h)
- [topology_preflight.cpp](https://gitcode.com/GDD_ESCC/memfabric_hybrid/blob/08ea96cd/src/smem/csrc/common/topology_preflight.cpp)

# 五、TRANS 用户内存注册和数据传输

BM 负责管理内存池，TRANS 允许应用将已有内存注册进来。

fork 对 TRANS 的工作可以独立归纳为一个特性方向。

## 5.1 两种设备内存共享方式

```mermaid
flowchart TB
    A["用户注册设备内存"]
    B["HybmDevUserLegacySegment"]
    C{"VmmHandleRegistry<br/>是否登记？"}

    D["HAL VMM"]
    E["ACL IPC"]

    F["导出物理内存共享句柄"]
    G["通过地址导出 IPC Key"]

    H["对端导入物理句柄<br/>预留地址并映射"]
    I["对端通过 IPC Key<br/>获得设备地址"]

    J["跨进程访问设备内存"]

    A --> B --> C
    C -->|是| D --> F --> H --> J
    C -->|否| E --> G --> I --> J

    style C fill:#abebc6
    style D fill:#abebc6
    style E fill:#abebc6
```

## 5.2 TRANS 其他能力

| 特性 | 具体工作 |
|---|---|
| VMM 缓冲区申请 | 新增 `hybm_alloc_vmm_buffer` |
| VMM 缓冲区释放 | 新增 `hybm_free_vmm_buffer` |
| 句柄注册表 | 保存设备地址及其物理内存句柄 |
| 用户地址注册 | 支持已有设备地址接入 |
| 用户地址注销 | 根据地址查找切片并释放注册关系 |
| 双向通信 | 完善 `SMEM_TRANS_BOTH` 角色匹配 |
| 多 rank 通信 | 增加设备拓扑收集和预检 |
| 异常清理 | 注册失败及退出时清理切片 |
| 跨卡 IPC | 根据设备关系处理 Peer Access |

主要源码：

- [smem_trans_entry.cpp](https://gitcode.com/GDD_ESCC/memfabric_hybrid/blob/08ea96cd/src/smem/csrc/smem_trans/smem_trans_entry.cpp)
- [hybm_dev_user_legacy_segment.cpp](https://gitcode.com/GDD_ESCC/memfabric_hybrid/blob/08ea96cd/src/hybm/csrc/mm/hybm_dev_user_legacy_segment.cpp)
- [hybm_vmm_handle_registry.cpp](https://gitcode.com/GDD_ESCC/memfabric_hybrid/blob/08ea96cd/src/hybm/csrc/common/hybm_vmm_handle_registry.cpp)

# 六、Host 发起 SDMA 数据搬运

这是 fork 的第一条主要数据搬运路径。

在 #124 合入之后，原有的 310P 专用 `HostDataOpAclMemcpy` 已被删除，当前实现复用原有的 `HostDataOpSDMA`。

```mermaid
flowchart TB
    APP["应用调用 BM / TRANS 拷贝接口"]
    ENTITY["MemEntityDefault"]
    COMPOSE["HostComposeDataOp<br/>判断地址和拷贝方向"]

    HOST["HostDataOpHostShm"]
    SDMA["HostDataOpSDMA"]
    HWTS["HwtsSdmaEngine"]

    Q{"满足硬件队列<br/>直接提交条件？"}

    DIRECT["构造 SDMA SQE<br/>批量提交硬件队列"]
    STAGE["CopyStaged<br/>临时 CPU 缓冲区中转"]
    ACL["ACL / HAL<br/>Host 与设备间拷贝"]

    APP --> ENTITY --> COMPOSE
    COMPOSE --> HOST
    COMPOSE --> SDMA --> HWTS
    HWTS --> Q
    Q -->|满足| DIRECT
    Q -->|设备间拷贝未满足| STAGE
    HWTS --> ACL

    style COMPOSE fill:#fcf3cf
    style SDMA fill:#fcf3cf
    style HWTS fill:#abebc6
    style DIRECT fill:#abebc6
    style STAGE fill:#fcf3cf
```

主要新增及扩展的能力：

- Host 发起同卡双 die 数据搬运。
- 满足条件时通过硬件队列直接提交设备间拷贝。
- 批量构造和提交 SDMA 命令。
- Host 与设备之间的数据搬运。
- 双池不同地址类型之间的拷贝选择。
- 未满足直接搬运条件时的 CPU 中转。
- 异步任务完成检查。
- 解除内存映射前等待搬运完成。
- HWTS 命令对齐及资源安全释放。

主要源码：

- [hybm_compose_data_op.cpp](https://gitcode.com/GDD_ESCC/memfabric_hybrid/blob/08ea96cd/src/hybm/csrc/data_operation/host/hybm_compose_data_op.cpp)
- [hybm_data_op_sdma.cpp](https://gitcode.com/GDD_ESCC/memfabric_hybrid/blob/08ea96cd/src/hybm/csrc/data_operation/host/hybm_data_op_sdma.cpp)
- [hybm_hwts_sdma_engine.cpp](https://gitcode.com/GDD_ESCC/memfabric_hybrid/blob/08ea96cd/src/hybm/csrc/data_operation/host/hybm_hwts_sdma_engine.cpp)

关键 PR：[ #124](https://gitcode.com/GDD_ESCC/memfabric_hybrid/pull/124)、[#129](https://gitcode.com/GDD_ESCC/memfabric_hybrid/pull/129)。

# 七、AICore 驱动 AICPU 发起 SDMA 搬运

这是整个 fork 中架构改动较大、相对独立的一项能力。

允许正在执行的 AICore 算子主动发起数据传输。

## 7.1 设备侧搬运架构

```mermaid
flowchart LR
    subgraph HOST["Host 初始化阶段"]
        H1["SHMEM 初始化"]
        H2["SdmaOrchestrator"]
        H3["建立 SDMA 队列"]
        H4["部署并启动 AICPU Kernel"]

        H1 --> H2
        H2 --> H3
        H2 --> H4
    end

    subgraph DEVICE["310P 设备执行阶段"]
        AI["AICore<br/>执行计算算子"]
        API["put / get / signal"]
        MAIL["请求环形队列"]
        CPU["AICPU Kernel"]
        SQ["SDMA 提交队列"]
        SDMA["SDMA 硬件"]
        MEM["对端设备内存"]

        AI --> API --> MAIL
        MAIL --> CPU --> SQ --> SDMA --> MEM
        SDMA -->|完成通知| AI
    end

    H3 -.-> SQ
    H4 -.-> CPU

    style H2 fill:#abebc6
    style API fill:#abebc6
    style MAIL fill:#abebc6
    style CPU fill:#abebc6
```

## 7.2 AICPU 编排器

新增 `SdmaOrchestrator`，负责：

- 创建控制流和 SDMA 提交队列。
- 申请设备侧工作区。
- 部署和加载 AICPU Kernel。
- 配置各个 rank 的通信信息。
- 启动 AICPU Kernel。
- 管理 Kernel 运行周期。
- 检查运行状态及心跳。
- 停止 Kernel 并回收资源。

## 7.3 AICore 设备侧通信 API

| API | 功能 |
|---|---|
| `smem_shm_sdma_put` | 向对端写入数据 |
| `smem_shm_sdma_get` | 从对端读取数据 |
| `smem_shm_sdma_put_nbi` | 非阻塞写入 |
| `smem_shm_sdma_get_nbi` | 非阻塞读取 |
| `smem_shm_sdma_quiet` | 等待本地提交的操作完成 |
| `smem_shm_sdma_put_signal` | 写入数据并发送通知 |
| `smem_shm_sdma_signal_set` | 更新对端通知值 |
| `smem_shm_signal_test` | 判断通知条件是否满足 |
| `smem_shm_signal_wait_until` | 等待指定通知条件 |

## 7.4 设备侧性能优化

这部分后续又经过多轮优化，包含：

| 优化项 | 作用 |
|---|---|
| 环形请求队列 | 允许多个搬运请求排队 |
| Producer Mask | 指定哪些 AICore 可以提交请求 |
| Round Robin | 轮询不同生产者队列 |
| 空闲轮询优化 | 降低无请求时的轮询开销 |
| 批量提交 | 减少硬件队列提交次数 |
| Doorbell 批处理 | 合并硬件通知 |
| 同步等待优化 | 减少等待和重复检查 |
| 多 rank 调度 | 支持多个对端的请求处理 |

主要源码：

- [hybm_sdma_orchestrator.cpp](https://gitcode.com/GDD_ESCC/memfabric_hybrid/blob/08ea96cd/src/hybm/csrc/entity/hybm_sdma_orchestrator.cpp)
- [hybm_sdma_orch_kernel.cc](https://gitcode.com/GDD_ESCC/memfabric_hybrid/blob/08ea96cd/src/hybm/ops/hybm_kernel/hybm_sdma_orch_kernel.cc)
- [smem_shm_aicore_base_sdma.h](https://gitcode.com/GDD_ESCC/memfabric_hybrid/blob/08ea96cd/src/smem/include/device/smem_shm_aicore_base_sdma.h)

关键 PR：[ #26](https://gitcode.com/GDD_ESCC/memfabric_hybrid/pull/26)、[#61](https://gitcode.com/GDD_ESCC/memfabric_hybrid/pull/61)、[#72](https://gitcode.com/GDD_ESCC/memfabric_hybrid/pull/72)、[#85](https://gitcode.com/GDD_ESCC/memfabric_hybrid/pull/85)、[#117](https://gitcode.com/GDD_ESCC/memfabric_hybrid/pull/117)。

# 八、SDMA Inline Reduce 硬件归约

这个特性值得单独列出来，因为它已经超出了普通数据拷贝的范畴。

普通 SDMA 搬运执行：

\[
dst[i] = src[i]
\]

Inline Reduce 可以在数据搬运过程中完成：

\[
dst[i] = dst[i] + src[i]
\]

当前设备侧代码定义了：

```cpp
SMEM_SHM_SDMA_OP_ADD_FP32 = 1,
SMEM_SHM_SDMA_OP_ADD_FP16 = 2,
```

```mermaid
flowchart LR
    subgraph NORMAL["普通搬运后执行归约"]
        A["Rank 0 数据"] --> B["SDMA 搬运"]
        B --> C["Rank 1 临时内存"]
        C --> D["Vector 核执行加法"]
        E["Rank 1 原始数据"] --> D
        D --> F["结果"]
    end

    subgraph INLINE["Inline Reduce"]
        G["Rank 0 数据"] --> H["SDMA 搬运并求和"]
        I["Rank 1 原始数据"] --> H
        H --> J["结果"]
    end

    style H fill:#abebc6
```

这项能力可以减少额外的数据读写及 Vector 核参与，为 AllReduce 和通算融合提供底层支持。

关键 PR：[ #18](https://gitcode.com/GDD_ESCC/memfabric_hybrid/pull/18)。

# 九、矩阵乘与 AllReduce 通算融合

这一部分虽然放在 `examples/fused_ops` 下，但包含实际可构建和执行的算子实现，应当作为独立功能统计。

目前已经合入三个 310P3 算子工程。

| 算子 | 功能 | PR |
|---|---|---|
| `smem_mm_ar_310p3` | MatMul + AllReduce，Vector 核求和 | [#106](https://gitcode.com/GDD_ESCC/memfabric_hybrid/pull/106) |
| `smem_mm_iar_310p3` | MatMul + AllReduce，SDMA 求和 | [#107](https://gitcode.com/GDD_ESCC/memfabric_hybrid/pull/107) |
| `smem_mm_iar_310p3_B` | SDMA 归约的另一种融合算子实现 | [#108](https://gitcode.com/GDD_ESCC/memfabric_hybrid/pull/108) |

以 TP=2 张量并行为例。

```mermaid
flowchart TB
    X["输入矩阵 X"]

    X --> M0["Rank 0<br/>MatMul"]
    X --> M1["Rank 1<br/>MatMul"]

    W0["权重分片 W0"] --> M0
    W1["权重分片 W1"] --> M1

    M0 --> Y0["局部计算结果 Y0"]
    M1 --> Y1["局部计算结果 Y1"]

    Y0 --> AR["SHMEM + SDMA<br/>AllReduce"]
    Y1 --> AR

    AR --> R0["Rank 0<br/>Y0 + Y1"]
    AR --> R1["Rank 1<br/>Y0 + Y1"]

    style AR fill:#abebc6
```

这一层将前面新增的设备通信、通知机制和硬件归约能力用于实际模型计算。

源码目录：[examples/fused_ops](https://gitcode.com/GDD_ESCC/memfabric_hybrid/tree/08ea96cd/examples/fused_ops)。

# 十、推理框架及缓存系统集成

| 集成对象 | 完成的工作 | 代码性质 |
|---|---|---|
| vLLM Ascend | 310P3 融合算子框架适配 | 框架补丁 |
| vLLM + MemCache | KV Cache、前缀缓存复用场景 | 集成及测试代码 |
| Mooncake | 310P 数据传输相关集成 | 集成及测试代码 |
| Qwen 模型 | 不同前缀复用比例的验证 | 推理测试 |
| Python | 设备侧 SDMA 相关配置暴露 | Python 接口修改 |

主要目录：

- [vllm-ascend-patch](https://gitcode.com/GDD_ESCC/memfabric_hybrid/tree/08ea96cd/examples/fused_ops/vllm-ascend-patch)
- [examples/vllm_test](https://gitcode.com/GDD_ESCC/memfabric_hybrid/tree/08ea96cd/examples/vllm_test)

这些工作说明 fork 已经从底层内存共享和通信，进一步延伸到实际大模型推理场景。

# 十一、测试、性能评估及工程化能力

除上述运行时功能外，fork 还积累了大量测试和工程化资产。

| 方向 | 主要内容 |
|---|---|
| 310P 硬件能力矩阵 | 17 组硬件能力实验 |
| BM Benchmark | 内存池双 die、多 rank 带宽 |
| Memory Copy Benchmark | 不同地址和拷贝路径的性能对比 |
| SHMEM Benchmark | 设备侧通信性能 |
| AllReduce Benchmark | 集合通信及归约性能 |
| Signal Benchmark | 设备通知性能 |
| AICPU 部署工具 | Kernel 部署、检查、诊断 |
| 稳定性测试 | 长时间执行、请求丢失、重复初始化 |
| 安装包测试 | 构建、安装和部署验证 |
| Python 测试 | Python 接口及功能验证 |

其中 [310p-capability_matrix](https://gitcode.com/GDD_ESCC/memfabric_hybrid/tree/08ea96cd/310p-capability_matrix) 比较有价值，包含 IPC、VMM、跨卡共享、P2P、虚拟地址预留、搬运带宽等底层能力探索，能够解释很多设计决策的来源。

# 十二、最终特性清单

如果我们只关注功能模块，排除文档、测试、Benchmark 和普通示例，可以整理成以下清单。

| 编号 | 所属模块 | 特性 | 实现方式 |
|---:|---|---|---|
| 1 | Global Memory Manager | 310P HBM VMM 内存池 | 扩展 |
| 2 | Global Memory Manager | DRAM 跨进程共享 | 扩展 |
| 3 | BM | HBM + DRAM 双池 | 扩展 |
| 4 | BM | 双池内存扩容及回滚 | 扩展 |
| 5 | Global Memory Manager | 多 rank 全局地址管理 | 扩展 |
| 6 | Common | 物理卡和 die 拓扑识别 | 新增 |
| 7 | Common | 多 rank P2P 资源预检 | 新增 |
| 8 | Global Memory Manager | P2P 访问及引用管理 | 扩展 |
| 9 | TRANS | VMM 用户缓冲区管理 | 新增 |
| 10 | TRANS | VMM 共享句柄注册表 | 新增 |
| 11 | TRANS | ACL IPC 用户内存共享 | 扩展 |
| 12 | TRANS | 用户内存注册、注销及清理 | 扩展 |
| 13 | TRANS | 双向通信及多 rank 适配 | 扩展 |
| 14 | Data Operation | Host 发起 310P SDMA 搬运 | 扩展 |
| 15 | Data Operation | HWTS 硬件队列执行引擎 | 新增 |
| 16 | Data Operation | 双池拷贝选择及批量搬运 | 扩展 |
| 17 | SHMEM | AICore 设备侧 SDMA API | 新增 |
| 18 | Entity | AICPU 编排器 | 新增 |
| 19 | HYBM OPS | AICPU SDMA Kernel | 新增 |
| 20 | SHMEM | AICPU 自动部署和运行管理 | 新增 |
| 21 | SHMEM | 设备侧异步请求队列 | 新增 |
| 22 | SHMEM | 设备侧 Signal 通知和同步 | 新增 |
| 23 | SHMEM | Producer Mask 和多队列调度 | 新增 |
| 24 | SHMEM | FP16、FP32 Inline Reduce | 新增 |
| 25 | 融合算子 | MatMul + AllReduce | 新增 |
| 26 | 融合算子 | MatMul + SDMA Inline Reduce | 新增 |
| 27 | 推理框架 | vLLM Ascend 融合算子适配 | 新增 |

# 十三、对后续迁移到 1.5 的建议

如果以此为依据重新规划 1.5 的迁移工作，我建议按照功能依赖关系拆分。

| 优先级 | 迁移内容 | 对应工作 |
|---|---|---|
| P0 | 310P 内存池化及 Host 搬运 | #119 已开展，需要核对 #122、#124、#129 后续改动 |
| P0 | AICore + AICPU + SDMA | #121 已开展 |
| P0 | TRANS 注册、注销、双向通信 | 单独迁移并适配 1.5 的 TRANS 架构 |
| P1 | 多 rank 拓扑及 P2P 管理 | 核查覆盖情况，补充真机验收 |
| P1 | 通算融合算子 | 独立迁移三个算子工程 |
| P1 | vLLM Ascend 框架适配 | 随融合算子迁移 |
| P2 | MemCache、Mooncake 集成 | 验证上层实际使用场景 |
| P2 | Benchmark 和能力矩阵 | 建立迁移前后的性能及能力对照 |

特别需要注意，**最新 1.2 主干已经发生了 #124 和 #129 两次重要的 Host 搬运架构及资源管理调整**。之前完成的 #119 需要重新对照这两个 PR，才能判断其功能和实现是否与最新 1.2 主干一致。

另外，当前 `src/hybm/csrc/transport/` 目录与原生 1.2 仍然没有源码差异。此次 fork 的主要技术积累集中在内存管理、SDMA 数据操作、设备侧编排和融合算子，没有发现新增的 310P 专用 RDMA 传输管理器。

以上是本次基于最新主干的源码盘点，未将尚未合入的实验分支计入，也没有重新执行真机测试。
