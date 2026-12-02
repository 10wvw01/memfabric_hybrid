# MemFabric的client故障解决方案

## ConfigStore基础流程

ConfigStore基础流程参考[ConfigStore集群管理原理解析及基于etcd的高可用方案](./ConfigStore集群管理原理解析及基于etcd的高可用方案.md)的描述。

## SmemNetGroupEngine

MemFabric的ConfigStore采用server+client架构，两者通过KV语义交互，server不感知client存储的具体内容。client不存储任何数据，其主要依赖如etcd的持久化能力和选主能力来保障server故障之后重新选主和恢复server上存储的kv数据。

`SmemNetGroupEngine`是MemFabric的集群核心组件，基于ConfigStore的kv接口实现，负责MemFabric的集群交互和故障恢复。

MemFabric主要对外呈现trans、shm、bm三种语义，本文的讨论范围如下：

| 场景 | 是否支持扩容 | 是否涉及故障恢复 | 本文是否讨论 |
|-----|-----|-----|-----|
| shm | 否（固定大小集群）| 否| 不讨论 |
| trans/bm | 是 | 是 | 讨论（共用同一套集群管理框架）|

下文所有内容默认针对 trans/bm 场景。

### 主要数据结构

`SmemGroupInfo`是`SmemNetGroupEngine`的核心数据结构，作为Server侧SMEM_GROUP_LISTEN_EVENT_KEY的value存在。Client通过CAS尝试修改该结构体，修改成功后通过watch广播给所有Client，由此触发集群事件或宣告事件结束。

```C++
struct SmemGroupInfo {
    // dynamic info
    uint32_t version;
    uint32_t groupSize;
    uint32_t curEvent;
    uint32_t targetRank;
    uint32_t submitRank;
    uint64_t joinedRanksBitmap[RANK_BITS_U64_COUNT];
};
```

各变量含义如下：

| 字段 | 含义 |
|-----|-----|
| version | 版本号。奇数表示事件开始（集群加锁），偶数表示事件结束（集群解锁） |
| groupSize | 已join的rank数量，包括当前正在join的rank |
| curEvent | 当前事件类型，取值参考GroupEventType |
| targetRank | 本次事件的目标rank（每个client有唯一rank，可由autoRank方式生成或用户配置），比如join/leave的rank |
| submitRank |本次事件的提交rank，即发起本次事件的rank |
| joinedRanksBitmap | 集群中已join的rank的bitmap；每次join/leave都会同时修改groupSize和joinedRanksBitmap |

### 事件类型

`GroupEventType`是事件类型，当前主要有：

| 事件 | 含义 |
|-----|-----|
| JOIN_EVENT | join事件，加入集群 |
| LEAVE_EVENT | leave事件，退出集群 |
| RECOVER_EVENT | 修复事件，server故障后重连发起 |
| LINK_DOWN_EVENT | 断链事件，server感知到某个client断链后广播给所有client，由任一client发起该事件，将故障client移除集群 |
| NULL_EVNET | 空事件，表示事件结束 |

### 监听线程与同步机制

Client 侧采用 **“双监听线程 + 共享同步上下文”** 模型，两类线程独立唤醒，避免网络监听被事件处理阻塞。

| 线程 / 对象 | 类型 | 职责 | 唤醒条件 | 关联上下文 / 状态 |
|:---|:---|:---|:---|:---|
| `eventListenThread_` | 事件监听线程 | 向 Server 发起 `watch`，接收并处理**所有集群事件** | `eventListenSignal_`（Server 发送 watch 结果时唤醒） | `eventCtx_`：事件队列与接收结果 |
| `linkListenThread_` | 断链监听线程 | 接收 Server 广播的**断链信息**，在本地尝试发起断链事件 | `linkListenSignal_`（Server 发送断链信息时唤醒） | `linkCtx_`：已接收的断链信息 |

**同步与状态对象一览：**

| 类别 | 对象 | 用途 |
|:---|:---|:---|
| 事件接收上下文 | `eventCtx_`、`linkCtx_` | 分别保存事件监听线程和断链监听线程的接收状态 |
| 线程唤醒信号 | `eventListenSignal_`、`linkListenSignal_` | 分别唤醒对应监听线程 |
| 用户操作同步 | `localOpSignal_` / `localOpRet_` | 用户执行 **Join/Leave** 时等待事件处理结果 |
| 断链操作同步 | `linkOpSignal_` / `linkOpRet_` | 断链线程发起事件后等待事件处理结果 |
| 高优先级计数 | `currentLeaveCount_` | 单独统计 **Leave 事件**数量，用于快速判断队列中是否存在高优先级 Leave |
| 高优先级计数 | `currentLinkDownCount_` | 统计断链信息数量。**Join 事件处理前会检查该值**，若存在断链则终止 Join，避免在集群不稳定时加入 |
| 版本校验 | `lastSubmitVersion_` | 本 Rank 上一次提交事件的 Version。用于处理新 Client 被分配旧 Rank 时，识别旧事件是否已无效并广播事件结束 |
| 超时检测 | `lastUpdateTime_` | 上一次事件更新时间。用于识别事件长时间未更新，触发检查 `submitRank` 是否已离线，从而广播事件结束、释放集群锁 |
| Server 侧存活集合 | `aliveRankSet_` | Server 侧维护的 Map，记录已与 Server 建链的 Rank 信息 |

### 正常流程分析

#### join

下面简单示意有两个进程并发join时无故障处理流程，进程A抢先更新事件成功，然后优先完成join，进程B等待进程A完成join后重新更新事件也完成join。

![image.png](https://raw.gitcode.com/user-images/assets/7672916/439c15b4-9244-410f-a69a-248c03da0c8f/image.png 'image.png')

#### join_handle

创建SmemNetGroupEngine时需要注册join/leave的handle，用于执行join/leave的本地处理。以**bm场景**为例：

join的主要步骤：export-->import-->mmap，参见`SmemBmEntry::JoinHandle`。

| 步骤 | 说明 |
|:---|:---|
| **Export** | 将本地导出的信息写入 ConfigStore，Key 为 **`prefix_key`**（前缀固定、以 Rank 为后缀，保证每个 Rank 唯一）。正在 Join 的 Rank 查询**所有已加入 Rank 的 prefix_key**；已加入的 Rank 只获取**当前 Join Rank 的 prefix_key**。具体实现见 `GroupGatherPrefixKey` |
| **Import / Mmap** | 各 Rank 执行 `hybm_import` 和 `hybm_mmap`。由于底层驱动限制，**必须保证顺序性**：所有 Rank 完成 Import 后才能进行 Mmap。同时，为处理部分 Rank 异常，Import/Mmap 后需做一次 **Barrier 操作**并收集所有 Rank 的执行结果（`GroupGatherResult`） |

#### leave

leave相对简单，仅需要remove掉对应rank在join时import到本进程的内容即可，具体可以查看函数`SmemBmEntry::LeaveHandle`。

### client故障场景分析

基础处理流程如下，主要依赖感知断链消息来触发linkdown事件，从而清理故障rank。

![memfabric的client故障.JPG](https://raw.gitcode.com/user-images/assets/7672916/89b0006b-bf91-41f4-8979-fe8faf4b515f/memfabric的client故障.JPG 'memfabric的client故障.JPG')

#### 所有rank都故障

该场景主要依赖server侧感知到整个集群都断链了，发现`aliveRankSet_`为空，就会清理所有残留key，让集群恢复到初始状态，参见函数`AccStoreServer::LinkBrokenHandler`。

#### event的submitRank故障

一般情况下，submitRank故障，集群中其它rank会收到断链消息，并将当前event回退。

**边界时序（需要额外处理）：**

- A和server建链并发起join事件。
- B和server建链。
- A断链，join事件未完成。
- B发起断链监听，没有来得及收到断链消息，同时server检查到`aliveRankSet_`不为空，因此不会清理残留信息。

**处理方式（两层保底）**

- 第一层：依赖`lastUpdateTime_` 检测到当前event长时间未更新(当前超时时间为`SMEM_EVNET_KEEP_TIME`)，从而触发client去server查询submitRank是否存活，发现submitRank已离线，从而发起join事件终止操作。
- 第二层：如果B尚未触发超时，而C被分配了一个与A相同的rank，并和server成功建链，这时候B去server查询存活会发现submitRank并没有离线，则无法发起事件终止操作。但是，该场景下，可以由C去发现submitRank和自己相同，从而发起join事件终止操作。具体操作参见`SmemNetGroupEngine::TryCleanOldEvent`。

#### 同名rank故障后又join

因为memfabric支持autorank，即支持server自动分配rank，当某个client故障后，该client的rank就空出来了，有新client和server建链时，就有可能分配这个rank给它，这就会产生一种场景：

- clientA的rank=x,和server建链并发起join。
- clientA故障，server广播rank=x的断链消息。
- clientB和server建链并分配了rank=x，然后发起join。

可能存在B先抢到了event，集群中其它client虽然收到了断链消息但是因为已有join事件，无法发起event回退。这种情况需要让B在join前，发现集群中已有同名rank，则优先发起该rank的leave事件，即同一个rank不能重复join。

#### client故障感知

client当前主要依赖以下几种方式识别某个rank的故障：

- server主动广播的断链消息。
- 某个rank持有事件长时间未结束，主动向server查询该rank是否存活。
- Get操作长时间未结束，即在做类似barrier等操作时等待太久，主动向server查询集群中是否有rank已经离线。

### server故障场景分析

- server故障场景依赖etcd或其它组件完成主备倒换，需要拉起一个新的server，并让各个client向该server建链。
- 备server处理逻辑为：被etcd选为主或被动地感知到有client的建链，则触发recover，进去recover状态，仅接受重连的client，不接受新链接，recover状态结束后（有固定时长）才支持新链接。
- 在client发现和旧server断链后，自身会进入recover状态，当前状态不能正常工作，当server的recover结束后，会广播一个消息，通知各个client能正常工作了，并且告知recover阶段重连的所有rank信息，由client确认哪些rank离线了，从而发起linkdown事件。
- 每个client在向备server建链后，都会同步一下server当前的event信息，如果server没有该信息则尝试把本地的event信息写入server侧，同时刷新自身的prefix_key到server侧。

![image.png](https://raw.gitcode.com/user-images/assets/7672916/3cc65f64-237b-4e7d-8076-264867b17fe1/image.png 'image.png')
