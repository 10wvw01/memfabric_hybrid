---
date: 2026-11-19
slug: a3-hccs-dram
description: 用 lsmem 和 mfcli 排查 Atlas A3 的 HCCS 可用内存，并验证 BIOS 调整前后的变化。
categories:
  - 部署实践
tags:
  - MemFabric Hybrid
  - Atlas A3
  - HCCS
  - DRAM 池化
---

# 扩大 Atlas A3 上 MemFabric Hybrid 可池化的 DRAM

在 Atlas A3 上通过 Device SDMA（HCCS）池化主机 DRAM 时，即使 Linux 显示还有空闲内存，MemFabric Hybrid 初始化内存池仍可能报出 `Try HalMemCreate ret: 6`。HCCS 能访问多少 DRAM，取决于主机的 DRAM 物理地址有多少落在 HCCS 的地址窗口内。

先用 `lsmem` 确认 DRAM 的地址分布，再用 `mfcli mem scan` 估算 HCCS 地址范围内当前可用的内存。如果瓶颈出在物理地址布局，可以通过对应机型的 BIOS 补丁调整 DRAM 的地址映射。

<!-- more -->

## 用物理地址确认瓶颈

在 A3 主机上运行以下命令，查看在线内存块的 `RANGE` 列。

```bash
lsmem --output RANGE,SIZE,STATE
```

将在线内存块的地址区间与下列 HCCS 地址窗口取交集。交集的总大小是该物理地址布局下可参与 HCCS 池化的容量上限。

| 起始地址（含） | 结束地址（不含） |
| --- | --- |
| `0x29580000000` | `0x34000000000` |
| `0xa9580000000` | `0xb4000000000` |
| `0x129580000000` | `0x134000000000` |
| `0x1a9580000000` | `0x1b4000000000` |

如果地址重合范围已经足够，请检查扫描时的空闲内存、连续内存段和 NUMA 配置。驱动与内核的兼容性也可能引发相同报错。参见 [MemFabric Hybrid 的 HalMemCreate 排查说明](../../wiki/FAQ/FAQ.md#halmemcreate)。

## 用 mfcli 记录升级前的可用容量

使用已安装 MemFabric Hybrid 的 Python 环境运行以下命令，并确保当前用户可以读取 `/proc/kpageflags`。

扫描内存期间不要启动推理服务。

```bash
mfcli mem scan
mfcli mem scan -m 2
```

检查扫描开始时是否显示 `mode=range`，并记录各 NUMA 节点的结果和汇总行 `Total free`。默认按 1 GB 规格扫描，`-m 2` 按 2 MB 规格扫描。扫描参数见 [mfcli 命令行工具](../../wiki/user_guide/basic_configuration/mfcli.md)。

## 通过 BIOS 调整 DRAM 地址映射

以下补丁来自本文引用的部署案例。执行升级前，请按华为支持站点的版本说明核对服务器型号、当前固件版本和升级路径，并安排可以重启服务器的维护窗口。

- **Atlas 900 A3 SuperPoD**。从 [1.0.8.1 版本及补丁下载页][superpod-bios] 获取并解压 `Atlas-900-A3-SuperPoD-BIOS_32.85.zip`。
- **Atlas 800T A3/Atlas 800I A3**。从 [1.0.5.1 版本及补丁下载页][800t-bios] 获取并解压 `Atlas-800T-A3-Atlas-800I-A3-BIOS_32.85.zip`。

1. 登录服务器的 iBMC 管理页面，打开**固件升级**页面。
2. 在**固件更新**中上传解压后的 BIOS 补丁文件，启动升级并等待完成。
3. 重启服务器，进入 BIOS 设置，将 `MSD Base Address Adjust` 设为 `enable`。保存设置并按提示重启，使新的 DRAM 地址映射生效。

## 比较调整前后的地址范围和扫描结果

新配置生效后，再次运行 `lsmem`，确认在线 DRAM 与 HCCS 地址窗口的重合范围是否扩大。用相同的 `mfcli` 命令重新扫描，分别比较 1 GB 和 2 MB 规格的结果。尽量保持前后两次扫描时的业务负载相近，进程占用和内存碎片都会影响读数。最后，使用目标容量初始化 MemFabric Hybrid 内存池，确认实际能否申请到所需内存。

## 两台 A3 服务器的部署记录

以下结果来自 [MemCache 原始部署案例][memcache-case]。补丁生效后，两台服务器的 DRAM 地址均落入 HCCS 可访问范围。

| 服务器内存规格 | 调整前 DRAM 与 HCCS 地址窗口的重合容量 | 调整后案例结果                               |
| ------- | ------------------------- | ------------------------------------- |
| 1 TB    | 0 GB                      | 可用容量接近 1 TB。（部分机型扫出来仍然很低，不影响，直接拉服务即可） |
| 2 TB    | 约 680 GB                  | 可用容量接近 2 TB。（部分机型扫出来仍然很低，不影响，直接拉服务即可） |

## Q&A

### 为什么 `mfcli mem scan -m 2` 的结果会比默认扫描低很多？

下面是一台 Atlas A3 服务器的默认扫描日志节选。`mode=range` 表示扫描器只统计落在 HCCS 地址窗口内的空闲内存。

```text
$ mfcli mem scan
[mem_scan] soc name: Ascend910_9382
[mem_scan] start: ... min_mb=1024, ... zone_page=0x400000, soc=ASCEND_910C, mode=range
...
Total free :  1795.00 GB
```

`zone_page=0x400000` 表示扫描器按 4 MiB 对齐每段连续空闲内存。当 `-m 2` 指定的 2 MiB 小于这个对齐粒度时，扫描器对每个完整的 4 MiB 区间只计入 2 MiB。默认扫描则按 1 GiB 向下取整。假设一段连续空闲内存恰好有 1 GiB，起始地址也满足 4 MiB 对齐，默认扫描会计入 1 GiB。

两种结果的差距取决于连续空闲段的大小和分布。判断能否申请到目标容量时，以实际内存池初始化的结果为准。

[superpod-bios]: https://support.huawei.com/enterprise/zh/atlas-computing/atlas-900-a3-superpod-pid-261207247/software/269547276?idAbsPath=fixnode01|23710424|251366513|22892968|252309113|261207247

[800t-bios]: https://support.huawei.com/enterprise/zh/atlas-computing/atlas-800t-a3-pid-261716443/software/269547277?idAbsPath=fixnode01|23710424|251366513|22892968|252309113|261716443

[memcache-case]: https://ascend-memcache.readthedocs.io/zh-cn/latest/user_guide/deployment_guide/MemCache%E6%89%A9%E5%A4%A7A3%E5%8F%AF%E7%94%A8%E5%86%85%E5%AD%98%E7%A9%BA%E9%97%B4/
