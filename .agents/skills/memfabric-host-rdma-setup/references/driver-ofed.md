# 驱动层：DOCA-OFED + npu_peermem 现场记录

> 场景：openEuler 22.03 LTS-SP4 + 6.6.0-132 内核 + ConnectX-7 + Ascend 950(A3)，`host_rdma` 传输。
> 全部命令与输出来自 2026-12-07 ~ 12-12 在 `80.5.17.34` / `80.5.17.38` 的实测。

## §1 实测基线

| 项 | 值 | 获取方式 |
|---|---|---|
| OS | openEuler 22.03 (LTS-SP4) | `grep PRETTY_NAME /etc/os-release` |
| 内核 | `6.6.0-132.0.0.111.oe2403sp3.aarch64` | `uname -r` |
| 网卡 | `enp6s0np0`，200000 Mb/s，`operstate=up` | `cat /sys/class/net/enp6s0np0/speed` |
| RDMA 设备 | `mlx5_0` | `ibv_devices` |
| 链路速率 | 200 Gb/sec (4X HDR) | `/sys/class/infiniband/mlx5_0/ports/1/rate` |
| 链路层 | **Ethernet**（即 RoCE v2） | `/sys/class/infiniband/mlx5_0/ports/1/link_layer` |
| 链路状态 | `state = 4: ACTIVE`，`phys_state = 5: LinkUp` | `ibv_devinfo -d mlx5_0` |
| 固件 | `20.36.1010` | 同上 |
| MTU | `max_mtu: 4096` / `active_mtu: 4096` | 同上 |
| PCI ID | `15B3:101B`（ConnectX-7） | `/sys/class/infiniband/mlx5_0/device/` |

> 显示 `4X HDR` 但 `link_layer = Ethernet` ⇒ 实际是 **RoCE v2 over 200GbE**，不是 IB HDR。GID 按 RoCE v2 选。

GID 表（现场）：

```
gid[0] fe80:...:ba59:9fff:fed0:8e5a  type=IB/RoCE v1   ← IPv6 link-local
gid[1] fe80:...:ba59:9fff:fed0:8e5a  type=RoCE v2
gid[2] 0000:...:ffff:c0a8:6402       type=IB/RoCE v1   ← IPv4-mapped 192.168.100.2
gid[3] 0000:...:ffff:c0a8:6402       type=RoCE v2      ← 用这个
gid[4] fe80:...:2f65:120b:09b8:38f7  type=IB/RoCE v1
gid[5] fe80:...:2f65:120b:09b8:38f7  type=RoCE v2
```

`192.168.100.2 → c0a8:6402`，即 **gid index 3** 是 IPv4 对应的 RoCE v2 GID。

## §2 选包：按内核，不按 `os-release`

这是整个配置最容易搞错的一步。现场最初装 OFED 5.9 装给了 5.10，而机器实际跑 6.6，导致后续验证全部失效。

### 2.1 核心矛盾

```bash
$ grep PRETTY_NAME /etc/os-release
PRETTY_NAME="openEuler 22.03 (LTS-SP4)"       ← 显示 22.03
$ uname -r
6.6.0-132.0.0.111.oe2403sp3.aarch64           ← 实际是 24.03 的内核
                  └──┬──┘
                oe2403 = openEuler 24.03
```

两台节点的对照：

| 节点 | `os-release` | `uname -r` | 应选包 |
|---|---|---|---|
| 34 | openEuler 22.03 SP4 | `...oe2403sp3.aarch64` | `_openeuler2403` |
| 38 | openEuler 24.03 SP4 | `...oe2403sp4.aarch64` | `_openeuler2403` |

### 2.2 内核串 → 发行版标识

```
6.6.0-132.0.0.111.oe2403sp3.aarch64
└─┬─┘ └──────┬──────┘└──┬───┘
 6.6       oe2403      sp3
  │          │          └─ Service Pack（不进包名！）
  │          └─ openEuler 24.03 → _openeuler2403
  └─ 内核主版本
```

```bash
KREL=$(uname -r)
case "$KREL" in
  *oe2403*) DOCA_DISTRO=openeuler2403 ;;
  *oe2203*) DOCA_DISTRO=openeuler2203 ;;
  *) echo "未知 openEuler 内核: $KREL，需查 DOCA 下载页确认"; exit 1 ;;
esac
echo "内核 $KREL → DOCA 包后缀 $DOCA_DISTRO"
```

包名只有 `openeuler2203` / `openeuler2403`，**没有 `sp` 后缀**。

### 2.3 判断某 OFED 版本支不支持当前内核（四法，按可靠性排）

**不要只看 `configure` rc=0**：5.9 的 configure 在 6.6 上 rc=0，`make` 立刻挂。

```bash
# 方法 A：看兼容层目录结构（最快，不用编译）
SRC=/path/to/ofa_kernel-XXXX/source
ls $SRC/compat/    | grep -E "^compat-[0-9]" | sort -V | tail -3   # 旧结构，最高到 4.1 ⇒ 6.6 必失败
ls $SRC/backports/ | wc -l                                        # 新结构，2610 有 379 个

# 方法 B：grep 已知不兼容 API
grep -rn "uuid_le" $SRC/compat/                          # 有输出 ⇒ 未适配 6.x（改名 guid_t）
grep -rn "return blk_mq_map_queues" $SRC --include="*.c" # 有输出 ⇒ 未适配 6.x（变 void）

# 方法 C：发布年代
#   5.9(2023-02) ~5.15 | 24.10 ~6.8 | 2610(2026-10) 6.6 已验证

# 方法 D：实际编译（最可靠，慢）
cd $SRC && nohup ./configure --kernel-version=$(uname -r) > /tmp/cfg.log 2>&1 &
make -j$(nproc) modules 2>&1 | tee /tmp/make.log    # 必须看到 LD [M] .../ib_core.ko
```

对比表：

| 版本 | 兼容层 | 数量 | 6.6 内核 |
|---|---|---|---|
| OFED 5.9 | `compat/compat-3.11.c` ... `compat-4.1.c` | 7 | ❌ |
| DOCA-OFED 2610 | `backports/0001-...` ... `0381-...` | 379 | ✅ |

### 2.4 错误示范（现场最初状态，一切失败的根因）

```bash
$ uname -r
6.6.0-132.0.0.111.oe2403sp3.aarch64
$ readlink -f /usr/src/ofa_kernel/default
/usr/src/ofa_kernel/aarch64/5.10.0-216.0.0.115.oe2203sp4.aarch64   ← OFED 装给 5.10
$ modinfo mlx5_ib | grep filename
/lib/modules/6.6.0-132.../kernel/drivers/infiniband/hw/mlx5/mlx5_ib.ko.xz   ← 内核原生版
```

联锁后果：

```
OFED 装给 5.10 → 6.6 的 extra/ 无 OFED 模块 → ib_core/mlx5_ib/ib_uverbs 全是内核原生版
→ /proc/kallsyms 里 ib_register_peer_memory_client 来自 [ib_uverbs] 而非 [ib_core]
→ npu_peermem 能 insmod，但 mlx5_ib 不遍历 peer_memory_list
→ ibv_reg_mr(HBM) → errno=14 EFAULT
```

排查四连（任何一步不对就重新选包）：

```bash
readlink -f /usr/src/ofa_kernel/default        # 只反映编译 peermem 时的 symvers 来源，不是生效依据
ls /lib/modules/$(uname -r)/extra/mlnx-ofa_kernel/drivers/infiniband/core/   # 真正判据
modinfo ib_core | grep filename                # 必须含 extra/mlnx-ofa_kernel
modinfo mlx5_ib | grep filename                # 同上
grep ib_register_peer_memory_client /proc/kallsyms   # 必须 [ib_core]
```

### 2.5 决策速查

| `uname -r` 含 | 包后缀 | 最低 OFED | 备注 |
|---|---|---|---|
| `oe2403`（6.6） | `openeuler2403` | **2610** | 需 backports |
| `oe2203`（5.10） | `openeuler2203` | 5.9 可，建议 ≥24.10 | 旧 compat 够用 |
| `eulerosv2r15`（6.6） | 查 DOCA 页 → `openeuler2403` | 2610 | 内核同源 |
| 其他 | 查 <https://developer.nvidia.com/doca-downloads> | — | 页面有全部 distro_name |

## §3 下载、解包

**MLNX_OFED 已并入 DOCA-Host，`content.mellanox.com/ofed/*` 全部 404**（含曾经有效的 5.9 包）。

```bash
KREL=$(uname -r)
case "$KREL" in *oe2403*) DISTRO=openeuler2403 ;; *oe2203*) DISTRO=openeuler2203 ;; *) exit 1 ;; esac
VER=DOCA_v3.6.1
PKG=doca-host-3.6.1-016000_26.10_${DISTRO}.aarch64.rpm
PKG_PATH=/path/to/doca_pkgs/${PKG}

curl -L -o ${PKG_PATH} "https://www.mellanox.com/downloads/DOCA/${VER}/host/${PKG}"
ls -l ${PKG_PATH}
# openeuler2403: 417270733 字节；openeuler2203: 420560421 字节（与 Content-Length 一致）
rpm --checksig ${PKG_PATH}          # 期望 "...: digests signatures OK"
curl -sIL "https://www.mellanox.com/downloads/DOCA/${VER}/host/${PKG}" | grep -i content-length
```

下载链路（先 301 跟随）：`www.mellanox.com/downloads/DOCA/...` → `content.mellanox.com/DOCA/...` → 200。
`os-release` 与内核不一致时，两个发行版都下（多 400 MB）更稳，但**安装必须用与内核匹配的那个**。

```bash
EXTRACT=/path/to/doca_extract
rpm2cpio ${PKG_PATH} | cpio -idmv -D ${EXTRACT}
# ${EXTRACT}/usr/share/doca-host-3.6.1/repo/Packages/  ← 63 个 rpm
#   mlnx-ofa_kernel-2610.0.77-1.aarch64.rpm         36 KB，无 .ko（预编译包不含模块！）
#   mlnx-ofa_kernel-dkms-2610.0.77-1.aarch64.rpm    DKMS 版
#   mlnx-ofa_kernel-source-2610.0.77-1.aarch64.rpm  3.7 MB，真正的源码
#   doca-ofed-3.6.1-016000.aarch64.rpm              OFED 元包
#   dkms-3.4.3-1.noarch.rpm
# cpio 只展开文件、不装 rpm；源码目录要先装源码子包才会出现：
SRC_RPM=$(ls ${EXTRACT}/usr/share/doca-host-3.6.1/repo/Packages/mlnx-ofa_kernel-source-*.rpm)
rpm -ivh ${SRC_RPM}
# 安装后源码在 /usr/src/ofa_kernel-2610.0.77-1/source
```

新旧机制对比：

| 项目 | OFED 5.9（旧） | DOCA-OFED 2610（新） |
|---|---|---|
| 内核适配 | `compat/compat-3.x.c` 逐个补丁 | `backports/` 379 个补丁 |
| `uuid_le` | ❌ 未处理 | ✅ 改 `guid_t` |
| `blk_mq_map_queues` | ❌ 带 `return` | ✅ 改无返回值 |
| `.ko` 来源 | 预编译 + `--add-kernel-support` | **DKMS 或 source 现场编译** |
| 安装入口 | `mlnxofedinstall` | `doca-host` 离线仓库 |

## §4 编译与安装

```bash
cd /usr/src/ofa_kernel-2610.0.77-1/source
./configure --kernel-version=$(uname -r) > /tmp/ofa_configure.log 2>&1   # 20~30 分钟，前台等它结束
tail -5 /tmp/ofa_configure.log    # config.status: creating config.h / === configure rc=0 ===
# 确需后台时：nohup ./configure ... & CFG_PID=$!; wait $CFG_PID; tail -5 /tmp/ofa_configure.log

make -j$(nproc) modules 2>&1 | tee /tmp/ofa_make.log    # 必须见 LD [M] .../ib_core.ko

KVER=$(uname -r)
make install-modules DESTDIR=/ INSTALL_MOD_DIR=extra/mlnx-ofa_kernel kernelver=$KVER
depmod -a
```

5.9 在 6.6 上的真实失败形态（用于识别「装错版本」）：

```
compat/pci.c: include/linux/mod_devicetable.h:725:9: error: unknown type name 'uuid_le'
block/blk-mq-rdma.c:65: error: void value not ignored as it ought to be
```

验证 OFED 生效：

```bash
grep -E "ib_register_peer_memory_client|peer_memory_list" /proc/kallsyms | head
#   d peer_memory_list               [ib_core]
#   T ib_register_peer_memory_client [ib_core]
modinfo ib_core  | grep filename   # .../extra/mlnx-ofa_kernel/.../ib_core.ko
modinfo mlx5_ib  | grep filename   # .../extra/mlnx-ofa_kernel/.../mlx5_ib.ko
ibv_devinfo -d mlx5_0 | grep -E "state|link_layer"
```

成功标志：`peer_memory` 相关符号 15 个全在。

## §5 `npu_peermem`

### 5.1 为什么需要

`host_rdma` 要把 NPU HBM 注册成 RDMA MR，靠 `npu_peermem.ko` 通过 `ib_register_peer_memory_client()`
挂到 `peer_memory_list`；`ibv_reg_mr()` 时 `mlx5_ib` 遍历链表找到 `npu_get_pages` 回调。
**没有 OFED 版 `ib_core`，这条链是断的**——即使 `npu_peermem` 加载成功也没用。

### 5.2 源码与编译

源码在 `/usr/src/davinci_ascend-1.0/ndr/`（`npu_peermem.c`、`peer_mem.h`、`Makefile`、
`module.mk`、`ndr_log.h`、`find_ofed_symvers.sh`）。该目录权限 `dr-x------`（只读），必须先 `cp` 到可写目录。

```bash
KVER=$(uname -r)
WORK=$HOME/npu_peermem_build
SRC=/usr/src/davinci_ascend-1.0/ndr

mkdir -p $WORK && cd $WORK
cp -f $SRC/*.c $SRC/*.h $SRC/*.mk $SRC/Makefile $SRC/find_ofed_symvers.sh $WORK/
chmod +w $WORK/*

SYMDIR=$WORK/ofa_symvers
mkdir -p $SYMDIR/include/rdma
cp -f /usr/src/kernels/$KVER/Module.symvers $SYMDIR/Module.symvers    # 取与运行时导出方同版本；CRC 闭环见 §5.3
grep "ib_register_peer_memory_client" $SYMDIR/Module.symvers
# 0x7dc59de6  ib_register_peer_memory_client  drivers/infiniband/core/ib_uverbs  EXPORT_SYMBOL

make -C /lib/modules/$KVER/build M=$WORK \
  HIAI_DKMS_DIR=/usr/src/davinci_ascend-1.0 \
  DRIVER_KERNEL_DIR=/usr/src/davinci_ascend-1.0 \
  OFA_SYMVERS_DIR=$SYMDIR \
  OFA_SYMVERS_FILE=$SYMDIR/Module.symvers \
  KBUILD_MODPOST_WARN=1 \
  modules
```

### 5.3 三个产物检查（缺一即废）

```bash
modinfo npu_peermem.ko | grep -E "vermagic|depends"
# vermagic: 6.6.0-132.0.0.111.oe2403sp3.aarch64 SMP mod_unload modversions aarch64
# depends:  ib_uverbs            ← 为空 = IB_PEER_MEM_SYMBOLS_PRESENT 未定义，走了 #else

modprobe --dump-modversions npu_peermem.ko | grep ib_register_peer_memory_client
# 0x7dc59de6                     ← 必须与运行时导出一致
```

真正的不变量是「CRC 与运行时导出方一致」，不是「symvers 取自哪个树」：

- 取哪个树：取与运行时同版本的 symvers。现场用当前内核 `/usr/src/kernels/$KVER/Module.symvers`，
  得到的 CRC `0x7dc59de6` 与运行时一致；5.9 的 symvers 是 `0x364bb41f`（对应 5.10），跨版本才会失败。
- `depends:` 记的模块名（内核版是 `ib_uverbs`、OFED 版是 `ib_core`）是编译期归属记录，不是加载判据。
- 实际加载成功的判据：`insmod` 后 `/proc/modules` 有 `npu_peermem`，且 `dmesg` 无
  `disagrees about version of symbol`；再看 `grep ib_register_peer_memory_client /proc/kallsyms` 的导出方是谁。

### 5.4 加载

```bash
modprobe ib_uverbs
insmod $WORK/npu_peermem.ko
sleep 2
grep peermem /proc/modules      # npu_peermem 20480 0 - Live 0x...
lsmod | grep ib_uverbs          # 引用计数含 npu_peermem
```

### 5.5 持久化（重启后不丢）

默认 `/lib/modules/$KVER/updates/npu_peermem.ko.xz` 只有 **5736 字节（空壳）**，重启被还原覆盖
（现场现象：`updates/` 5736 / 备份 5736 / 自编译产物 465920）。

```bash
KVER=$(uname -r)
cp -f $WORK/npu_peermem.ko /tmp/npu_peermem.ko
xz -f -k /tmp/npu_peermem.ko
cp -f /tmp/npu_peermem.ko.xz /lib/modules/$KVER/updates/npu_peermem.ko.xz
chmod 444 /lib/modules/$KVER/updates/npu_peermem.ko.xz     # + 无 rpm 归属，避免被包管理覆盖
depmod -a
ls -l /lib/modules/$KVER/updates/npu_peermem.ko.xz          # 应为 ~99 KB，不是 5736

printf 'ib_uverbs\nnpu_peermem\nib_umad\n' >> /etc/modules-load.d/rdma.conf
```

## §6 验证链

### 第 1 级 模块

```bash
grep peermem /proc/modules      # npu_peermem ... Live
lsmod | grep ib_uverbs          # 引用含 npu_peermem
ls /dev/infiniband/             # umad0 uverbs0
```

### 第 2 级 符号

```bash
grep -c "peer_memory" /proc/kallsyms    # ≈15
modinfo ib_core | grep filename         # 含 extra/mlnx-ofa_kernel
```

### 第 3 级 MR 注册（决定性）

```c
#include <infiniband/verbs.h>
#include <dlfcn.h>

// 1. aclInit / aclrtSetDevice(0)
// 2. aclrtMalloc(&hbm, 2*1024*1024, 0)      → HBM 地址
// 3. aclrtMallocHost(&host, 2*1024*1024)    → host 地址
// 4. ibv_get_device_list / ibv_open_device("mlx5_0") / ibv_alloc_pd
// 5. ibv_reg_mr(pd, hbm, len, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE)
```

期望：返回非 NULL。失败：`result=(nil) errno=14 (Bad address)`。

`errno=14 EFAULT` 的确切含义：**RDMA 核心遍历了 `peer_memory_list`，但没有 client 认领这段地址**。
即要么 `npu_peermem` 没加载，要么 `mlx5_ib` 是内核原生版没遍历链表。

### 第 4 级 kprobe（仍然 EFAULT 时用）

```bash
cd /sys/kernel/debug/tracing
echo 'p:kprobes/npu_gp npu_get_pages' >> kprobe_events
echo 'p:kprobes/npu_dm npu_dma_map'   >> kprobe_events
echo 'p:kprobes/npu_aq npu_acquire'   >> kprobe_events
for e in npu_gp npu_dm npu_aq; do echo 1 > events/kprobes/$e/enable; done

# 关键：必须有对照组
echo 'p:kprobes/ctl2 __kmalloc' >> kprobe_events
echo 1 > events/kprobes/ctl2/enable

echo > trace; echo 1 > tracing_on; ./ibvtest; echo 0 > tracing_on   # 必须显式开，否则复跑零记录
grep -c "^.*npu_gp" trace    # 目标
grep -c "^.*ctl2"  trace     # 对照，必须 > 0
```

现场对照结果：`npu_get_pages=0 / npu_dma_map=0 / npu_acquire=0 / __kmalloc=15377` ⇒ 0 次命中是真实的。

> 对照不能选 `ibv_get_device_list`：用户态库函数，kprobe 永远 0，会导致误判。

### 第 5 级 端到端

见 `mf-config.md` §3（`RESULT: PASS`）。

## §7 与旧文档 `installation_cx7_ndr.md` 的差异

| 项目 | 旧文档 | 现场实测 |
|---|---|---|
| OS | openEuler 22.04 SP3 | openEuler 22.03 LTS-SP4 |
| 内核 | 未明确 | 6.6.0-132.0.0.111.oe2403sp3 |
| OFED | 24.10 | DOCA-OFED 2610（26.10） |
| 下载 | 官网 `mlnxofedinstall` | `www.mellanox.com/downloads/DOCA/` |
| 格式 | `.tgz` | `.rpm` 离线仓库（63 子包） |
| 安装 | `--skip-distro-check --add-kernel-support` | DKMS 或 source 编译 |
| configure 耗时 | 未提 | 20~30 分钟，必须后台 |
| 模块位置 | 标准位置 | 必须 `extra/mlnx-ofa_kernel/` |
| 符号来源 | 未说明 | 必须 `[ib_core]`，不能 `[ib_uverbs]` |
