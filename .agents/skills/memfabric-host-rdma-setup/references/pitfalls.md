# 踩坑清单（按现场发生顺序）

| # | 现象 | 根因 | 解决 |
|---|---|---|---|
| 0 | OFED 装给了 5.10，运行内核是 6.6 | 按 `os-release` 显示的 22.03 选包，但内核串是 `oe2403sp3`；`ofa_kernel/default → 5.10...oe2203sp4` | 按 `uname -r` 的 `oeXXXX` 选包；重装后 `modinfo ib_core` 必须含 `extra/mlnx-ofa_kernel` |
| 1 | 容器内 `infiniband/verbs.h` 缺失 | 没装 `libibverbs-dev`，apt 走代理超时 | 从宿主/同系容器 `docker cp` 头文件与库 |
| 2 | `libibverbs.so.1` 版本不匹配 | 从 openEuler 容器复制的库依赖 `GLIBC_2.38`，Ubuntu 只有 2.35 | 用**同发行版**的库来源 |
| 3 | 库放了但找不到 | Ubuntu 不认 `/usr/lib64` | 放 `/usr/lib/aarch64-linux-gnu` + `ldconfig` |
| 4 | `Failed to get proper gid for ip 127.0.0.1` | `initialize()` 第 7 参 `nic` 没传，回落 `127.0.0.1` | 显式传 `tcp://<RoCE IP>:<port>` |
| 5 | `modprobe npu_peermem: Invalid argument` | 默认 `npu_peermem.ko.xz` 只有 5736 字节（空壳） | 自己编译并替换 `updates/` |
| 6 | `disagrees about version of symbol` | 用了 OFED 5.9 的 `Module.symvers`（CRC `0x364bb41f`，对应 5.10） | 换当前内核的（`0x7dc59de6`） |
| 7 | `ib_register_peer_memory_client is NULL` | `IB_PEER_MEM_SYMBOLS_PRESENT` 未定义，走了 `#else` | 正确传 `OFA_SYMVERS_DIR/OFA_SYMVERS_FILE`，使 `depends: ib_uverbs` 出现 |
| 8 | 模块 `Live` 但 `ibv_reg_mr` 仍 EFAULT | `ib_uverbs`/`ib_core`/`mlx5_ib` 是内核原生版，不遍历 peer_memory 链表 | 必须把 OFED 版装到 `extra/` |
| 9 | OFED 5.9 `make` 失败 | `uuid_le` 改名 `guid_t`；`blk_mq_map_queues` 返回类型变 `void` | 换 DOCA-OFED 2610 |
| 10 | 所有 OFED 下载链接 404 | MLNX_OFED 并入 DOCA-Host，改名 DOCA-OFED | 走 `www.mellanox.com/downloads/DOCA/` |
| 11 | 重启后 `npu_peermem` 变回 5736 字节 | `updates/` 下文件被系统还原 | 替换为编译产物 + `chmod 444` + `depends` 持久化 |
| 12 | 重启后 `npu_peermem` 未加载 | 不在自动加载列表 | 写 `/etc/modules-load.d/rdma.conf` |

## 三条最贵的坑，展开

### A. 按 `os-release` 选包（第 0 条）

现场两台机器 `os-release` 都显示 openEuler 22.03/24.03，但内核串分别是 `oe2403sp3` / `oe2403sp4`。
选包错误不会在安装期报错，只在 `ibv_reg_mr` 阶段以 `EFAULT=14` 暴露，容易被误判成「peermem 没配好」。
**判据顺序：`uname -r` → `oeXXXX` → 包后缀；`os-release` 只记录不用。**

另外 `readlink -f /usr/src/ofa_kernel/default` 只反映「编译 peermem 时 symvers 从哪来」，
现场 34 至今仍指向 5.10 但运行时用 2610 生效——**判断生效看 `modinfo` 的加载路径**，不看这个软链。

### B. `Module.symvers` 来源（第 6/7 条）

`ib_register_peer_memory_client` 的 CRC 必须与运行时导出方一致。5.9 的 symvers 给 `0x364bb41f`
（对应 5.10 的 `ib_uverbs`），6.6 上是 `0x7dc59de6`，混用表现是 `disagrees about version of symbol`。

`depends:` 为空是另一个独立问题：`IB_PEER_MEM_SYMBOLS_PRESENT` 宏没定义，模块走 `#else` 分支，
`ib_register_peer_memory_client` 是 NULL，`insmod` 失败或加载后回调永远不被调用。
两个都对了，`lsmod | grep ib_uverbs` 才能看到 `npu_peermem` 出现在引用列。

### C. kprobe 对照组选错（第 3 级验证）

对照组选 `ibv_get_device_list` 会永远 0（用户态库函数，kprobe 只挂内核符号），
于是「目标 0 次 + 对照 0 次」被误读成「probe 没生效」，白绕一圈。
必须用内核侧一定会被调用的符号（现场用 `__kmalloc`，命中 15377 次）。

## MF 侧的三个易误判点

1. **「能起来」不等于「走 RDMA」**：HBM MR 注册失败只打 WARN 返回成功
   （`host_hcom_transport_manager.cpp:323`），后续 Copy 悄悄走 swap 缓冲。必须看
   `Create hcom service successful, nic: tcp://<真实IP>:...`，且没有 `Failed to register hbm mem region`。
2. **`maybe hdk not support (ret: 212)` 不是 HDK 的问题**：常见根因是老 HDK / 缺 CX7(NDR) 卡 /
   `npu_peermem` 没加载。预检只能发现「`/sys/class/infiniband` 为空」，链路 down / ipMask 不匹配
   这类不会命中预检，此时 hcom 报的是 `No matched ip found with 'x.x.x.x/32'`。
3. **launcher 模式的自动端口偏移会掩盖冲突**：`offset_nic_port()` 让 P 用 `base+r`、D 用
   `base+dp_size+j`，所以「launcher 跑通」不证明 base 配置健康。要验冲突必须手动传
   `--p-rank/--dp-rank` 并让两侧用同一个 base 端口。

## 现场三步核对（怀疑网卡/驱动时）

```bash
ibv_devinfo
ofed_info -s
lsmod | grep peermem
```
