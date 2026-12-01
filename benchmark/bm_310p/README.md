# 310P 2-rank BM 带宽测试

使用两个独立实体创建 SDMA 设备池和 HOST_SHM 共享 DRAM 池，覆盖十个拷贝方向。
同卡测试使用 Duo 卡的两个 die，跨卡测试使用两张卡上的设备。
跨卡设备池要求各 rank 使用 P2P_DDR；普通设备 DDR 回退和旧共享描述符限于同卡共享。

## 构建

在仓库根目录加载 CANN 环境后执行：

```bash
bash script/build_and_pack_run.sh --build_python OFF --build_test ON
export LD_LIBRARY_PATH="$PWD/output/smem/lib64:$PWD/output/hybm/lib64:$PWD/output/acc_links/lib64:$LD_LIBRARY_PATH"
```

## 运行

确认两个设备空闲，且 `/dev/shm` 至少有 32MiB 可用空间。
rank i 使用 `-d+i` 对应的设备；以下命令使用同卡 dev4/dev5，跨卡可选择 dev3/dev4。

```bash
output/smem/bin/bm_perf_benchmark_310p -bw -t all -s 16777216 -cc 100 -bs 1 \
  -d 4 -ws 2 -lrs 2 -hbm-size 268435456 -dram-size 16777216 \
  -hm pinned -ip tcp://127.0.0.1:28620
```

`-t` 支持 `h2d/d2h/h2rd/h2rh/d2rd/d2rh/rh2d/rh2h/rd2d/rd2h/all`。
`-hm` 选择本地 Host 缓冲区：pinned 使用 `aclrtMallocHost`，pageable 使用 `posix_memalign`。
H2D 从该 Host 缓冲区写本 rank 设备池；D2H 从本地设备缓冲区写 HOST_SHM 共享 DRAM 池。
D2RD 从本地设备缓冲区写对端设备池；RD2D 从对端设备池读入本地设备缓冲区。
D2H 与 D2D 的两端分配均不随 `-hm` 改变，输出的 `host_mem` 表示整轮运行配置。

## 计时与重复采集

每个方向固定预热 5 次，随后用 CPU 单调时钟计量 `-cc` 次拷贝，各 rank 独立计时。
每批拷贝等待完成，初始化、预热、校验和 rank 屏障在计时范围外；带宽按有效载荷计算，单位 GB/s。
pinned Host 访问对端设备映射时使用普通 Host 缓冲区中转，中转耗时计入测量。
拷贝失败、结果缺失或数据校验失败时程序返回非零；子进程失败后会终止本次测试的其余子进程。

固定采集脚本每次覆盖 2MiB、16MiB 和 pinned、pageable，每项运行三轮。
设备池固定为 256MiB/rank，共享 DRAM 池固定为 16MiB/rank，每轮测量 100 次。
脚本使用 coreutils 的 `timeout` 限制单轮运行时间，保存实际命令、原始日志和退出码。
同卡和跨卡测试应依次运行：

```bash
python3 benchmark/bm_310p/run_perf.py --binary output/smem/bin/bm_perf_benchmark_310p \
  --device-start 4 --log-dir /workspace/my-logs-dir/memfabric_hybrid/bm-same-card
python3 benchmark/bm_310p/run_perf.py --binary output/smem/bin/bm_perf_benchmark_310p \
  --device-start 3 --log-dir /workspace/my-logs-dir/memfabric_hybrid/bm-cross-card
```
