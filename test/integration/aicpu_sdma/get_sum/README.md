# 310P GET SUM 验证

使用同板两个空闲 310P die，验证 GET 的 COPY、FP16 ADD 和 FP32 ADD，以及既有 PUT COPY/ADD。
覆盖同步、NBI、上下文和 GVA 接口，GET 的普通本地 GM 与共享池目标，零长度到 320KiB 的数据。
每个目标连续执行三轮，检查累加结果、源缓冲不变及两侧保护区。非法操作码、方向、地址和长度应被拒绝。

加载匹配的 CANN 环境，在仓库根目录构建后执行：

```bash
bash script/build_and_pack_run.sh --build_python OFF
bash test/integration/aicpu_sdma/get_sum/run.sh --build-only
# 确认所选同板设备空闲；为本次测试设置独立的 TCP store 端口。
DEVICE_BASE=6 STORE_URL=tcp://127.0.0.1:30383 \
  bash test/integration/aicpu_sdma/get_sum/run.sh --run-only
```

两个 rank 均输出最终 PASS 且进程退出码为 0，表示本组验证通过。
