# vllm-ascend 镜像中 MemFabric 版本升级指导

本文介绍在**已持有本地 vllm-ascend 镜像**的前提下，将镜像内的 MemFabric 升级到目标版本的方法。升级过程直接在已有镜像的容器内完成，再通过 `docker commit` 保存为新镜像，**无需重新拉取基础镜像**。

升级对象为以下两个 Python 包，二者的**MAJOR**和**MINOR**版本号必须保持一致：

- `memfabric-hybrid`：MemFabric Hybrid，提供内存池与传输能力。
- `memcache-hybrid`：MemCache，提供 KV/ObjectStore 接口。

整体流程：

1. [确认已有镜像](#步骤一确认已有镜像)
2. [创建并进入容器](#步骤二创建并进入容器)
3. [确认当前版本](#步骤三确认当前版本)
4. [升级 MemFabric](#步骤四升级-memfabric及-memcache)：按制作镜像的机器能否联网，选择[有网环境](#有网环境在线安装)或[无网环境](#无网环境离线安装)
5. [验证升级结果](#步骤五验证升级结果)
6. [保存并分发新镜像](#步骤六保存并分发新镜像)

## 约束与注意事项

- 仅升级 Python 包，不涉及镜像内 CANN、vllm-ascend、Mooncake 及已编译的动态库。
- `memfabric-hybrid` 与 `memcache-hybrid` 必须升级到**同一目标版本**，避免运行时接口不匹配。
- wheel 包的 Python 版本（如 `cp311`）和 CPU 架构（`aarch64` / `x86_64`）必须与容器内环境一致。
- 升级只影响新建的容器，原镜像保持不变，可随时回退。

## 步骤一：确认已有镜像

查看本地已有的 vllm-ascend 镜像，无需执行 `docker pull`：

```bash
docker images | grep vllm-ascend
```

记录待升级镜像的名称和 TAG，下文以 `<BASE_IMAGE>` 表示。

## 步骤二：创建并进入容器

```bash
docker run -d --name mem-upgrade -v /mnt/:/mnt/ <BASE_IMAGE>
docker exec -it mem-upgrade bash
```

挂载 `/mnt/` 用于传递离线安装包；有网环境也建议保留该挂载，便于存放临时文件。

## 步骤三：确认当前版本

```bash
pip list | grep -E "memcache-hybrid|memfabric-hybrid"
```

记录当前版本，便于升级失败时回退对比。

## 步骤四：升级 MemFabric及 MemCache

### 有网环境（在线安装）

在容器内直接升级两个包到同一目标版本：

```bash
pip install -U \
    "memfabric-hybrid==<TARGET_VERSION>" \
    "memcache-hybrid==<TARGET_VERSION>"
```

`<TARGET_VERSION>`可通过如下命令查询可用版本。

```bash
pip index versions memfabric-hybrid
pip index versions memcache-hybrid
```

默认源下载较慢时，可追加 `-i https://pypi.tuna.tsinghua.edu.cn/simple` 指定镜像源。

### 无网环境（离线安装）

制作镜像的机器不能联网时，先在一台有网机器上准备离线包，再拷贝到目标机器。

1. 在有网机器上下载对应目标版本的[memfabric-hybrid](https://pypi.org/simple/memfabric-hybrid/)与[memcache-hybrid](https://pypi.org/simple/memcache-hybrid/)包。

2. 打包并拷贝到制作镜像的机器，将获取对应的 `.whl` 文件拷贝到制作镜像机器的 `/mnt/` 目录下。

3. 在容器内离线安装wheel包，离线环境下不建议省略 `--no-index`。

```bash
cd /mnt

pip install --no-index memfabric_hybrid-*.whl --force-reinstall
pip install --no-index memcache_hybrid-*.whl --force-reinstall
```

## 步骤五：验证升级结果

```bash
pip list | grep -E "memcache-hybrid|memfabric-hybrid"
```

确认两个包版本均为目标版本且导入正常。

升级 wheel 包后需重新执行算子安装，使算子包与当前版本匹配，详细使用方式请参考[mfcli 使用指南](../basic_configuration/mfcli.md)：

```bash
mfcli kernel install
```

## 步骤六：保存并分发新镜像

退出容器后，将升级完成的容器提交为新镜像并导出：

```bash

docker commit \
    -m "upgrade memfabric to <TARGET_VERSION>" mem-upgrade vllm-ascend-mem:<TARGET_VERSION>
docker save -o /mnt/vllm-ascend-mem-<TARGET_VERSION>.tar vllm-ascend-mem:<TARGET_VERSION>
```

将 tar 包拷贝到集群中所有需要该镜像的服务器并导入：

```bash
docker load -i /mnt/vllm-ascend-mem-<TARGET_VERSION>.tar
docker images | grep vllm-ascend
```

## 常见问题

- **两个包版本不一致**：运行时可能出现接口或 ABI 不匹配，必须使用同一目标版本。

- **提示 wheel 不受支持**（`is not a supported wheel on this platform`）：检查容器内 Python 版本与 CPU 架构，重新准备对应 wheel：

  ```bash
  python3 -V
  uname -m
  ```

- **升级后仍显示旧版本**：确认安装到了当前使用的 Python 环境，可使用 `python3 -m pip show memfabric-hybrid memcache-hybrid` 核对。
