# 版本发布与安装

## 正式版

MemFabric 通常每 3 个月发布一个功能版本，按需发布补丁版本。推送版本 tag 后开始构建，
冒烟测试通过并完成发布后，可在 [GitCode Releases](https://gitcode.com/Ascend/memfabric_hybrid/releases) 查看版本号和变更说明。

正式版发布到 [PyPI 官方源](https://pypi.org/project/memfabric-hybrid/)，可直接下载 wheel 或用 pip 安装。

```bash
# 安装最新正式版
pip install -U memfabric-hybrid

# 安装指定版本，例如 tag v1.3.1
pip install memfabric-hybrid==1.3.1
```

## Nightly 版

MemFabric 每天北京时间 21:54 开始构建，镜像站同步完成后即可下载。
版本号中的 `devYYYYMMDD` 表示构建日期，例如 `1.5.0.dev20261208` 对应 2026 年 12 月 8 日。

可在镜像站查看可用版本并下载 wheel。下列命令按需执行。

- [MemFabric Nightly](https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/memfabric-hybrid/)
- [MemCache Nightly](https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/memcache-hybrid/)

```bash
pip install memfabric-hybrid==1.5.0.dev20261208 -i https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/
pip install memcache-hybrid==1.5.0.dev20261208 -i https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/
```
