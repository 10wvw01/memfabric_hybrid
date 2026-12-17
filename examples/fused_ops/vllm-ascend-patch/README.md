# vLLM Ascend 适配部署

本目录只包含 Ascend 310P3 融合算子的框架适配。第三方源码部署时单独获取；三个算子工程分别维护，不包含在补丁内。

在交付仓库根目录运行：

```bash
bash vllm-ascend-patch/deploy.sh "$HOME/work/vllm-ascend-smem"
```

目标目录应不存在或为空。脚本从 `upstream.env` 指定的分支获取源码，检出固定提交，检查补丁后应用并暂存。可以在同一目录重复运行；脚本只接受未修改的基线或已完整应用该补丁的工作树，不会覆盖其他改动。不要把部署目标放进交付仓库。若通过镜像或离线 Git bundle 获取源码，可设置 `VLLM_ASCEND_UPSTREAM_URL`，但仍须提供相同分支和基线提交。

仅部署源码不需要 NPU、模型或 CANN。需要在目标 Python 环境编译并安装时，先按算子及 benchmark 文档准备依赖，再运行：

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
bash vllm-ascend-patch/deploy.sh --build "$HOME/work/vllm-ascend-smem"
```

`--build` 初始化上游子模块并执行 editable 安装；不安装融合算子、xops、MemFabric 或模型。确认 `python -c 'import vllm_ascend; print(vllm_ascend.__file__)'` 指向新部署目录，再按 [`benchmark/README.md`](../benchmark/README.md) 准备服务配置。

`smem_mm_ar_310p3` 使用 `SMEM_OP=ar`；两个 `iar` 实现使用同一框架接口和 `SMEM_OP=iar`，用 `SMEM_OPP_OVERRIDE` 指向相应实现构建出来的 vendor 目录，分别启动服务。验证时检查融合路径实际执行及与基线的正确性比对，不以服务健康检查替代。
