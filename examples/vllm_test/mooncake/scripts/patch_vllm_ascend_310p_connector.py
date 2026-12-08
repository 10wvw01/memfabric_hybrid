#!/usr/bin/env python3
"""Patch vllm_ascend 310P model_runner to allow MooncakeConnector.

310P model_runner_310p.py 的 initialize_kv_cache_tensors 入口检查只允许
AscendStoreConnector + memcache backend，拒绝 MooncakeConnector / MooncakeStoreConnector。
但 _allocate_kv_cache_tensors 实际能处理 KV cache tensor 分配（linear_attn + 普通 attention），
入口检查过于严格，导致 mooncake vLLM 集成测试在 310P 上无法运行。

修复: 放宽检查，允许 MooncakeConnector 和 MooncakeStoreConnector。

Usage: python3 patch_vllm_ascend_310p_connector.py
"""
import sys


def main():
    # 直接定位 model_runner_310p.py，避免 import vllm_ascend 触发循环 import
    import os
    candidate_paths = [
        os.path.expanduser("~/vllm-ascend/vllm_ascend/_310p/model_runner_310p.py"),
        "/home/l30023043/vllm-ascend/vllm_ascend/_310p/model_runner_310p.py",
    ]
    # 也尝试通过 vllm_ascend 包路径定位
    try:
        import vllm_ascend
        pkg_dir = os.path.dirname(vllm_ascend.__file__)
        candidate_paths.insert(0, os.path.join(pkg_dir, "_310p", "model_runner_310p.py"))
    except Exception:
        pass

    target_file = None
    for p in candidate_paths:
        if os.path.isfile(p):
            target_file = p
            break
    if target_file is None:
        print("model_runner_310p.py not found", file=sys.stderr)
        return 1

    with open(target_file) as f:
        src = f.read()

    marker = "# [MF-PATCH] allow mooncake connector"
    if marker in src:
        print("already patched")
        return 0

    old = '''        transfer_config = self.vllm_config.kv_transfer_config
        if transfer_config is not None:
            backend = transfer_config.kv_connector_extra_config.get("backend", "mooncake").lower()
            if transfer_config.kv_connector != "AscendStoreConnector" or backend != "memcache":
                logger.error("310P KV cache transfer requires AscendStoreConnector with the memcache backend.")
                raise ValueError("Unsupported KV cache transfer connector or backend for 310P.")
            logger.info("KV cache transfer enabled for 310P via AscendStoreConnector and memcache.")'''

    new = '''        transfer_config = self.vllm_config.kv_transfer_config
        if transfer_config is not None:
            backend = transfer_config.kv_connector_extra_config.get("backend", "mooncake").lower()
            # [MF-PATCH] allow mooncake connector: 放宽检查，允许 MooncakeConnector
            # 和 MooncakeStoreConnector。_allocate_kv_cache_tensors 实际能处理这些
            # connector 的 KV cache tensor 分配（linear_attn + 普通 attention）。
            allowed_connectors = ("AscendStoreConnector", "MooncakeConnector", "MooncakeStoreConnector")
            if transfer_config.kv_connector not in allowed_connectors:
                logger.error("310P KV cache transfer requires one of %s.", allowed_connectors)
                raise ValueError("Unsupported KV cache transfer connector for 310P: "
                                 f"{transfer_config.kv_connector}")
            if transfer_config.kv_connector == "AscendStoreConnector" and backend != "memcache":
                logger.error("AscendStoreConnector on 310P requires the memcache backend.")
                raise ValueError("Unsupported KV cache transfer backend for 310P: "
                                 f"{backend}")
            logger.info("KV cache transfer enabled for 310P via %s (backend=%s).",
                        transfer_config.kv_connector, backend)'''

    if old not in src:
        print("pattern not found, skipping", file=sys.stderr)
        return 1

    src = src.replace(old, new)
    with open(target_file, "w") as f:
        f.write(src)
    print("patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
