#!/usr/bin/env python3
"""Patch vLLM MooncakeConnector to support hybrid attention models.

Hybrid attention 模型（如 Qwen3.5，linear_attn + self_attn 混合 layers）有多个 attention backend:
- linear_attn layers → GDNAttentionBackend (SSM, 无 KV cache, 未实现 get_kv_cache_shape)
- self_attn layers   → AscendAttentionBackend (full attention, 有 KV cache)

MooncakeConnector 调用 get_current_attn_backend 获取 backend 后用它探测 KV cache 布局，
hybrid 模型取到第一个 layer 的 SSM backend 触发 NotImplementedError。

修复: 在 MooncakeConnector 调用点选择非 SSM 的 backend（SSM 没有 KV cache，不参与
KV transfer），而非修改通用的 get_current_attn_backend 函数契约。

Usage: python3 patch_vllm_hybrid_attn_backend.py
"""
import os
import sys


def main():
    # 直接定位 mooncake_connector.py，避免 import 触发副作用
    candidate_paths = [
        "/vllm-workspace/vllm/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py",
        os.path.expanduser("~/vllm-workspace/vllm/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py"),
    ]
    try:
        import vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector as mc
        candidate_paths.insert(0, mc.__file__)
    except Exception:
        pass

    target_file = None
    for p in candidate_paths:
        if os.path.isfile(p):
            target_file = p
            break
    if target_file is None:
        print("mooncake_connector.py not found", file=sys.stderr)
        return 1

    with open(target_file) as f:
        src = f.read()

    marker = "# [MF-PATCH] hybrid attn backend"
    if marker in src:
        print("already patched")
        return 0

    old = '''        # Get the attention backend from the first layer
        # NOTE (NickLucche) models with multiple backends are not supported yet
        backend = get_current_attn_backend(vllm_config)
        self.backend_name = backend.get_name()'''

    new = '''        # Get the attention backend from the first layer
        # NOTE (NickLucche) models with multiple backends are not supported yet
        # [MF-PATCH] hybrid attn backend: hybrid attention 模型（如 Qwen3.5，linear_attn
        # + self_attn 混合）有多个 backend，其中 SSM/linear attention backend
        # (GDNAttentionBackend) 未实现 get_kv_cache_shape。从所有 backend 中选非 SSM
        # 且实现了 get_kv_cache_shape 的，用于探测 KV cache 布局；找不到则回退第一个。
        backends = get_current_attn_backends(vllm_config)
        backend = backends[0]
        for candidate in backends:
            if not getattr(candidate, "is_ssm", lambda: False)() and hasattr(
                candidate, "get_kv_cache_shape"
            ):
                backend = candidate
                break
        self.backend_name = backend.get_name()'''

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
