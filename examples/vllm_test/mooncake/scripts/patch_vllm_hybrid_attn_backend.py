#!/usr/bin/env python3
"""Patch vLLM get_current_attn_backend to support hybrid attention models.

Hybrid attention 模型（如 Qwen3.5，linear_attn + self_attn 混合 layers）有多个 attention backend:
- linear_attn layers → GDNAttentionBackend (SSM, 无 KV cache, 未实现 get_kv_cache_shape)
- self_attn layers   → AscendAttentionBackend (full attention, 有 KV cache)

原 get_current_attn_backend 返回第一个 layer 的 backend (linear_attn 的 GDNAttentionBackend),
MooncakeConnector 用它探测 KV cache 布局时调用 get_kv_cache_shape 触发 NotImplementedError。

修复: get_current_attn_backend 优先返回实现了 get_kv_cache_shape 且非 SSM 的 backend,
确保 MooncakeConnector 用 full attention backend 探测 KV cache 布局。

Usage: python3 patch_vllm_hybrid_attn_backend.py
"""
import sys


def main():
    import vllm.distributed.kv_transfer.kv_connector.utils as u
    utils_file = u.__file__

    with open(utils_file) as f:
        src = f.read()

    marker = "# [MF-PATCH] hybrid attn backend"
    if marker in src:
        print("already patched")
        return 0

    old = '''def get_current_attn_backend(
    vllm_config: VllmConfig, layer_names: list[str] | None = None
) -> type[AttentionBackend]:
    """Get the first attention backend for the given layers."""
    return get_current_attn_backends(vllm_config, layer_names)[0]'''

    new = '''def get_current_attn_backend(
    vllm_config: VllmConfig, layer_names: list[str] | None = None
) -> type[AttentionBackend]:
    """Get the first attention backend for the given layers.

    [MF-PATCH] hybrid attn backend: hybrid attention 模型（如 Qwen3.5，linear_attn +
    self_attn 混合）有多个 backend，其中 SSM/linear attention backend（GDNAttentionBackend）
    未实现 get_kv_cache_shape。MooncakeConnector 用此函数的返回值探测 KV cache 布局，
    若取到 SSM backend 会触发 NotImplementedError。优先返回实现了 get_kv_cache_shape
    且非 SSM 的 backend，确保 MooncakeConnector 用 full attention backend 探测布局。
    """
    backends = get_current_attn_backends(vllm_config, layer_names)
    for backend in backends:
        if not getattr(backend, "is_ssm", lambda: False)() and hasattr(
            backend, "get_kv_cache_shape"
        ):
            return backend
    return backends[0]'''

    if old not in src:
        print("pattern not found, skipping", file=sys.stderr)
        return 1

    src = src.replace(old, new)
    with open(utils_file, "w") as f:
        f.write(src)
    print("patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
