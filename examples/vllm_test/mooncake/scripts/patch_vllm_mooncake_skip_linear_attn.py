#!/usr/bin/env python3
"""Patch vLLM MooncakeConnector register_kv_caches to skip linear_attn layers.

Hybrid attention 模型（如 Qwen3.5）有 linear_attn（SSM state）和 self_attn（KV cache）混合 layers。
linear_attn 的 SSM state tensor 与 self_attn 的 KV cache 有不同的 shape[0]（block 数量），
MooncakeConnector.register_kv_caches 要求所有 cache tensor 有相同 num_blocks，
对 linear_attn 的 SSM state 检查时触发 AssertionError。

修复: 在 register_kv_caches 中跳过 linear_attn layers（SSM state 不需要 KV transfer，
只有 full attention 的 KV cache 需要 transfer）。

Usage: python3 patch_vllm_mooncake_skip_linear_attn.py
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

    marker = "# [MF-PATCH] skip linear attn"
    if marker in src:
        print("already patched")
        return 0

    old = '''        split_k_and_v = self.transfer_topo.split_k_and_v
        tensor_size_bytes = None
        for layer_name, cache_or_caches in kv_caches.items():
            layer_index = extract_layer_index(layer_name)'''

    new = '''        split_k_and_v = self.transfer_topo.split_k_and_v
        tensor_size_bytes = None
        for layer_name, cache_or_caches in kv_caches.items():
            # [MF-PATCH] skip linear attn: hybrid attention 模型的 linear_attn (SSM state)
            # 与 self_attn (KV cache) 有不同 block 数量，跳过 linear_attn layers
            # (SSM state 不需要 KV transfer，只有 full attention 的 KV cache 需要)
            if "linear_attn" in layer_name:
                logger.debug("skip linear_attn layer %s (SSM state, no KV transfer)", layer_name)
                continue
            layer_index = extract_layer_index(layer_name)'''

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
