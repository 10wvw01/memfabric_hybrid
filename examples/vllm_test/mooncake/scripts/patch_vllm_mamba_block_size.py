#!/usr/bin/env python3
"""Patch vLLM mamba-block-size validation for external KV stores.

vLLM 配置校验（vllm/config/vllm.py 的 validate_mamba_block_size）拒绝在
未开启 --enable-prefix-caching 时设置 --mamba-block-size。该限制早于外部
KV store 场景：kv_connector 存在时 vLLM 仍会计算 block hash
（v1/engine/core.py：enable_prefix_caching 或 kv_connector 任一存在即创建
request block hasher），因此配置了外部 store 时用户指定的 mamba block size
依然有意义。

外部 store 测试（MooncakeStoreConnector）需要用 --no-enable-prefix-caching
参数禁用 vLLM 内部前缀缓存做隔离，同时保持 --mamba-block-size 等于 attention
block size，否则 hybrid 模型的 hash 粒度退化成两个 block size 的最小公倍数，
store 完全没有 I/O。

修复：仅在既未开启 prefix caching 又未配置 kv_connector 时才报错。

Usage: python3 patch_vllm_mamba_block_size.py
"""

import os
import sys


def main():
    # 直接定位 vllm/config/vllm.py，避免 import 触发副作用
    candidate_paths = [
        "/vllm-workspace/vllm/vllm/config/vllm.py",
        os.path.expanduser("~/vllm-workspace/vllm/vllm/config/vllm.py"),
    ]
    try:
        import vllm.config.vllm as vllm_cfg_mod

        candidate_paths.insert(0, vllm_cfg_mod.__file__)
    except Exception:
        pass

    target_file = None
    for p in candidate_paths:
        if os.path.isfile(p):
            target_file = p
            break
    if target_file is None:
        print("vllm/config/vllm.py not found", file=sys.stderr)
        return 1

    with open(target_file) as f:
        src = f.read()

    marker = "# [MF-PATCH] mamba block size with kv connector"
    if marker in src:
        print("already patched")
        return 0

    old = '''        if mamba_block_size_is_set and not self.cache_config.enable_prefix_caching:
            raise ValueError(
                "--mamba-block-size can only be set with --enable-prefix-caching"
            )'''

    new = '''        # [MF-PATCH] mamba block size with kv connector: kv_connector 存在时
        # vLLM 仍计算 block hash（v1/engine/core.py），外部 KV store 测试需要
        # 在关闭 prefix caching 的同时保持 mamba block size 与 attention block
        # size 一致，因此仅在没有配置 kv_connector 时维持原校验。
        if (
            mamba_block_size_is_set
            and not self.cache_config.enable_prefix_caching
            and self.kv_transfer_config is None
        ):
            raise ValueError(
                "--mamba-block-size can only be set with --enable-prefix-caching"
            )'''

    if old not in src:
        print("pattern not found, skipping", file=sys.stderr)
        return 1

    src = src.replace(old, new)
    with open(target_file, "w") as f:
        f.write(src)
    print(f"patched: {target_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
