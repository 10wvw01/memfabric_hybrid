#!/usr/bin/env python3
"""Patch vllm_ascend 的 _configure_memcache_prefix_matching 守卫，
让 MooncakeStoreConnector 也绑定正确的 _find_memcache_prefix_hit_per_group。

背景：
  AscendHybridKVCacheCoordinator.find_longest_cache_hit_per_group 返回
  (blocks_tuple, hit_length_int) —— 裸 int，违反上游契约
  (blocks_tuple, hits_tuple)。
  scheduler.py:701 的 max(per_group_hits) 收到裸 int 会抛 TypeError。

  _configure_memcache_prefix_matching 会绑定正确的
  _find_memcache_prefix_hit_per_group（返回 int 元组），但守卫
  `kv_connector != "AscendStoreConnector"` 排除了 MooncakeStoreConnector，
  导致 mooncake 测试用有 bug 的默认实现。

修复：扩展守卫到 MooncakeStoreConnector。

幂等：检查 marker 字符串。
"""

import sys
import os


def find_patch_file() -> str | None:
    """定位 vllm_ascend 的 patch_mamba_scheduler_310.py。"""
    candidates = [
        os.path.expanduser("~/vllm-ascend/vllm_ascend/patch/platform/patch_mamba_scheduler_310.py"),
        "/home/l30023043/vllm-ascend/vllm_ascend/patch/platform/patch_mamba_scheduler_310.py",
        "/tmp/opencode/vllm_1_5_7_rebuild/vllm-ascend/vllm_ascend/patch/platform/patch_mamba_scheduler_310.py",
    ]
    try:
        import vllm_ascend

        pkg_dir = os.path.dirname(vllm_ascend.__file__)
        candidates.insert(0, os.path.join(pkg_dir, "patch", "platform", "patch_mamba_scheduler_310.py"))
    except ImportError:
        pass
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def patch_file(path: str) -> None:
    with open(path) as f:
        src = f.read()

    marker = "MooncakeStoreConnector"
    if marker in src and src.count('in ("AscendStoreConnector", "MooncakeStoreConnector")') > 0:
        print(f"patch_mamba_scheduler_310.py 守卫已包含 MooncakeStoreConnector，跳过")
        return

    # 原始守卫（385a81272）有两层：
    #   1. if transfer is None or transfer.kv_connector != "AscendStoreConnector":
    #          return
    #   2. if transfer.kv_connector_extra_config.get("backend", "mooncake").lower() != "memcache":
    #          return
    # 第一层排除 MooncakeStoreConnector；第二层要求 backend=memcache。
    # MooncakeStoreConnector 用 protocol=mf（不是 memcache backend），不需要
    # backend 检查。修改为：对 MooncakeStoreConnector 跳过 backend 检查。
    old_guard = 'if transfer is None or transfer.kv_connector != "AscendStoreConnector":\n        return\n    if transfer.kv_connector_extra_config.get("backend", "mooncake").lower() != "memcache":\n        return'
    new_guard = 'if transfer is None or transfer.kv_connector not in ("AscendStoreConnector", "MooncakeStoreConnector"):\n        return\n    # AscendStoreConnector 需要 backend=memcache；MooncakeStoreConnector 用 protocol=mf，不需要 backend 检查\n    if transfer.kv_connector == "AscendStoreConnector" and transfer.kv_connector_extra_config.get("backend", "mooncake").lower() != "memcache":\n        return'
    if old_guard not in src:
        # 可能已经被其他形式修改过，检查变体
        if 'in ("AscendStoreConnector"' in src:
            print(f"守卫已被修改为元组形式，检查是否包含 MooncakeStoreConnector")
            if "MooncakeStoreConnector" in src:
                print("已包含 MooncakeStoreConnector，跳过")
                return
        print(f"ERROR: 找不到守卫模式 `{old_guard}`，vllm-ascend 版本可能不匹配", file=sys.stderr)
        sys.exit(2)

    src = src.replace(old_guard, new_guard)
    with open(path, "w") as f:
        f.write(src)
    print(f"patch_mamba_scheduler_310.py 守卫已扩展到 MooncakeStoreConnector: {path}")


if __name__ == "__main__":
    path = find_patch_file()
    if path is None:
        print("ERROR: 找不到 patch_mamba_scheduler_310.py", file=sys.stderr)
        sys.exit(2)
    patch_file(path)
