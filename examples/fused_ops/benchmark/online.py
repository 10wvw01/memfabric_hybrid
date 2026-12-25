"""Start a single-host vLLM server with the same settings as offline.py."""

import argparse
import json
import os
import shlex

from offline import config, enable_fusion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["hccl", "fused"])
    parser.add_argument("--mode", choices=["eager", "graph"], default="eager")
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = config(args)
    if args.case == "fused":
        enable_fusion(cfg)
    cmd = [
        "vllm",
        "serve",
        cfg.pop("model"),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--served-model-name",
        "qwen36",
    ]
    for key, value in cfg.items():
        flag = key.replace("_", "-")
        if key == "disable_log_stats" or (key == "enforce_eager" and not value):
            continue
        if isinstance(value, bool):
            cmd.append(("--" if value else "--no-") + flag)
        else:
            cmd.extend(["--" + flag, json.dumps(value) if isinstance(value, dict) else str(value)])
    if args.dry_run:
        print(shlex.join(cmd))
        return
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
