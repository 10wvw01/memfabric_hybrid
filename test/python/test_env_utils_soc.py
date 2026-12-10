"""Exercise mfcli's npu-smi fallback without importing NPU runtime libraries."""

import importlib.util
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[2] / "src/smem/python/memfabric_hybrid/memfabric_hybrid/env_utils.py"
spec = importlib.util.spec_from_file_location("env_utils", MODULE)
env_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(env_utils)


class TestSocFallback(unittest.TestCase):
    def test_model_and_generation(self):
        for model, generation in (
            ("Ascend910B3", "A2"),
            ("Ascend910_9382", "A3"),
            ("Ascend910_9500", "A5"),
            ("910_9500", "A5"),
            ("Unknown", None),
        ):
            with (
                self.subTest(model=model),
                patch.object(env_utils, "_detect_soc_from_acl", return_value=None),
                patch("shutil.which", return_value="npu-smi"),
                patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout=f"| 0 {model} |")),
            ):
                self.assertEqual(env_utils.get_soc_name(), model if generation else None)
                self.assertEqual(env_utils.get_soc_key(), generation)


if __name__ == "__main__":
    unittest.main()
