import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from integration import prefix_cache_ratio_test as ratio
from integration.vllm_integration_test import VLLMBenchmark


def test_startup_failure_keeps_server_log_in_result_directory(monkeypatch, tmp_path):
    bench = VLLMBenchmark("model", "name", 4077, "6", 1, log_dir=str(tmp_path))
    monkeypatch.setattr(bench, "stop_vllm", lambda: None)
    monkeypatch.setattr(bench, "_wait_for_device_memory", lambda: None)
    monkeypatch.setattr(bench, "_wait_for_ready", Mock(side_effect=RuntimeError("startup failed")))
    monkeypatch.setattr("integration.vllm_integration_test.subprocess.Popen", Mock())
    with pytest.raises(RuntimeError, match="startup failed"):
        bench._start_vllm(["unused"])
    try:
        assert Path(bench._log_path).parent == tmp_path
        assert Path(bench._log_path).is_file()
    finally:
        bench._log_file.close()


def test_repeated_starts_keep_distinct_logs(monkeypatch, tmp_path):
    bench = VLLMBenchmark("model", "name", 4077, "6", 1, log_dir=str(tmp_path))
    monkeypatch.setattr(bench, "stop_vllm", lambda: None)
    monkeypatch.setattr(bench, "_wait_for_device_memory", lambda: None)
    monkeypatch.setattr(bench, "_wait_for_ready", lambda: None)
    monkeypatch.setattr("integration.vllm_integration_test.subprocess.Popen", Mock())
    paths = []
    for _ in range(2):
        bench._start_vllm(["unused"])
        paths.append(Path(bench._log_path))
        bench._log_file.close()
    assert paths[0] != paths[1]
    assert all(path.is_file() for path in paths)


def test_cli_records_log_path_when_service_start_fails(monkeypatch, tmp_path):
    log_path = tmp_path / "vllm.log"
    bench = SimpleNamespace(
        _build_serve_cmd=Mock(return_value=["unused"]),
        stop_vllm=Mock(),
    )

    def fail_start(_command):
        log_path.write_text("model initialization failed\n")
        bench._log_path = str(log_path)
        raise RuntimeError("startup failed")

    bench._start_vllm = fail_start
    create = Mock(return_value=bench)
    monkeypatch.setattr(ratio, "RatioBenchmark", create)
    monkeypatch.setattr(ratio, "build_dataset", lambda *_: [])
    monkeypatch.setattr(
        "sys.argv",
        [
            "prefix_cache_ratio_test.py",
            "--model",
            "model",
            "--corpus",
            "corpus",
            "--result-dir",
            str(tmp_path),
            "--mode",
            "native",
            "--tp",
            "1",
            "--devices",
            "6",
        ],
    )
    with pytest.raises(RuntimeError, match="startup failed"):
        ratio.main()
    result = json.loads((tmp_path / "results.json").read_text())
    assert result["server_log"] == str(log_path)
    assert result["errors"] == ["RuntimeError('startup failed')"]
    assert create.call_args.kwargs["log_dir"] == str(tmp_path)
    bench.stop_vllm.assert_called_once()


@pytest.mark.parametrize("mode", ["disabled", "native", "memcache_dram"])
def test_ratio_modes_use_serial_scheduling(mode):
    bench = ratio.RatioBenchmark(
        mode, model_path="model", served_model_name="name", port=4077, device_ids="6", tensor_parallel_size=1
    )
    command = bench._build_serve_cmd(mode == "memcache_dram")

    assert "--no-async-scheduling" in command
    assert "--async-scheduling" not in command
    assert command[command.index("--max-num-seqs") + 1] == "1"
