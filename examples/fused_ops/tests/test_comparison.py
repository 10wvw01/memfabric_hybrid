"""Keep the comparison limited to the same 40 projections in both accelerated runs."""

import sys

import pytest
from offline import arguments, enable_fusion, verify_coverage, verify_tokens


def test_three_backends_and_optional_moe():
    for case in ("hccl", "mc2", "fused", "fused-moe"):
        config = {"additional_config": {}}
        enable_fusion(config, case)
        options = config["additional_config"].get("memfabric_tp2")
        if case == "hccl":
            assert options is None
            continue
        assert options["backend"] == ("mc2" if case == "mc2" else "fused")
        assert ("store_url" in options) == (case != "mc2")
        assert options["sites"] == (["full", "gdn", "moe"] if case == "fused-moe" else ["full", "gdn"])


def workers():
    calls = {f"full.{i}" if i % 4 == 3 else f"gdn.{i}": 2 for i in range(40)}
    return [{"rank": i, "backend": "mc2", "calls": calls.copy(), "status": []} for i in range(2)]


def test_each_new_length_must_hit_both_ranks():
    state = workers()
    verify_coverage(state, {}, "mc2")
    with pytest.raises(RuntimeError, match="active layers"):
        verify_coverage(state, {1: {"full.3": 2}}, "mc2")
    state[0]["calls"]["moe.0"] = 1
    with pytest.raises(RuntimeError, match="moe"):
        verify_coverage(state, {}, "mc2")


def test_wrong_backend_and_device_error_fail():
    state = workers()
    with pytest.raises(RuntimeError, match="backend"):
        verify_coverage(state, {}, "fused")
    for worker in state:
        worker.update(backend="fused", status=[0])
    state[1]["status"] = [105]
    with pytest.raises(RuntimeError, match="105"):
        verify_coverage(state, {}, "fused")


def test_first_different_token_reports_one_based_request_and_position():
    ref = [[7, 8], [9, 10]]
    verify_tokens(ref, ref, "check")
    with pytest.raises(ValueError, match="sample=2 request=2 token=1 expected_id=9 actual_id=11"):
        verify_tokens(ref, [[7, 8], [11, 12]], "sample=2")


@pytest.mark.parametrize("case", ["hccl", "mc2", "fused", "fused-moe"])
def test_mixed_switch_is_explicit_and_limited_to_memfabric(case, tmp_path, monkeypatch):
    argv = ["offline.py", case, "--output", str(tmp_path / "out.json")]
    if case != "hccl":
        argv.extend(["--reference", str(tmp_path / "hccl.json")])
    monkeypatch.setattr(sys, "argv", argv)
    assert arguments().fuse_mixed is False
    argv.append("--fuse-mixed")
    if case in ("fused", "fused-moe"):
        assert arguments().fuse_mixed is True
    else:
        with pytest.raises(SystemExit) as exc:
            arguments()
        assert exc.value.code == 2


def test_cli_replay_requires_separate_mixed_batch_capture(tmp_path, monkeypatch):
    reference = tmp_path / "base.json"
    capture = tmp_path / "capture"
    argv = [
        "offline.py",
        "fused-moe",
        "--output",
        str(tmp_path / "new.json"),
        "--reference",
        str(reference),
        "--capture-moe",
        str(capture),
        "--moe-combine",
        "ordered",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        arguments()
    argv.extend(["--fuse-mixed", "--check-only"])
    args = arguments()
    assert args.capture_moe == capture and args.moe_combine == "ordered"
    capture.mkdir()
    with pytest.raises(SystemExit):
        arguments()


@pytest.mark.parametrize("mode", ["ordered", "ready", "hccl4"])
def test_cli_requires_fused_moe_for_expert_combine(tmp_path, monkeypatch, mode):
    argv = ["offline.py", "fused", "--moe-combine", mode, "--reference", "base", "--output", str(tmp_path / "result")]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        arguments()


@pytest.mark.parametrize("mode", ["off", "ordered", "ready", "hccl4"])
def test_isolated_moe_never_installs_projection_hooks(mode):
    cfg = {"additional_config": {}}
    enable_fusion(cfg, "fused-moe", moe_only=True, moe_combine=mode)
    options = cfg["additional_config"]["memfabric_tp2"]
    assert options["sites"] == ["moe"] and options["moe_combine"] == mode
    proxy = mode != "hccl4"
    assert options["backend"] == ("fused" if proxy else "hccl")
    assert ("store_url" in options) == proxy
    state = workers()
    for rank in state:
        rank.update(
            backend=options["backend"],
            status=[0] if proxy else [],
            bound={"moe": 40},
            calls={f"moe.{i}": 1 for i in range(40)},
        )
    verify_coverage(state, {}, "fused-moe", moe_only=True, moe_combine=mode)
    state[0]["bound"]["gdn"] = 30
    with pytest.raises(RuntimeError, match="projection"):
        verify_coverage(state, {}, "fused-moe", moe_only=True, moe_combine=mode)
    del state[0]["bound"]["gdn"]
    state[1]["status"] = [] if proxy else [0]
    with pytest.raises(RuntimeError, match="session"):
        verify_coverage(state, {}, "fused-moe", moe_only=True, moe_combine=mode)


@pytest.mark.parametrize("case", ["hccl", "mc2", "fused"])
def test_moe_only_requires_moe_case(case, tmp_path, monkeypatch):
    args = ["offline.py", case, "--output", str(tmp_path / "out.json"), "--moe-only"]
    if case != "hccl":
        args.extend(["--reference", "hccl.json"])
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        arguments()
