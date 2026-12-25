"""Keep the comparison limited to the same 40 projections in both accelerated runs."""

import pytest
from offline import enable_fusion, verify_coverage, verify_tokens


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
