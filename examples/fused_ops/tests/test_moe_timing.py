"""Verify device timing for multiple streams and marker boundaries."""

import pytest
from moe_device_times import measure, verify_tasks


def test_chunked_hccl_span_includes_gaps_and_counts_overlap_once():
    ops = [
        (14.0, 21.0, "MemfabricMoeCombine"),
        (37.0, 13.0, "hcom_allReduce_"),
        (38.0, 24.0, "MemfabricMoeCombine"),
        (66.0, 17.0, "hcom_allReduce_"),
    ]
    verify_tasks("C2", ops)
    stats = measure(ops)
    assert stats["span"] == 69 and stats["overlap"] == 12
    assert stats["compute"] == 45 and stats["ar"] == 30
    with pytest.raises(ValueError):
        verify_tasks("C2", ops[:-1])


@pytest.mark.parametrize("case", ["D80", "E80", "R80"])
def test_one_fused_kernel_has_no_hccl_task(case):
    ops = [(50.0, 7.0, "MemfabricMoeCombine")]
    verify_tasks(case, ops)
    assert measure(ops)["span"] == 7
    with pytest.raises(ValueError):
        verify_tasks(case, ops + [(80.0, 33.0, "hcom_allReduce_")])


def test_three_warmups_excluded_and_order_preserved(tmp_path, monkeypatch):
    import json

    import moe_device_times as timing

    block = [(0, 1, "TensorMove", 1, "50000")]
    block += [(i * 30, 10 + i, "MemfabricMoeCombine") for i in range(1, 9)]
    block += [(280, 2, "TensorMove", 1, "50008")]
    (tmp_path / "tasks0.json").write_text(json.dumps([[50000, "4096/E80", 3, 5]]))
    monkeypatch.setattr(timing, "read_tasks", lambda _: block)
    samples = timing.read_rank(tmp_path, 0)
    assert [sample["span"] for sample in samples.values()] == [14, 15, 16, 17, 18]
    block.pop(2)
    with pytest.raises(ValueError):
        timing.read_rank(tmp_path, 0)
