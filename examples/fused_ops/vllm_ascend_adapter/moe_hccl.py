"""Use the same local expert combine kernel with a separate HCCL stream."""

import torch
import torch.distributed as dist


def chunked_hccl(down, shared, gate, inverse, probs, out, count, group=None):
    """Queue the reductions on the HCCL stream as each chunk becomes available."""
    work = []
    rows = len(shared)
    offsets = inverse.view(-1)
    for i in range(count):
        start = i * (rows // 16) // count * 16
        end = (i + 1) * (rows // 16) // count * 16 if i + 1 < count else rows
        torch.ops.custom.memfabric_moe_combine(
            down,
            shared[start:end],
            gate[start:end],
            offsets[8 * start : 8 * end],
            probs[start:end],
            out[start:end],
            0,
            0,
            0,
            0,
            1,
            0,
            0,
        )
        work.append(dist.all_reduce(out[start:end], group=group, async_op=True))
    for item in work:
        item.wait()
    return out
