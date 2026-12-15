# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Trans one-to-one batch reads/writes using application-owned buffers."""

import logging
import time

import torch

from ..common.data import generate_data, wrong_bytes
from ..common.native import configure_worker_logging
from ..common.pairwise import PairwiseBenchmark, rows_to_report
from ..common.progress import progress_reporter
from ..common.sync import BenchmarkSync, PeerFailedError
from .params import peer_buffer
from .rank import TransRank

LOGGER = logging.getLogger(__name__)
_TIMEOUT_FLOOR_SECONDS = 10
_MIN_BYTES_PER_SECOND = 64 * 1024**2
_BUSY_POLL_SECONDS = 0.010
_POISON = 0xA5
_VERIFY_CHUNK_BYTES = 16 * 1024**2


class TransCase:
    def __init__(self, phase, size, batch, rank, peer):
        self.phase, self.size, self.batch, self.rank, self.peer = phase, size, batch, rank, peer
        self.length = size * batch
        source_rank = rank.rank_id if rank.params.group_of(rank.rank_id) == 0 else peer
        # Bound host scratch space even when a registered buffer is tens of GiB.
        self.expected = torch.zeros(min(self.length, _VERIFY_CHUNK_BYTES), dtype=torch.uint8)
        generate_data(self.expected, source_rank)

    @property
    def local(self):
        return self.rank.buffer(self.phase.local_mem)[: self.length * self.rank.params.copy_count]

    def _copy_batches(self, batches, opcode):
        engine = self.rank.engine
        pending = set()
        for args in batches:
            batch_id = engine.batch_transfer_copy(**args, opcode=opcode)
            if batch_id <= 0:
                raise RuntimeError(f"batch_transfer_copy failed, batch_id={batch_id}")
            pending.add(batch_id)

        start = time.monotonic()
        timeout = max(_TIMEOUT_FLOOR_SECONDS, self.length * len(batches) / _MIN_BYTES_PER_SECOND)
        while pending:
            previous_count = len(pending)
            for batch_id in pending.copy():
                status, result = engine.batch_transfer_status_query(batch_id)
                if status:
                    raise RuntimeError(f"query batch_id={batch_id} failed, ret={status}")
                if result:
                    raise RuntimeError(f"copy batch_id={batch_id} failed, ret={result}")
                if result == 0:
                    pending.remove(batch_id)
            if pending:
                elapsed = time.monotonic() - start
                if elapsed >= timeout:
                    raise TimeoutError(f"Trans copy timed out: block_size={self.size} pending={len(pending)}")
                if len(pending) == previous_count and elapsed >= _BUSY_POLL_SECONDS:
                    time.sleep(0)

    def copy_batches(self, count):
        if len(self.batches) != count:
            raise ValueError(f"Trans batches prepared={len(self.batches)} but count={count}")
        self._copy_batches(self.batches, self.opcode)

    def prepare_initiator(self):
        from memfabric_hybrid import TransferOpcode

        self.opcode = TransferOpcode.Read if self.phase.op == "read" else TransferOpcode.Write
        required = self.length * self.rank.params.copy_count
        capacity = len(self.rank.buffer(self.phase.local_mem))
        if required > capacity:
            raise ValueError(
                f"Trans buffer too small: need={required} capacity={capacity} block_size={self.size} batch={self.batch}"
            )
        endpoint, address = peer_buffer(self.rank.peer, self.phase.peer_mem, required)
        local_address = self.local.data_ptr()
        lengths = [self.size] * self.batch
        self.batches = []
        for start in range(0, len(self.local), self.length):
            offsets = range(start, start + self.length, self.size)
            self.batches.append(
                {
                    "dest_session": endpoint,
                    "buffers": [local_address + offset for offset in offsets],
                    "peer_buffers": [address + offset for offset in offsets],
                    "lengths": lengths,
                }
            )
        self._prepare_buffer(self.local, self.phase.op == "write")

    def _prepare_buffer(self, target, source):
        if source:
            for offset in range(0, len(target), self.length):
                self._fill_expected(target[offset : offset + self.length])
        else:
            target.fill_(_POISON)
        torch.npu.synchronize()

    def seed_own_slot(self):
        length = self.length * self.rank.params.copy_count
        self._prepare_buffer(self.rank.buffer(self.phase.peer_mem)[:length], self.phase.op == "read")

    def connect(self):
        self._copy_batches(self.batches[:1], self.opcode)

    def warmup(self, count):
        first = self.batches[:1]
        for _ in range(count):
            self._copy_batches(first, self.opcode)
        slot = self.local[: self.length]
        self._prepare_buffer(slot, False)
        if self.phase.op == "write":
            self._copy_batches(first, self.opcode)
            self._prepare_buffer(slot, True)

    def verify(self):
        if self.phase.op == "write":
            from memfabric_hybrid import TransferOpcode

            self._prepare_buffer(self.local, False)
            self._copy_batches(self.batches, TransferOpcode.Read)
        wrong = 0
        for start in range(0, len(self.local), self.length):
            slot = self.local[start : start + self.length]
            for offset in range(0, len(slot), len(self.expected)):
                chunk = slot[offset : offset + len(self.expected)].cpu()
                wrong += wrong_bytes(self.expected[: len(chunk)], chunk)
        if wrong:
            raise RuntimeError(f"Trans verification failed: rank={self.rank.rank_id} wrong_bytes={wrong}")

    def _fill_expected(self, target):
        for offset in range(0, len(target), len(self.expected)):
            chunk = target[offset : offset + len(self.expected)]
            chunk.copy_(self.expected[: len(chunk)])


def run_rank(params, rank_id, local_index, queue):
    configure_worker_logging(params.log)
    rank, sync = TransRank(params, rank_id, local_index), None
    failed = False
    try:
        sync = BenchmarkSync(params, rank_id)
        sync.agree(params.signature())
        rank.initialize(sync)
        report = progress_reporter(queue, local_index)
        bench = PairwiseBenchmark(rank, sync, params, TransCase, on_progress=report)
        results = bench.run()
        report("finishing")
        sync.publish(results)
        sync.barrier("results published")
        rows = rows_to_report(params, rank_id, sync)
        sync.barrier("finished")
        rank.close()
        sync.barrier("engines closed")
        queue.put({"rank_id": rank_id, "results": rows})
    except Exception as error:  # noqa: BLE001 - report native/worker failures to the parent
        failed = True
        LOGGER.error("Trans rank failed: rank=%s protocol=%s error=%s", rank_id, params.protocol, error)
        queue.put({"rank_id": rank_id, "error": str(error)})
        if sync is not None:
            if not isinstance(error, PeerFailedError):
                sync.fail(str(error))
            sync.finish_failure()
    finally:
        try:
            rank.close()
        except Exception as error:  # noqa: BLE001 - retain buffers on failed teardown
            failed = True
            LOGGER.error("Trans cleanup failed: rank=%s error=%s", rank_id, error)
            queue.put({"rank_id": rank_id, "error": str(error)})
        queue.close()
        queue.join_thread()
    if failed:
        raise SystemExit(1)
