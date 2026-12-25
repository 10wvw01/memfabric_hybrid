"""Explicit vLLM worker entrypoint shared by the server and the offline benchmark."""

import os

from vllm_ascend._310p.worker_310p import NPUWorker310


class PrefillWorker(NPUWorker310):
    def init_device(self):
        cfg = self.vllm_config.additional_config or {}
        devices = cfg.get("benchmark_physical_devices")
        if devices is not None:
            if len(set(devices)) != 2 or self.parallel_config.world_size != 2 or len(devices) != 2:
                raise ValueError("Two distinct physical devices are required")
            self.local_rank = devices[self.rank]
        super().init_device()

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        options = (self.vllm_config.additional_config or {}).get("memfabric_tp2", {})
        if options.get("enabled"):
            if os.environ.get("MF_SDMA_ORCH_ON_DEMAND") != "1":
                raise RuntimeError("Source fused_ops/env.sh before starting the model")
            from .tp2_ar import TP2Reduce

            self.tp2_reduce = TP2Reduce(self, options)
        return result

    def fusion_state(self):
        runtime = getattr(self, "tp2_reduce", None)
        return runtime.snapshot() if runtime else {}

    def shutdown(self):
        try:
            runtime = getattr(self, "tp2_reduce", None)
            if runtime is not None:
                self.tp2_reduce = None
                runtime.session.teardown()
        finally:
            super().shutdown()
