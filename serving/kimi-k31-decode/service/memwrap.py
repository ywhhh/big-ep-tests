"""Sample vLLM Ascend initialization boundaries and optionally reserve HBM."""
import functools
import json
import os
from pathlib import Path
import time

OUTPUT = Path("/out")
GIB = 1 << 30


def _reserve(worker, torch, rank, amount):
    if amount != 72 or hasattr(worker, "_capacity_hold"):
        raise RuntimeError("Expected a single 72 GiB reservation per worker")
    before = torch.npu.mem_get_info()[0]
    live = torch.npu.memory_allocated()
    worker._capacity_hold = [
        torch.empty((GIB,), dtype=torch.uint8, device="npu") for _ in range(amount)
    ]
    torch.npu.synchronize()
    after = torch.npu.mem_get_info()[0]
    alloc = torch.npu.memory_allocated() - live
    info = dict(rank=rank, capacity_hold_bytes=amount * GIB, observed_alloc_delta=alloc,
                free_before=before, free_after=after, observed_free_delta=before - after,
                time=time.time())
    (OUTPUT / f"hold-{rank}.json").write_text(json.dumps(info))
    if alloc != amount * GIB or before - after < (amount - 0.125) * GIB:
        raise RuntimeError(f"Failed to confirm HBM reservation: {info}")


def _sample(worker, torch, rank, name, mark, args, kwargs):
    free, total = torch.npu.mem_get_info()
    data = dict(
        timestamp=time.time(), rank=rank, pid=os.getpid(), stage=f"{name}_{mark}",
        total=total, used=total - free, allocated=torch.npu.memory_allocated(),
        reserved=torch.npu.memory_reserved(), peak_allocated=torch.npu.max_memory_allocated(),
        peak_reserved=torch.npu.max_memory_reserved(),
    )
    if name == "initialize_from_config":
        config = args[0] if args else kwargs.get("kv_cache_config")
        if mark == "exit":
            config = getattr(worker.model_runner, "kv_cache_config", None) or config
        if config is not None:
            from memory_kv import describe
            data.update(describe(config, worker.vllm_config))
    with (OUTPUT / f"memory-{rank}.jsonl").open("a") as f:
        f.write(json.dumps(data, default=str) + "\n")


def _wrap(name, fn):
    @functools.wraps(fn)
    def observed(self, *args, **kwargs):
        import torch
        rank = int(self.vllm_config.parallel_config.data_parallel_rank)
        if name == "initialize_from_config":
            from kv_bench_layout import apply
            apply()
        amount = int(os.environ.get("KIMI_RESERVED_GIB", "0"))
        if name == "load_model" and amount:
            _reserve(self, torch, rank, amount)
        _sample(self, torch, rank, name, "enter", args, kwargs)
        try:
            return fn(self, *args, **kwargs)
        finally:
            _sample(self, torch, rank, name, "exit", args, kwargs)
    return observed


def attach(cls):
    if os.environ.get("KIMI_EP64_BENCH") != "1" or getattr(cls, "_kimi_memwrap", False):
        return
    for name in ("load_model", "determine_available_memory", "initialize_from_config",
                 "compile_or_warm_up_model"):
        setattr(cls, name, _wrap(name, getattr(cls, name)))
    cls._kimi_memwrap = True
