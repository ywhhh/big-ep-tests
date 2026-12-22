"""Read vLLM 0.34's single backing cache plan and its scheduler high-water marks."""
import functools
import json
import os
import time
import warnings
from pathlib import Path


def _part(s):
    if getattr(s, "is_draft", False):
        return "draft"
    n = type(s).__name__
    if "Mamba" in n or hasattr(s, "mamba_cache_mode"):
        return "kda"
    if "Indexer" in n:
        return "indexer"
    return "mla"


def _spec(s, vc):
    info = dict(kind=_part(s), spec=type(s).__name__)
    for k in ("block_size", "page_size_bytes", "real_page_size_bytes", "page_size_padded",
              "state_content_size_bytes", "state_alignment", "tokens_per_state", "dtype", "num_kv_heads",
              "head_size", "scale_dim", "scale_dtype", "mamba_cache_mode", "num_speculative_blocks",
              "num_prefill_checkpoint_blocks", "dcp_sharded", "is_draft", "shapes", "dtypes"):
        try:
            value = getattr(s, k)
            info[k] = json.loads(json.dumps(value, default=str))
        except Exception:
            pass
    if vc is not None:
        try:
            info["max_req_blocks"] = s.max_num_blocks_per_req(vc, vc.model_config.max_model_len)
            info["max_req_bytes"] = s.max_memory_usage_bytes(vc)
        except Exception:
            pass
    return info


def describe(c, vllm_config=None):
    """Return JSON-compatible worker fields suitable for d.update(describe(c, self.vllm_config))."""
    try:
        tensors = [dict(size=t.size, layers=list(t.layers), offset=t.offset, layer_stride=t.layer_stride,
                        block_stride=t.block_stride, host_resident=getattr(t, "host_resident", False))
                   for t in c.kv_cache_tensors]
        sizes = {t["size"] for t in tensors if not t["host_resident"]}
        size = next(iter(sizes)) if len(sizes) == 1 else None
        n = int(c.num_blocks)
        groups = []
        for i, g in enumerate(c.kv_cache_groups):
            spec = g.kv_cache_spec
            layer_specs = getattr(spec, "kv_cache_specs", None) or {}
            parts = []
            for layer in g.layer_names:
                info = _spec(layer_specs.get(layer, spec), vllm_config)
                for p in parts:
                    if p["parameters"] == info:
                        p["layers"].append(layer)
                        break
                else:
                    parts.append(dict(parameters=info, layers=[layer]))
            groups.append(dict(id=i, host_resident=getattr(g, "host_resident", False),
                               spec=type(spec).__name__, parts=parts))
        out = dict(num_blocks=n, kv_allocated=size, kv_block_bytes=size//n if n and size and size%n==0 else None,
                   tensors=tensors, groups=groups, kv_layout=getattr(c, "kv_cache_layout", None))
        for sub, keys in (("model_config", ("max_model_len",)), ("cache_config", ("block_size",
                          "enable_prefix_caching","mamba_block_size","mamba_cache_mode","kv_cache_memory_bytes")),
                          ("parallel_config", ("tensor_parallel_size","data_parallel_size","decode_context_parallel_size")),
                          ("scheduler_config", ("max_num_seqs","max_num_batched_tokens")),
                          ("speculative_config", ("num_speculative_tokens",))):
            cfg = getattr(vllm_config, sub, None)
            out.update({k: getattr(cfg, k, None) for k in keys})
        return out
    except Exception as ex:
        return {"kv_plan_error": repr(ex)}


def sample(scheduler):
    """Call immediately after schedule(). No NPU operations. Output only on a new peak for that local BS."""
    if getattr(scheduler, "_kmem_disable", False):
        return
    try:
        manager = scheduler.kv_cache_manager
        pool = manager.block_pool
        free = pool.get_num_free_blocks()
        n = pool.num_gpu_blocks
        used = n - 1 - free
        running = len(scheduler.running)
        if not running and not used:
            return
        peaks = getattr(scheduler, "_kmem_peaks", None)
        if peaks is None:
            peaks = scheduler._kmem_peaks = {}
        if peaks.get(running, -1) >= used:
            return
        peaks[running] = used
        rank = int(scheduler.vllm_config.parallel_config.data_parallel_rank)
        groups = []
        for m in getattr(getattr(manager, "coordinator", None), "single_type_managers", ()):
            ids = {b.block_id for blocks in m.req_to_blocks.values() for b in blocks if not b.is_null}
            groups.append(dict(unique=len(ids), manager=type(m).__name__, host_pool=m.block_pool is not pool))
        record = dict(rank=rank, pid=os.getpid(), timestamp=time.time(), running=running,
                      num_blocks=n, used_blocks=used, free_blocks=free, null_blocks=1, groups=groups,
                      waiting=len(scheduler.waiting), scheduler=type(scheduler).__name__)
        directory = os.environ.get("KIMI_KV_OUTPUT_DIR", "/out")
        with (Path(directory) / ("kv-peak-%d.jsonl" % rank)).open("a") as h:
            h.write(json.dumps(record, separators=(",", ":"), default=str) + "\n")
    except Exception as ex:
        scheduler._kmem_disable = True
        warnings.warn("KV peak capture disabled: " + repr(ex))


def attach_scheduler(cls):
    """Instrument the scheduler class in this process, preserving sync/async method dispatch."""
    base = cls.schedule
    if getattr(base, "_kmem_hook", False):
        return cls

    @functools.wraps(base)
    def wrapped(self, *args, **kwargs):
        ret = base(self, *args, **kwargs)
        sample(self)
        return ret
    wrapped._kmem_hook = True
    cls.schedule = wrapped
    return cls
