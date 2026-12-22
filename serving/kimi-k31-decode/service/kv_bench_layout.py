"""Isolated Kimi EP64 vLLM 0.34 synthetic-KV adapter.

Call apply() once per worker BEFORE its transfer group is constructed.
The MultiConnector itself still owns scheduling and all transfer metadata.
"""
from functools import wraps
import math
import os

_CHAIN = ["DecodeBenchConnector", "PreemptOffloadConnector"]


def matches(vc):
    """This run's dummy Kimi/DSpark chain only. No P-side, custom or network KV."""
    if os.environ.get("KIMI_EP64_BENCH") != "1":
        return False
    tf = getattr(vc, "kv_transfer_config", None)
    if (getattr(tf, "kv_connector", None) != "MultiConnector"
            or getattr(tf, "kv_role", None) != "kv_consumer"
            or getattr(tf, "kv_connector_module_path", None)):
        return False
    chain = (getattr(tf, "kv_connector_extra_config", None) or {}).get("connectors") or []
    if (not all(isinstance(c, dict) and c.get("kv_role") == "kv_consumer"
                and not c.get("kv_connector_module_path") for c in chain)
            or [c.get("kv_connector") for c in chain] != _CHAIN):
        return False
    model = getattr(vc, "model_config", None)
    hf = getattr(model, "hf_config", None)
    archs = getattr(hf, "architectures", None) or []
    fmt = getattr(getattr(vc, "load_config", None), "load_format", None)
    return (getattr(fmt, "value", fmt) == "dummy"
            and ("KimiK31ForConditionalGeneration" in archs
                 or getattr(hf, "model_type", None) in ("kimi_k31", "k3_dspark"))
            and getattr(getattr(vc, "speculative_config", None), "method", None) == "dspark"
            and getattr(getattr(vc, "parallel_config", None), "tensor_parallel_size", None) == 1)


def _runs(ids, pages):
    """Coalesce adjacent physical pages, never fill gaps between them."""
    spans = []
    for i in sorted(set(ids)):
        if not isinstance(i, int) or not 0 <= i < pages:
            raise ValueError(f"Invalid physical KV page {i!r} for a {pages}-page pool")
        if spans and spans[-1][1] == i:
            spans[-1] = (spans[-1][0], i + 1)
        else:
            spans.append((i, i + 1))
    return spans


def _view(t, pages, mean, fp8, mamba, torch):
    """Each manager page owns one or more dense kernel rows, possibly padded."""
    if t.ndim < 2 or t.shape[0] % pages or t.shape[0] < pages:
        raise ValueError(f"Invalid Kimi page geometry {tuple(t.shape)} for {pages} physical pages")
    scale = t.shape[0] // pages
    if mamba and scale != 1:
        raise ValueError("KDA conv and recurrent state need one tensor row per page")
    # The binding may have leading storage_offset and a stride larger than
    # the logical payload. Never flatten padded storage across page boundaries.
    width = math.prod(t.shape[1:])
    if t.stride(0) < width or not t[0].is_contiguous():
        raise ValueError(f"Unsupported Kimi inner page layout {t.shape}, {t.stride()}")
    # Ascend FP8 fill/index_put support varies. Encode the actual byte on CPU
    # once, retaining the device view's stride, padding and storage offset.
    if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        fp8 = t.dtype
    elif t.dtype != torch.uint8:
        fp8 = None
    if fp8 is not None:
        scalar = torch.tensor(mean, dtype=torch.float32, device="cpu").to(fp8)
        return t.view(torch.uint8), scale, scalar.view(torch.uint8).item()
    # Packed integer rows can contain metadata. Use only the all-zero bit
    # pattern there, matching vLLM's non-floating fallback.
    return t, scale, mean if t.dtype.is_floating_point else 0


class _PageFiller:
    def __init__(self, worker, config):
        if worker.startup_fill or worker.fill_std != 0 or not math.isfinite(worker.fill_mean):
            raise ValueError("Kimi simulation requires per-request constant KV fill")
        self.worker = worker
        self.config = config
        self.pages = config.num_blocks
        if self.pages <= 0:
            raise ValueError("Invalid number of KV pages")
        self.groups = {}
        self.original_register = worker.register_kv_caches

    def register(self, kv_caches):
        import torch
        self.original_register(kv_caches)
        self.groups.clear()
        for idx, names in self.worker.group_to_layers.items():
            group = self.config.kv_cache_groups[idx]
            if not group.enable_kv_transfer:
                continue
            views = []
            for layer in names:
                cache = kv_caches.get(layer)
                components = cache if isinstance(cache, (tuple, list)) else (cache,)
                if not components or any(not isinstance(t, torch.Tensor) for t in components):
                    raise TypeError(f"Unbound Kimi KV component in {layer}")
                spec = group.kv_cache_spec
                spec = getattr(spec, "kv_cache_specs", {}).get(layer, spec)
                mamba = hasattr(spec, "mamba_cache_mode")
                mean = 0.0 if idx in self.worker._zero_fill_group_ids else self.worker.fill_mean
                # Only a non-packed uint8 tensor with a plain per-tensor FP8
                # spec may use vLLM's reinterpretation. Never cast scale data.
                fp8 = (self.worker._fp8_dtypes.get(layer) if len(components) == 1
                       and not getattr(spec, "uses_packed_sfa_main_cache", False) else None)
                for t in components:
                    if t.numel():
                        views.append(_view(t, self.pages, mean, fp8, mamba, torch))
            if not views:
                raise ValueError(f"Missing active KV bindings for group {idx}")
            self.groups[idx] = views
        scales = sorted({s for group in self.groups.values() for _,s,_ in group})
        print(f"Kimi DecodeBench physical-page fill: pages={self.pages}, "
              f"groups={len(self.groups)}, kernel_rows_per_page={scales}", flush=True)

    def start(self, metadata):
        if not metadata.reqs_to_fill:
            return
        # Input IDs are physical manager block IDs selected by vLLM, with
        # null blocks and previously matched prefix blocks already removed.
        selected = {}
        for blocks, _tokens in metadata.reqs_to_fill.values():
            for idx, ids in enumerate(blocks):
                if ids:
                    if idx not in self.groups:
                        raise ValueError(f"Unregistered KV group {idx}")
                    selected.setdefault(idx, set()).update(ids)
        plan = [(self.groups[idx], _runs(ids, self.pages)) for idx, ids in selected.items()]
        for group, spans in plan:
            for view, scale, value in group:
                for begin, end in spans:
                    view.narrow(0, begin * scale, (end - begin) * scale).fill_(value)


def apply():
    """Attach only to the selected worker child, preserving the scheduler and offload path."""
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
    original = MultiConnector.__init__
    if getattr(original, "_kimi_ep64_pages", False):
        return

    @wraps(original)
    def init(self, vllm_config, role, kv_cache_config):
        original(self, vllm_config, role, kv_cache_config)
        if not matches(vllm_config):
            return
        decoder, offload = self.sub_connectors
        if (type(decoder).__name__ != _CHAIN[0] or type(offload).__name__ not in
                ("PreemptOffloadConnector", "PreemptOffloadConnectorV1")):
            raise ValueError("Different connectors selected from Kimi benchmark configuration")
        worker = decoder.connector_worker
        if worker is not None:
            filler = _PageFiller(worker, kv_cache_config)
            worker.register_kv_caches = filler.register
            worker.start_fill_kv = filler.start

    init._kimi_ep64_pages = True
    MultiConnector.__init__ = init
