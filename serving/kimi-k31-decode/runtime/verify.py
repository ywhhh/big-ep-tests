"""Run in the prepared container. Does not launch a service or inference request."""
from dataclasses import fields
from importlib import metadata
from pathlib import Path

import numpy as np
import scipy
import torch
import torch_npu
import vllm
import vllm_ascend
from vllm.config.speculative import SpeculativeConfig
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import DecodeBenchConnector
from vllm.entrypoints.launchers import dp_supervisor
from vllm_ascend.ascend_config import FinegrainedTPConfig
import sys
import kv_bench_layout
import memory_kv
import memwrap

print("vLLM", vllm.__version__, vllm.__file__)
print("Ascend", metadata.version("vllm-ascend"), vllm_ascend.__file__)
print("Python packages", torch.__version__, torch_npu.__version__, np.__version__, scipy.__version__)
if vllm.__version__ != "0.34.0" or torch.arange(3).numpy().tolist() != [0, 1, 2]:
    raise RuntimeError("vLLM version or torch/NumPy compatibility mismatch")
if "KIMI_EP64_BENCH" not in Path(dp_supervisor.__file__).read_text():
    raise RuntimeError("dp_supervisor overlay not in use")
if "memwrap" not in (Path(vllm_ascend.__file__).parent / "worker/worker.py").read_text():
    raise RuntimeError("Ascend overlay not in use")
keys = ("qkv_iproj", "gproj", "oproj", "mlp", "embedding", "lmhead", "shared_expert")
if not {k + "_tensor_parallel_size" for k in keys} <= {f.name for f in fields(FinegrainedTPConfig)}:
    raise RuntimeError("missing localTP options")
rates = SpeculativeConfig._acceptance_length_to_rates(2.7, 3)
if not np.allclose(rates, [1., .7, 0.]):
    raise RuntimeError(f"unexpected position acceptance rates {rates}")
# Importing these modules initializes the Ascend Triton backend and queries a live device.
if "--with-device" in sys.argv:
    from vllm_ascend.models.kimi_k3 import kimi_k3, kimi_k3_dspark
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    print("Device imports", NPUModelRunner.__name__)
else:
    for module in ["models/kimi_k3/kimi_k3.py", "models/kimi_k3/kimi_k3_dspark.py",
                   "worker/v2/model_runner.py"]:
        path = Path(vllm_ascend.__file__).parent / module
        compile(path.read_bytes(), str(path), "exec")
    print("Kimi / DSpark / NPUModelRunner syntax OK (device imports skipped)")
print("OK", DecodeBenchConnector.__name__, rates)
