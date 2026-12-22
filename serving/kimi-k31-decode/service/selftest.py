"""Standard-library checks without importing vLLM, touching hardware or using the network."""
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import serve
from kv_bench_layout import _runs, matches


def test_launch():
    nodes = serve.parse_nodes(",".join(f"192.0.2.{i}" for i in range(1, 5)))
    for cap, seq, kv in [(144, 8, 33), (72, 4, 17)]:
        for rank in range(4):
            env, args = serve.launch(nodes, rank, "eth0", cap)
            assert int(env["KIMI_RESERVED_GIB"]) == 144 - cap
            assert env["HCCL_IF_IP"] == nodes[rank]
            assert args["data_parallel_start_rank"] == 16 * rank
            assert args["data_parallel_address"] == nodes[0]
            assert args["max_num_seqs"] == seq
            assert args["kv_cache_memory_bytes"] == kv * 1024**3
            assert args["compilation_config"]["max_cudagraph_capture_size"] == seq * 4
            sizes = args["additional_config"]["finegrained_tp_config"]
            assert len(sizes) == 7 and set(sizes.values()) == {8}
            cmd = serve.command(args)
            transfer = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
            assert transfer == args["kv_transfer_config"]
            cfg = SimpleNamespace(
                model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k31")),
                load_config=SimpleNamespace(load_format="dummy"),
                kv_transfer_config=SimpleNamespace(**transfer),
                parallel_config=SimpleNamespace(tensor_parallel_size=1),
                speculative_config=SimpleNamespace(**args["speculative_config"]),
            )
            with patch.dict(os.environ, env):
                assert matches(cfg)
                cfg.load_config.load_format = "auto"
                assert not matches(cfg)
    assert _runs([1, 1, 3, 2, 7], 8) == [(1, 4), (7, 8)]
    try:
        _runs([8], 8)
    except ValueError:
        pass
    else:
        raise AssertionError("Out-of-range physical block accepted")


if __name__ == "__main__":
    test_launch()
    print("Service plan checks passed")
