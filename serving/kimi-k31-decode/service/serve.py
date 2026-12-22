"""Run one node of the Kimi K3.1 EP64 Decode benchmark inside the prepared image."""
import argparse
import ipaddress
import json
import os
from pathlib import Path

LOCAL_DP = 16
NODES = 4
PORT = 28640


def parse_nodes(value):
    try:
        nodes = [str(ipaddress.IPv4Address(s.strip())) for s in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    if len(nodes) != NODES or len(set(nodes)) != NODES:
        raise argparse.ArgumentTypeError("Expected four distinct IPv4 addresses")
    return nodes


def launch(nodes, node_rank, iface, capacity):
    ip = nodes[node_rank]
    batch, kv, hold = {144: (8, 33, 0), 72: (4, 17, 72)}[capacity]
    env = dict(
        KIMI_EP64_BENCH="1",
        KIMI_RESERVED_GIB=str(hold),
        HCCL_IF_IP=ip, VLLM_HOST_IP=ip, GLOO_SOCKET_IFNAME=iface,
        TP_SOCKET_IFNAME=iface, HCCL_SOCKET_IFNAME=iface,
        ASCEND_LOCAL_COMM_RES='{"version":"1.3"}', VLLM_RPC_TIMEOUT="3600000",
        VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="2400", VLLM_ENGINE_READY_TIMEOUT_S="3600",
        HCCL_EXEC_TIMEOUT="600", HCCL_CONNECT_TIMEOUT="900", HCCL_BUFFSIZE="512",
        HCCL_OP_EXPANSION_MODE="CCU_SCHED", OMP_PROC_BIND="false", OMP_NUM_THREADS="8",
        OPENBLAS_NUM_THREADS="1", PYTORCH_NPU_ALLOC_CONF="expandable_segments:True",
        TASK_QUEUE_ENABLE="1", VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_SSM_CONV_STATE_LAYOUT="SD", VLLM_KV_CACHE_LAYOUT="HND",
        VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_RANDOMIZE_DP_DUMMY_INPUTS="0",
        TOKENIZERS_PARALLELISM="false", HF_DATASETS_OFFLINE="1", VLLM_DO_NOT_TRACK="1",
    )
    modules = ("qkv_iproj", "gproj", "oproj", "mlp", "embedding", "lmhead", "shared_expert")
    local_tp = {f"{module}_tensor_parallel_size": 8 for module in modules}
    spec = dict(
        method="dspark", model="/bench/conf/draft", num_speculative_tokens=3,
        draft_tensor_parallel_size=1, draft_sample_method="greedy", enforce_eager=False,
        kv_cache_dtype="auto", rejection_sample_method="synthetic",
        synthetic_acceptance_length=2.7,
    )
    additional = dict(
        finegrained_tp_config=local_tp, enable_mlapo=True, enable_force_eplb=True,
        enable_shared_expert_dp=False, multistream_overlap_shared_expert=True,
        scheduler_config=dict(recompute_scheduler_enable=True),
    )
    role = "kv_consumer"
    connectors = [
        dict(kv_connector="DecodeBenchConnector", kv_role=role,
             kv_connector_extra_config=dict(fill_mean=0.015, fill_std=0.0, startup_fill=False)),
        dict(kv_connector="PreemptOffloadConnector", kv_role=role,
             kv_connector_extra_config=dict(cpu_bytes_to_use_per_rank=4 * 1024**3)),
    ]
    args = dict(
        host=ip, port=PORT, distributed_executor_backend="mp", data_parallel_backend="mp",
        data_parallel_address=nodes[0], data_parallel_rpc_port=28672,
        data_parallel_size=NODES * LOCAL_DP, data_parallel_size_local=LOCAL_DP,
        data_parallel_start_rank=LOCAL_DP * node_rank, data_parallel_multi_port_external_lb=True,
        api_server_count=1, data_parallel_supervisor_port=28660, tensor_parallel_size=1,
        decode_context_parallel_size=1, prefill_context_parallel_size=1, pipeline_parallel_size=1,
        enable_expert_parallel=True, served_model_name="kimi-k3.1-pro", trust_remote_code=True,
        load_format="dummy", seed=1024, max_num_seqs=batch, max_model_len=133632,
        max_num_batched_tokens=128, kv_cache_memory_bytes=kv * 1024**3,
        gpu_memory_utilization=0.93, enable_prefix_caching=True, enable_prompt_tokens_details=True,
        block_size=1536, cp_kv_cache_interleave_size=1536, kv_cache_dtype="fp8",
        quantization="ascend", attention_config=dict(indexer_kv_dtype="fp8"),
        tokenizer_mode="kimi_k3", mm_processor_cache_gb=0, mm_encoder_tp_mode="data",
        skip_mm_profiling=True, use_replayssm=True,
        compilation_config=dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_num_of_warmups=1,
                                max_cudagraph_capture_size=batch * (spec["num_speculative_tokens"] + 1)),
        speculative_config=spec, additional_config=additional,
        kv_transfer_config=dict(kv_connector="MultiConnector", kv_role=role,
                                kv_connector_extra_config=dict(connectors=connectors)),
        generation_config="vllm", disable_uvicorn_access_log=True,
    )
    return env, args


def command(args):
    argv = ["vllm", "serve", "/bench/conf/target"]
    for key, value in args.items():
        argv.append("--" + key.replace("_", "-"))
        if value is not True:
            argv.append(json.dumps(value, separators=(",", ":")) if isinstance(value, dict) else str(value))
    return argv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=parse_nodes, required=True, help="Four ordered IPv4 addresses, comma-separated")
    parser.add_argument("--node-rank", type=int, choices=range(NODES))
    parser.add_argument("--iface", help="Local network interface for HCCL and Gloo")
    parser.add_argument("--capacity", type=int, choices=[144, 72], default=144, help="Usable GiB per device")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--endpoints", action="store_true", help="Print ordered URLs and exit")
    mode.add_argument("--dry-run", action="store_true", help="Print the launch plan and exit")
    opts = parser.parse_args()
    if opts.endpoints:
        for addr in opts.nodes:
            for port in range(PORT, PORT + LOCAL_DP):
                print(f"http://{addr}:{port}")
        return
    if opts.node_rank is None or not opts.iface:
        parser.error("--node-rank and --iface are required to generate or execute a launch plan")
    env, args = launch(opts.nodes, opts.node_rank, opts.iface, opts.capacity)
    payload = json.dumps([env, args], indent=2)
    if opts.dry_run:
        print(payload)
        return

    os.umask(0o077)
    for key in list(os.environ):
        if key.lower() in {"all_proxy", "ftp_proxy", "http_proxy", "https_proxy"}:
            del os.environ[key]
    os.environ.update(env)
    os.environ["KIMI_KV_OUTPUT_DIR"] = "/out"
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [
        str(Path(__file__).resolve().parent), "/bench/runtime/vendor",
        "/bench/runtime/vllm-0.34.0", "/vllm-workspace/vllm-ascend", os.getenv("PYTHONPATH")
    ]))
    Path("/out/launch.json").write_text(payload)
    first = args["data_parallel_start_rank"]
    print("Starting local ranks", first, "through", first + LOCAL_DP - 1, flush=True)
    argv = command(args)
    os.execvp(argv[0], argv)


if __name__ == "__main__":
    main()
