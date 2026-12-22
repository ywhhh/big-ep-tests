# Ascend 950DT 上运行 Kimi K3.1 Pro 和 GLM-5.3

单独测试 Kimi Decode 时，见 [EP64 + localTP8 四机流程](kimi-k31-decode/README.md)。该流程使用假权重、模拟 KV 和合成接受长度，覆盖 128K 输入、1,024 输出下的带宽与显存容量对照。

| 目标 | 机器与模型 | 从哪里开始 | 验证进度 |
|---|---|---|---|
| Kimi 真实权重、文本请求经 prefill 和 decode 返回 | 8 台 × 8 卡，W4A8_MXFP 主模型和兼容 DSpark draft | 第 1、2、5 节 | 官方 4P4D 配方，本地待联调 |
| Kimi 单独验证 prefill 和前缀命中率 | 1 台 × 8 卡，93 层，路由专家总数缩至 112，dummy 权重 | 第 1、3 节 | 已跑通，6144-token 请求实测命中率 0%、50%、75% |
| GLM-5.3 真实权重、单机合设服务 | 1 台 × 8 张 96 GB 卡，W4A4C8 MXFP4 | 第 1、4、5 节 | 官方有启动和短请求记录，本地待验证 |

这里的端到端验收包含 tokenizer、模型权重加载、请求调度、prefill、逐步 decode 和文本响应。独立 DeepGEMM MegaMoE 测试包不参与启动。要判定服务实际选择了哪个 MoE kernel，在对应阶段抓取设备 trace，单算子包可用或命令中开启 EP 都不能证明服务调用了它。

## 1. 准备镜像、权重和节点

Kimi 选官方专用 A5 镜像；GLM 选 950DT 的 vLLM-Ascend A5 镜像。联网时先拉取，隔离机使用 docker save/load 转运，同时准备完整权重、tokenizer、模型代码，以及与镜像对应的 vllm-ascend 示例源码（Kimi proxy 在 examples/disaggregated_prefill_v1 下）。同一部署各节点使用相同镜像摘要和模型版本。权重目录必须在各节点容器内使用同一路径。Quay CANN beta.1 单算子环境需要另外准备 vLLM 服务镜像。

~~~bash
# 在宿主机按模型选择一项
export IMAGE=quay.io/ascend/vllm-ascend:kimi-k3.1-pro-a5
# GLM 改用下面这一项
# export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5
docker pull "$IMAGE"
docker image inspect "$IMAGE" --format '{{.RepoDigests}}'
~~~

宿主机确认 npu-smi info 显示八张空闲 950DT。按对应官方文档第 4 节启动容器，使用本机的驱动、通信设备、HCCL rootinfo、HIXL 配置和路由文件，开启 host 网络，另将权重挂载到 /models，将工作目录挂载到 /work。多机首跑前核实各节点 NIC、可达 IP、通信端口，并做跨机 HCCL 验证。在每个容器内执行以下检查。若复用内部的 034-cann930-20261203b 归档，将此前的 vllm-034-runtime.tar.gz 解压到宿主机 vllm-runtime 目录，并给 docker run 加上 `-v "$PWD/vllm-runtime:/mnt/xds/sfs/x00991183/vllm-src-034/vllm:ro"`；官方自包含镜像按其安装说明启动。

~~~bash
vllm --version
python -c 'import vllm,vllm_ascend,torch,torch_npu; print(vllm.__file__,vllm_ascend.__file__,torch.npu.device_count()); assert torch.npu.device_count()==8'
~~~

权重来源和容器参数见 [Kimi 950DT 部署指南](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/Kimi-K3.1-Pro.html)、[Kimi 主模型](https://www.modelscope.cn/models/Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp)、[GLM 部署指南](https://docs.vllm.ai/projects/ascend/en/main/tutorials/models/GLM5.2.html)和 [GLM-5.3 单机量化权重](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-w4a4c8-mxfp4)。Kimi DSpark draft 需与目标 checkpoint 和 950DT 量化版本兼容。

## 2. Kimi 真实权重端到端，4P4D

| 节点 | 并行参数 | API 和 KV |
|---|---|---|
| P0–P3 | DP1、PP4、TP1、PCP8，按 24/24/24/21 切 93 层；eager | P0 提供 API，P1–P3 headless，MooncakeConnectorV2 producer |
| D0–D3 | DP4、每节点 TP8、DCP8、开启 EP；FULL_DECODE_ONLY 图回放 | 四个 D 各有 API，MooncakeConnectorV2 consumer |

本文附录内置 950DT 基础模板。将本文按原文件名保存到容器工作目录。以下所有命令在 Bash 中执行。先将两个模板提取出来。

~~~bash
cd /work
python - <<'PY'
from pathlib import Path
s = Path('950dt-kimi-glm.md').read_text()
for role in ('prefill', 'decode'):
    marker = f'<!-- template-{role} -->\n```bash\n'
    Path(f'{role}.sh').write_text(s.split(marker, 1)[1].split('\n```', 1)[0]+'\n')
PY
~~~

1. 在每个角色的脚本中，将主模型路径换成实际挂载位置，填写所有尖括号占位项。每个 engine ID 唯一，KV 端口、用于通信的本机 IP 和网卡必须匹配现场拓扑；profiler 目录可写。P/D 使用同一个真实 draft，草稿数 3，draft TP 在 P 为 1、D 为 8。两侧保持 block size 和 CP interleave 都为 1536，主 KV 和 indexer KV 都为 FP8。部署前用下面的检查找出尚未填写的项目。

~~~bash
grep -nE '<[A-Z_]+>' prefill.sh decode.sh
bash -n prefill.sh && bash -n decode.sh
~~~

2. 在 P0–P3 分别设 NODE_RANK 为 0、1、2、3，MASTER_ADDR 统一为 P0，MASTER_PORT 一致。先在 P0 启动，再在其余三个节点启动，各节点独立运行。P0 在其他 PP rank 加入前会等待。

~~~bash
cd /work
bash prefill.sh > kimi-prefill.log 2>&1
~~~

3. D0–D3 各开一个终端，将下面的 D_RANK 分别设为 0、1、2、3。设置 D0 的真实通信 IP，在所有 D 节点使用相同 DP RPC 端口。下面直接传入附录模板所需的七个参数，等价于每节点由官方 launcher 拉起一个本地 DP 实例。先启动 D0，再启动其他 D。

~~~bash
cd /work
D_RANK=0
D_MASTER_IP=${D_MASTER_IP:?请先 export D_MASTER_IP 为 D0 的通信 IP}
bash decode.sh 0,1,2,3,4,5,6,7 9000 4 "$D_RANK" "$D_MASTER_IP" 13389 8 > kimi-decode.log 2>&1
~~~

4. 从 proxy 节点确认 P0 和四个 D 的 /health 均返回 HTTP 200，再注册它们。下面使用各 D 的示例端口 9000。P0_PORT 填 P0 模板的 API_PORT；各 IP 填对 proxy 可达的地址。实际用户请求发往 proxy 的 8000 端口。

~~~bash
python "${ASCEND_SRC:?}/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py" \
  --host 0.0.0.0 --port 8000 --workers 1 \
  --prefiller-hosts "${P0_IP:?}" --prefiller-ports "${P0_PORT:?}" \
  --decoder-hosts "${D0_IP:?}" "${D1_IP:?}" "${D2_IP:?}" "${D3_IP:?}" \
  --decoder-ports 9000 9000 9000 9000
~~~

真实部署保留 896 个路由专家和原始量化描述。移除冒烟测试使用的 dummy、skip-tokenizer-init、模拟 KV 和 synthetic acceptance；需要由真实 draft 验证产生接受长度。若 API 均健康但 proxy 的首请求卡住，先用同一请求对照 P、D 两端日志，检查 KV 传输端口、engine ID、producer/consumer 角色和两侧声明的拓扑。

## 3. Kimi prefill 改造：单机造请求，测 0%、50%、75% 前缀命中

改造集中在模型描述、启动参数和请求构造三处。保留 vLLM 自己的 scheduler、prefix cache 和 prefill forward。探针在服务节点本机通过回环 HTTP 提交 token IDs；无需独立客户端机器。真实 P/D 部署也可从 proxy 所在节点运行探针，API 指向 proxy，metrics 单独指向 P0。

**准备 dummy 模型描述。** 从主模型仓库取 config.json、quant_model_description.json、generation_config.json、preprocessor_config.json 到 /work/kimi-meta。仅用于本节时不需要权重分片。复制到新目录，保留 93 层和 Top‑16，专家总数设为 112，并同步过滤量化描述。EP8 时每 rank 有 14 个专家，完整模型 EP8 则有 112 个；这会改变路由、通信和显存，不能据此宣称整模性能对齐。

~~~bash
cd /work
python - <<'PY'
import json, re, shutil
from pathlib import Path
src, dst = Path('kimi-meta'), Path('kimi-dummy-112')
dst.mkdir(exist_ok=True)
cfg = json.loads((src/'config.json').read_text())
t = cfg['text_config']
assert (t['num_hidden_layers'], t['num_experts'], t['num_experts_per_token']) == (93,896,16)
t['num_experts'] = 112
(dst/'config.json').write_text(json.dumps(cfg))
q = json.loads((src/'quant_model_description.json').read_text())
def keep(key):
    m = re.search(r'\.experts\.(\d+)\.', key)
    return not (key.startswith('language_model.') and m and int(m[1]) >= 112)
(dst/'quant_model_description.json').write_text(json.dumps({k:v for k,v in q.items() if keep(k)}))
for f in ('generation_config.json','preprocessor_config.json'):
    shutil.copyfile(src/f, dst/f)
PY
export VLLM_USE_V2_MODEL_RUNNER=1 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
vllm serve /work/kimi-dummy-112 --served-model-name kimi-k3.1-pro --host 127.0.0.1 --port 29131 \
  --load-format dummy --skip-tokenizer-init --dtype bfloat16 --quantization ascend \
  --kv-cache-dtype fp8 --attention_config.indexer_kv_dtype fp8 \
  --tensor-parallel-size 8 --enable-expert-parallel --max-model-len 8192 \
  --max-num-seqs 2 --max-num-batched-tokens 6144 --enable-prefix-caching --block-size 1536 \
  --gpu-memory-utilization .6 --limit-mm-per-prompt '{"image":0,"video":0}' \
  --trust-remote-code --enforce-eager --additional-config '{"enable_fused_mc2":2}'
~~~

**构造请求并验收。** 在同节点第二个终端，从本文提取附录中的探针。等 /health 返回 200，在服务空闲时顺序执行，避免其他请求污染累计计数器。脚本每轮生成新的随机前缀，预热请求在目标边界多加一个 token，以便完整 cache block 可供后续请求复用。每个正式样本长 6144 tokens，max_tokens=1。

~~~bash
cd /work
sed -n '/^<!-- probe -->$/,/^<!-- end-probe -->$/p' 950dt-kimi-glm.md | sed '1,2d;$d' | sed '$d' > prefix_probe.py
curl -fsS http://127.0.0.1:29131/health
python prefix_probe.py --api http://127.0.0.1:29131 --metrics http://127.0.0.1:29131/metrics \
  --prime-boundaries | tee prefix.jsonl
~~~

| 正式请求 | 与已缓存前缀共享的完整块 | 实测 Δhits / Δqueries |
|---|---:|---:|
| cold | 0 | 0 / 6144 |
| half | 2 | 3072 / 6144 |
| three_quarters | 3 | 4608 / 6144 |

从该请求前后的 prefix_cache_hits_total 和 prefix_cache_queries_total 差值计算 token 命中率。带 prime 的记录只用于填充缓存。elapsed_ms 覆盖本机 HTTP 往返及首 token；算子时间需单独采集。命中偏低时先检查实际 block size、是否在同一个 P 副本上查询、缓存是否被逐出。已有单独 decode 冒烟使用 DecodeBenchConnector 模拟来自 P 的 KV；真正联通 P/D 要使用第 2 节的 MooncakeConnectorV2。

## 4. GLM-5.3 真实权重端到端，单机八卡

准备 GLM-5.3 的 W4A4C8 MXFP4 checkpoint，并将实际目录设置为 GLM_MODEL。它与之前单算子 bench 的 W4A8 量化口径不同。此处采用 DP1/TP8、开启 EP，prefill 和 decode 在同一引擎完成。保留默认 thinking。索引自检可在启动前发现漏传的分片。

~~~bash
export GLM_MODEL=/models/GLM-5.3-w4a4c8-mxfp4
python - <<'PY'
import json, os
from pathlib import Path
p=Path(os.environ['GLM_MODEL'])
files=set(json.loads((p/'model.safetensors.index.json').read_text())['weight_map'].values())
missing=sorted(f for f in files if not (p/f).is_file())
assert files and not missing, missing
print(len(files), 'indexed shards present')
PY
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_BUFFSIZE=400
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1

export VLLM_USE_V2_MODEL_RUNNER=1

vllm serve "$GLM_MODEL" \
  --host 0.0.0.0 \
  --port 8000 \
  --api-server-count 1 \
  --data-parallel-size 1 \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --max-model-len 135000 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 20 \
  --served-model-name glm \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching \
  --trust-remote-code \
  --quantization ascend \
  --enable-auto-tool-choice \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --additional-config '{"enable_flashcomm1": true, "enable_cpu_binding": true, "multistream_overlap_shared_expert": true}'
~~~

## 5. 从服务节点验证文本请求

Kimi 将 API 指向 proxy，MODEL 设为 kimi-k3.1-pro；GLM 指向单机服务，MODEL 设为 glm。

~~~bash
API=http://127.0.0.1:8000
export MODEL=glm
# Kimi 使用 export MODEL=kimi-k3.1-pro
python - <<'PY' > request.json
import json, os
print(json.dumps(dict(model=os.environ['MODEL'], messages=[dict(role='user', content='请计算 17 加 25，最后给出结果。')], temperature=0, max_tokens=256)))
PY
curl -fsS "$API/v1/chat/completions" -H 'Content-Type: application/json' \
  --data-binary @request.json -o response.json &&
python - <<'PY'
import json
r=json.load(open('response.json'))
c=r['choices'][0]
print(r.get('model'), c['finish_reason'], r.get('usage'), c['message'])
assert c['message'].get('content'), '未获得最终文本；检查 finish_reason 和推理 token 预算'
PY
~~~

检查最终文本包含正确结果 42，usage 中有输入和输出 token。Kimi 同时核对 P0 收到 prefill、某个 D 节点接收对应 KV 并生成后续 tokens。若 GLM 在 length 处截断且只有 reasoning，增加短请求的输出预算再验收。短请求通过后，再单独记录指定输入长度、输出长度、并发和缓存状态下的 TTFT、TPOT 与吞吐。

## 附录：可提取的 950DT 启动模板和探针

P/D 参数取自 vLLM-Ascend 的 Kimi K3.1 Pro 基础 4P4D 模板。主模型默认挂载在 /models 下；启动前替换各机器的占位项。探针使用 Python 标准库。

<!-- template-prefill -->
```bash
#!/usr/bin/env bash
set -e

API_PORT="<PREFILL_API_PORT>"
NODE_RANK="<PREFILL_NODE_RANK>"
MASTER_ADDR="<PREFILL_MASTER_IP>"
MASTER_PORT="<PREFILL_MASTER_PORT>"

unset ftp_proxy FTP_PROXY
unset https_proxy HTTPS_PROXY
unset http_proxy HTTP_PROXY

nic_name="<PREFILL_NIC_NAME>"
local_ip="<PREFILL_LOCAL_IP>"
KV_PORT="<PREFILL_KV_PORT>"
ENGINE_ID="<PREFILL_ENGINE_ID>"
DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"

headless_args=()
if (( NODE_RANK > 0 )); then
    headless_args=(--headless)
fi

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_IF_IP="$local_ip"
export VLLM_HOST_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=2040
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_BUFFSIZE=2000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1

SPECULATIVE_CONFIG="$(
  printf \
  '{"method":"dspark","model":"%s","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
  "$DRAFT_MODEL_PATH"
)"

export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_PP_LAYER_PARTITION=24,24,24,21

vllm serve "/models/Kimi-K3.1-Pro-w4a8-mxfp" \
    --host 0.0.0.0 \
    --port "$API_PORT" \
    --data-parallel-size "1" \
    --tensor-parallel-size "1" \
    --prefill-context-parallel-size 8 \
    --nnodes 4 \
    --node-rank "$NODE_RANK" \
    --master-addr "$MASTER_ADDR" \
    --master-port "$MASTER_PORT" \
    --pipeline-parallel-size 4 \
    "${headless_args[@]}" \
    --block-size 1536 \
    --cp-kv-cache-interleave-size 1536 \
    --served-model-name kimi-k3.1-pro \
    --allowed-local-media-path / \
    --trust-remote-code \
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
    --enable-expert-parallel \
    --max-num-seqs 64 \
    --max-model-len 140000 \
    --max-num-batched-tokens 16384 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --kv-cache-dtype fp8 \
    --quantization ascend \
    --attention_config.indexer_kv_dtype fp8 \
    --tokenizer-mode kimi_k3 \
    --mm-processor-cache-gb 0 \
    --mm-encoder-tp-mode data \
    --enforce-eager \
    --additional-config '{"enable_mlapo":false,"enable_flashcomm1":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":0,"enable_force_eplb":false}' \
    --profiler-config '{"profiler":"torch","torch_profiler_dir":"<PROFILER_OUTPUT_DIR>","torch_profiler_with_stack":false}' \
    --kv-transfer-config '{
  "kv_connector": "MooncakeConnectorV2",
  "kv_role": "kv_producer",
  "kv_port": "'"$KV_PORT"'",
  "engine_id": "'"$ENGINE_ID"'",
  "kv_connector_extra_config": {
    "prefill": {
      "pp_size": 4,
      "pcp_size": 8,
      "dp_size": 1,
      "tp_size": 1
    },
    "decode": {
      "dp_size": 4,
      "tp_size": 8
    }
  }
}' \
    --speculative-config "$SPECULATIVE_CONFIG"
```

<!-- template-decode -->
```bash
#!/usr/bin/env bash
set -e

unset ftp_proxy FTP_PROXY
unset https_proxy HTTPS_PROXY
unset http_proxy HTTP_PROXY

nic_name="<DECODE_NIC_NAME>"
local_ip="<DECODE_LOCAL_IP>"
KV_PORT="<DECODE_KV_PORT>"
ENGINE_ID="<DECODE_ENGINE_ID>"
DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"

export ASCEND_RT_VISIBLE_DEVICES="$1"
export HCCL_IF_IP="$local_ip"
export VLLM_HOST_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=2040
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_BUFFSIZE=800
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1

SPECULATIVE_CONFIG="$(
  printf \
  '{"method":"dspark","model":"%s","num_speculative_tokens":3,"draft_tensor_parallel_size":8,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
  "$DRAFT_MODEL_PATH"
)"

export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
export VLLM_USE_V2_MODEL_RUNNER=1

vllm serve "/models/Kimi-K3.1-Pro-w4a8-mxfp" \
    --host 0.0.0.0 \
    --port "$2" \
    --data-parallel-size "$3" \
    --data-parallel-rank "$4" \
    --data-parallel-address "$5" \
    --data-parallel-rpc-port "$6" \
    --tensor-parallel-size "$7" \
    --decode-context-parallel-size 8 \
    --block-size 1536 \
    --cp-kv-cache-interleave-size 1536 \
    --served-model-name kimi-k3.1-pro \
    --allowed-local-media-path / \
    --trust-remote-code \
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
    --enable-expert-parallel \
    --max-num-seqs 64 \
    --max-model-len 140000 \
    --max-num-batched-tokens 768 \
    --gpu-memory-utilization 0.92 \
    --enable-prefix-caching \
    --kv-cache-dtype fp8 \
    --quantization ascend \
    --attention_config.indexer_kv_dtype fp8 \
    --tokenizer-mode kimi_k3 \
    --mm-processor-cache-gb 0 \
    --mm-encoder-tp-mode data \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --additional-config '{"enable_mlapo":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
    --profiler-config '{"profiler":"torch","torch_profiler_dir":"<PROFILER_OUTPUT_DIR>","torch_profiler_with_stack":false}' \
    --kv-transfer-config '{
  "kv_connector": "MooncakeConnectorV2",
  "kv_role": "kv_consumer",
  "kv_port": "'"$KV_PORT"'",
  "engine_id": "'"$ENGINE_ID"'",
  "kv_connector_extra_config": {
    "prefill": {
      "pp_size": 4,
      "pcp_size": 8,
      "dp_size": 1,
      "tp_size": 1
    },
    "decode": {
      "dp_size": 4,
      "tp_size": 8
    }
  }
}' \
    --speculative-config "$SPECULATIVE_CONFIG"
```

<!-- probe -->
```python
"""Probe prefix reuse on an idle, single-prefill-replica vLLM endpoint."""
import argparse
import json
import random
import re
import secrets
import time
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--api", help="API or proxy base URL, without /v1")
parser.add_argument("--metrics", help="Prefill worker's full /metrics URL")
parser.add_argument("--model", default="kimi-k3.1-pro")
parser.add_argument("--block-size", type=int, default=1536)
parser.add_argument("--prime-boundaries", action="store_true", help="Prime the exact reusable block boundary before each warm measurement")
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()
if args.block_size < 1 or (not args.dry_run and not args.api):
    parser.error("provide a positive block size and either --api or --dry-run")
rng = random.Random(secrets.randbits(128))
length = args.block_size * 4
seed = [rng.randrange(1000, 30000) for _ in range(length)]


def counters():
    totals = {}
    if args.metrics:
        with urllib.request.urlopen(args.metrics, timeout=20) as response:
            for line in response.read().decode().splitlines():
                match = re.fullmatch(
                    r'vllm:((?:external_)?prefix_cache_(?:queries|hits))_total'
                    r'(?:\{[^}]*\})?\s+(\S+)', line)
                if match:
                    name, value = match.groups()
                    totals[name] = totals.get(name, 0) + float(value)
    return totals


cases = [("seed", 0), ("cold", 0), ("half", 2), ("three_quarters", 3)]
if args.prime_boundaries:
    cases = [("cold", 0), ("prime_half", 2), ("half", 2), ("prime_three_quarters", 3), ("three_quarters", 3)]
for label, blocks in cases:
    keep = blocks * args.block_size
    # Disjoint token ranges force divergence at the first suffix token.
    start = {"seed": 1000, "cold": 30000, "half": 35000, "three_quarters": 40000}.get(label, 45000)
    prompt = seed if label == "seed" else seed[:keep] + [
        rng.randrange(start, start + 5000) for _ in range(length - keep)]
    if label.startswith("prime_"):
        prompt = seed[:keep] + [50000]
    result = dict(case=label, prompt_tokens=len(prompt), shared_with_seed=keep)
    if not args.dry_run:
        before = counters()
        body = dict(model=args.model, prompt=prompt, max_tokens=1, temperature=0, return_token_ids=True)
        request = urllib.request.Request(args.api.rstrip("/") + "/v1/completions",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=600) as response:
            result["usage"] = json.load(response)["usage"]
        result["elapsed_ms"] = round(1000 * (time.perf_counter() - started), 2)
        after = counters()
        if args.metrics:
            result["counter_delta"] = {k: v - before[k] for k, v in after.items() if k in before}
    print(json.dumps(result), flush=True)
```
<!-- end-probe -->
