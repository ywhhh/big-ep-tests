# Kimi K3.1 Pro · 单节点服务

四台 16 卡 950DT 各启动一个服务主管进程。每台提供 16 个端点，全局 DP64、EP64，基础 TP、PP、DCP、PCP 均为 1。QKV 输入投影、Gate 投影、输出投影、MLP、Embedding、LM Head 和共享专家使用 localTP8。每个 8 卡组都在单台机器内。

## 生成计划和端点

四台机器的 `NODES` 都按同一顺序列出四个 IPv4 地址，以逗号分隔。每台机器的 `NODE_RANK` 依次为 0、1、2、3。每机独立填写能与其余节点互通的网卡名 `IFACE`。以下命令仅需 Python 标准库，不访问 NPU。

```bash
python3 -B service/serve.py --nodes "$NODES" --node-rank "$NODE_RANK" \
  --iface "$IFACE" --capacity 144 --dry-run
python3 -B service/serve.py --nodes "$NODES" --endpoints
python3 -B service/selftest.py
```

每台机器按端口 28640–28655 输出端点，端点行号从 0 起等于全局 DP Rank。主管端口为 28660，DP RPC 端口为 28672，DP 地址为首节点。集群通信还需支持设备互联和框架的动态端口。仅在隔离的测试网络监听，端点未启用鉴权。

## 在已准备的容器内运行

先按上层说明准备并挂载配置、修改后的 vLLM 代码及插件。镜像需有可用的 CANN、vLLM CLI、Ascend 原生算子和对应驱动。每台独占 16 卡，节点和轮次使用各自的可写 `/out` 目录。下面是外部启动器调用的容器内入口。使用上层启动器时无需重复执行。

```bash
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model,ascend_model_loader,ascend_service_profiling
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export HOME=/out/home TMPDIR=/out/tmp XDG_CACHE_HOME=/out/cache ASCEND_PROCESS_LOG_PATH=/out/log
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$ASCEND_PROCESS_LOG_PATH"
exec python3 -B /bench/service/serve.py --nodes "$NODES" --node-rank "$NODE_RANK" \
  --iface "$IFACE" --capacity "$CAPACITY"
```

每个容量档四机使用相同的 `CAPACITY`，同时启动。服务进程在前台运行，等待全部 64 个端点健康后再测。切换带宽时保留引擎，切换容量时停止整组引擎并重新启动。停止后检查本轮进程退出、HBM 释放、带宽策略恢复。

| CAPACITY（GiB） | 对应历史运行 | 每卡最大请求 | KV 预算 | 最大图验证位置 | 每卡预占 |
|---|---|---:|---:|---:|---:|
| 144 | ep03 | 8 | 33 GiB | 32 | 0 |
| 72 | ep04 | 4 | 17 GiB | 16 | 72 GiB |

- 两档均运行在 144 GiB 实卡。72 档在 `load_model` 前持有 72 个 1 GiB 张量，保持到 worker 退出，并在 API 子进程导入框架前绑定单卡。不要在物理 72 GiB 卡上使用此模拟。
- `/bench/conf/target`、`/bench/conf/draft` 必须来自已审阅的可信来源。该启动配置启用 `trust_remote_code`，采用假权重、强均路由、FP8 KV、3 个 DSpark 候选和包括基础 token 的合成接受长度 2.7。
- `serve.py` 在拉起 vLLM 时将本目录、`/bench/runtime/vendor`、`/bench/runtime/vllm-0.34.0`、`/vllm-workspace/vllm-ascend` 置于 Python 搜索路径前端，保留原 CANN 环境。
- `kv_bench_layout.py` 仅匹配当前 dummy 模型与连接器组合。它把调度器块号换算为内核张量行，按实际步幅处理多分量、FP8 和带填充的页。真实 Prefill 计算、跨机 KV 搬运和模型输出质量均不在测试范围。

## 逐卡核验

`/out/launch.json` 保存本机启动环境和参数。每台应有 16 个不同 Rank 的 `memory-*.jsonl`。其中 `load_model_exit` 与 `load_model_enter` 的分配差反映模型加载增量，`initialize_from_config_exit` 记录 KV 池容量和块大小。`kv-peak-*.jsonl` 按本卡运行中请求数记录块占用新高，需按目标 BS 取样。缓存池已占页可能包含暂时保留的页，复算活跃页应核对 `groups` 中设备侧的去重计数。

72 档还应有 16 个 `hold-*.json`。预占量、分配器增量都应是 72 × 2³⁰ 字节，设备空闲量下降至少 71.875 GiB。宿主机采样峰值需减去同卡预占量。采样间隔内的短暂峰值可能遗漏，不能以采样结果保证生产余量。
