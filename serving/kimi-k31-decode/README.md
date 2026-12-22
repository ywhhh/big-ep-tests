# Kimi K3.1 Pro · 950DT 64 卡 Decode 测试

这套流程复现 **4 台 × 16 卡 Ascend 950DT** 上的 Decode 压测，比较同一服务读带宽不限速和 2,000 GB/s 两档，再把每卡可用 HBM 从 144 GiB 压到 72 GiB 重测。包含部署参数、运行时适配、单轮客户端、四机协调、显存采样、恢复校验和历史结果。

[六组实测与复算](results/README.md) · [运行环境及补丁](runtime/README.md) · [服务参数和显存插桩](service/README.md) · [HBM 读带宽工具](../../bandwidth/README.md)

| 配置 | 并发 / 单卡 BS | 不限速 → 2T 的 TPOT | 集群稳态输出 token/s |
|---|---|---|---|
| 144 GiB | 256 / 4 | 22.95 → 24.68 ms | 11,426 → 10,598 |
| 144 GiB | 512 / 8 | 31.24 → 32.93 ms | 16,920 → 16,064 |
| 模拟 72 GiB | 256 / 4 | 22.94 → 24.73 ms | 11,437 → 10,623 |

固定并发 256，原容量不限速到模拟半容量加 2T，TPOT 增加 7.8%，吞吐下降 7.0%。半容量测试的整段采样峰值为 69.88 GiB。原配置 BS8 单卡权重和活跃 KV 合计已约 75.48 GiB，半容量只实测 BS4。换并发比较还会引入批量变化的影响。

## 1. 负载和计时边界

- 全层 W4A8 MXFP 主模型和 DSpark 均用 dummy 权重。按 [vLLM Ascend PR #21624](https://github.com/vllm-project/vllm-ascend/pull/21624) 的 localTP 思路移植到固定镜像。DP64、EP64，基础 TP1，指定模块按机内 8 卡分片。启用强均、V2 Runner、全图 Decode、FP8 KV。
- DSpark 提出 3 个候选，使用 synthetic 接受长度 **2.7 = 1 个基础 token + 平均 1.7 个候选**。该值已体现在服务输出中。TPOT 不再除以 2.7。
- 每条请求输入 131,072 个伪随机 token ID。DecodeBenchConnector 在设备本地模拟其中 131,071 个 token 的 KV，计算最后一个输入位置。固定输出 1,024 个 token。实验不覆盖真实 Prefill、跨机 KV 传输、真实接受率和生成质量。
- 一个客户端同时连接全部 64 个 DP 端点，按请求编号对 64 取余分发。流式请求发往 `/v1/completions`，temperature 为 0，忽略 EOS。按每次 SSE 里累计输出数的增量计数。
- 每个请求的 TPOT 为末个有效输出到达时间减首个有效输出到达时间，再除以 1,023。每轮先求请求均值，再对 4 轮等权平均。稳态吞吐统计所有请求首末输出区间的交集，严格排除两侧边界。单卡吞吐为集群稳态吞吐除以 64。
- 两种容量分别启动服务。144 GiB 使用每卡 8 路、KV 预算 33 GiB、图上限 32。72 GiB 在每个 Worker 载模前持有 72 GiB 的设备张量，使用 4 路、17 GiB、图上限 16，并改为 API 进程启动前绑卡。容量模拟保留原硬件和物理通道。

## 2. 无卡检查

从仓库根目录进入本目录。以下命令只需要 Python 3.10+ 标准库和本机回环网络。协调器自测用模拟响应覆盖部分限速失败后恢复的路径，不调用真实设备命令。

```bash
cd serving/kimi-k31-decode
python3 -B service/selftest.py
python3 -B bench_selftest.py
python3 -B workflow_selftest.py
python3 -B summarize.py
```

最后一条命令会用逐轮结果复算并校对 6 组历史均值。仓库包含匿名化 CSV 和计时样例，完整的服务日志、全部 SSE 事件、权重、容器镜像和本地机器配置不随代码分发。

## 3. 准备四机和镜像

使用四台独占的 16 卡 144 GiB 950DT，确认驱动、互联、主机网络和时间同步可用。四机需要共享同一个读写目录，使用相同 UID，目录支持文件锁和跨机文件可见性。控制客户端可在首机另开终端。宿主需要 Python 3.10+、Git、iproute2、Apptainer、npu-smi 和访问本次进程及设备的权限。服务只应绑定隔离的测试网络，不对公网暴露端口。

实测镜像环境为 AArch64、CANN 9.3.0.P257、vLLM 0.34.0、vLLM Ascend `0.1.dev1+g7dcdb690c`，含 A5 原生算子。需要自行准备匹配的 Apptainer 镜像或 SquashFS。其他镜像须重新对齐插件补丁、原生算子和 CLI。仓库内的 `cann93.env` 为容器搜索路径示例，安装布局不同可通过 `IMAGE_ENV` 指向配套文件。

先在各机设置以下环境变量，替换示例地址和路径。NODES 顺序全局一致，NODE_RANK 和 IFACE 按本机填写。不要将真实环境配置提交到仓库。

```bash
export WORK=/shared/bench/kimi-k31
export IMAGE=/shared/images/vllm-ascend-a5.sqfs
export NODES=192.0.2.11,192.0.2.12,192.0.2.13,192.0.2.14
export NODE_RANK=0                  # 四台机器依次为 0、1、2、3
export IFACE=eth0
umask 077
mkdir -p "$WORK/tmp" "$WORK/cache"
export TMPDIR="$WORK/tmp" XDG_CACHE_HOME="$WORK/cache"
export APPTAINER_TMPDIR="$WORK/tmp" APPTAINER_CACHEDIR="$WORK/cache/apptainer"
ulimit -n 32768
```

在一台机器上按 [运行环境准备](runtime/README.md) 提取插件、运行 `runtime/prepare.py` 并校验主模型和 draft 元数据。原始镜像有多份 NumPy / SciPy 文件叠加，复现该镜像时再执行一次以下命令。已有一致依赖可跳过。

```bash
apptainer exec --cleanenv --contain --env-file "$PWD/cann93.env" \
  --bind "$WORK:/work" --bind "$PWD:/kit:ro" "$IMAGE" \
  python3 -B /kit/runtime/vendor_from_image.py --work /work
```

在四台机器上分别核对导入、服务参数及端口。HTTP 使用 28640–28655，主管端口 28660，DP RPC 使用 28672。

```bash
CPU_ONLY=1 bash container.sh "$WORK/check-$NODE_RANK" python3 -B - < runtime/verify.py
python3 -B service/serve.py --nodes "$NODES" --node-rank "$NODE_RANK" \
  --iface "$IFACE" --capacity 144 --dry-run
npu-smi info
```

## 4. 带宽校准

只需不限速跑分时跳过本节，在下一节的 `init` 命令加 `--baseline-only`，此时不会修改 QoS。双档对照需要先在匹配驱动的机器上编译仓库的带宽工具。共享构建目录时编译一次即可。

```bash
make -C ../../bandwidth
export BWLIMIT="$PWD/../../bandwidth/bwlimit"
"$BWLIMIT" show --devices 0-15 --target 9
"$BWLIMIT" apply --devices 0-15 --target 9 --name AIV_INS_QOS --limit 2000 --dry-run
```

校准会**实际修改该机全部 16 卡的读带宽 QoS**。确认全部卡空闲、基线不限速、设备映射适用后，在每台机器各执行一次。每次复跑使用新的运行名。脚本对 256 MiB FP16 张量反复求和，依次测基线及限速档，结束时从快照恢复并比对回读。

```bash
python3 -B node.py calibrate --run cal01 --rank "$NODE_RANK"
```

四机均结束后，在控制端运行以下命令，检查恢复状态并生成 64 行校准结果。

```bash
python3 -B calibration.py "$WORK/runs/cal01"
```

每机结果在 `$WORK/runs/cal01/nodeN/qos-probe-{base,limited}.json`。检查 64 卡数据是否齐全、限速是否生效、`qos/before` 和 `qos/after` 是否一致，再进行主测。历史纯读中位数约 3,178 → 1,905 GB/s。测试显式指定 target 9、hardlimit 1、fuse-mode 2、十进制 2,000 GB/s。它只约束映射到对应流量类的读请求，不能按全部 HBM 读写物理减半理解。master 10/12 回读若报 ret=17，脚本会记录缺口，应逐卡检查实测带宽，不能据此宣称 AIC 独立限速已验证。

## 5. 正式测试

**先初始化一次。** 在控制终端执行，运行名只用字母、数字、下划线和短横线，禁止覆盖历史目录。

```bash
export RUN=full01
python3 -B sweep.py init --run "$RUN" --capacity 144
python3 -B sweep.py plan --run "$RUN"
```

**再启动四台服务。** 四台各执行下列命令，设置相同的 RUN 并保持前台运行。启动器检查网络地址、卡数及空闲状态，每机使用独立的输出目录。观察 `$WORK/runs/$RUN/nodeN/engine.log`。

```bash
export RUN=full01
python3 -B node.py serve --rank "$NODE_RANK" --run "$RUN"
```

**最后从控制终端执行一次。** 客户端等待四机启动，轮询全部 64 个健康端点。默认每机保护超时 7,200 秒，可在启动节点时用 `--timeout` 指定秒数。

```bash
python3 -B sweep.py run --run "$RUN"
```

客户端先做一次并发 64、128K 输入、64 输出、seed 601 的冒烟测试。正式测试默认先不限速再限速，四机读回确认后才进入下一档。每种并发独立预热一次，再跑四轮。各轮使用 `1024 + 100 × 并发 + 轮号`，两档配对种子一致。相邻轮次之间暂停 3 秒。144 GiB 恢复后还在原引擎上回测两种并发各一轮。冒烟、预热和回测均不计入正式结果。

确认四个节点都退出、出现 `closed` 且恢复校验通过后，进行模拟半容量测试。换一组运行名，重新启动服务。在控制端、四台服务端、控制端依次执行下列三段。

```bash
# 控制端
python3 -B sweep.py init --run half01 --capacity 72

# 各节点独立前台运行
python3 -B node.py serve --rank "$NODE_RANK" --run half01

# 控制端
python3 -B sweep.py run --run half01
```

## 6. 结果和恢复

每次测试由控制端自动写入 `$WORK/runs/<运行名>/results.csv` 和 `hbm_by_rank.csv`。前者从每轮 SSE、请求和服务端计数重算，后者包含权重加载增量、KV 预分配、按请求数统计的活跃设备页及整段采样峰值。HBM 由宿主约每 4–5 秒采样一次，可能漏掉瞬时峰值。历史结果的详细口径见 [results](results/README.md)。

```bash
python3 -B summarize.py --runs "$WORK/runs/full01" "$WORK/runs/half01" \
  --out "$WORK/comparison.csv"
python3 -B hbm.py "$WORK/runs/half01"
```

核对 24 轮、8,192 条正式请求、8,388,608 个输出 token。每条输入由模拟 KV 提供 131,071 个位置，剩余 1 个本地计算。各轮不得有抢占、错误完成或 KV 缓存意外复用。每个请求的首末时间戳可从 `measure/<轮次>/requests.csv` 查阅，增量事件在 `events.csv.gz`，服务端计数在 `metrics/`。

中途退出时，协调器会创建停止文件，各节点尝试恢复本机带宽并停止本次服务。若客户端失联，可在任一能看到共享目录的终端执行下列命令。

```bash
python3 -B sweep.py stop --run full01
```

断电、强杀或恢复报错后不能假定限速已解除。保留整个运行目录，确认相关节点启动器已退出。在**原节点**用对应运行名和原序号恢复，再逐机核对 16 卡。无带宽操作的基线测试无需执行恢复命令。

```bash
python3 -B node.py restore --run full01 --rank "$NODE_RANK"
cmp "$WORK/runs/full01/node$NODE_RANK/qos/before" "$WORK/runs/full01/node$NODE_RANK/qos/after"
npu-smi info
```

不要跨机器套用快照或强行覆盖其他任务的配置。若未生成 `closed` 标记，需检查设备进程、恢复日志和残留的 `qos/state/dev*.state`。
