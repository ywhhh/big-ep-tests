# 在 Quay CANN 9.3.0-beta.1 上测 GLM-5.3 和 Kimi K3.1 Pro 的 MegaMoE

本指南适用于 aarch64、单机同一 scale-up 域的 Ascend 950DT、Python 3.12.16 和 PyTorch/torch_npu 2.13.0。测试在设备上生成路由和权重，直接回放 W4A8 路由专家算子，无需下载模型或启动 vLLM。beta.1 配方已通过双卡小形状验收。下列两个目标形状的 EP8 记录来自 [PyTorch 2.10 环境](../208_ep8.jsonl)，beta.1 + 2.13 组合仍需现场验证。

## 1. 准备隔离环境

已有 06 验收容器时，保留其可写层中的 /work 并下载[源码与 bench.py](megamoe-beta1-src.tar.gz)。如果只有 Quay 基础镜像，从[双卡复现配方](megamoe.md)第 2 至 5 节开始。断网前备齐固定 digest 的 arm64 开发镜像、配方和完整 inputs 目录（含源码子模块、18 个 RPM、31 个 wheel）。用目标机的驱动、UB 设备和 HCCL 拓扑。记录实际卡号、空闲 HBM 和域。

06 的 start.sh 只映射两卡，test.sh 也明确断言设备数等于 2。先在双卡容器完成该验收。要跑 EP8，可在同一宿主机保留双卡验收的构建环境，另起八卡容器。先停止验收容器释放设备，将其可写层保存为本机镜像，再由启动脚本显式映射八卡。以下命令假定沿用了配方的 MM_ROOT、MM_CONTAINER，挂载源 inputs 和 recipe 均保留。先在宿主机用 npu-smi info 核实示例中的 0 至 7 均可用且同域。

```bash
set -e
docker stop "$MM_CONTAINER"
docker commit "$MM_CONTAINER" local/megamoe-beta1:built
python3 - "$MM_ROOT/recipe/start.sh" "$MM_ROOT/start-eight.sh" <<'PY'
from pathlib import Path
import sys
src, dst = map(Path, sys.argv[1:])
s = src.read_text()
for old, new in [
    ('image=sha256:519c8361df55c4bcc4505b833a37f23f4b3680bd331e43f6629e97323644d4d2', 'image=local/megamoe-beta1:built'),
    ('[[ ${1:-} =~ ^[0-9]+$ && ${2:-} =~ ^[0-9]+$ && $1 != "$2" ]]', '[[ $# == 8 ]]\n[[ $(printf "%s\\n" "$@" | sort -u | wc -l) == 8 ]]\nfor id in "$@"; do [[ $id =~ ^[0-9]+$ ]]; done'),
    ('for f in "/dev/davinci$1" "/dev/davinci$2" /dev/davinci_manager; do', 'for f in "${@/#/\/dev\/davinci}" /dev/davinci_manager; do')
]:
    assert s.count(old) == 1, old
    s = s.replace(old, new)
dst.write_text(s)
PY
export MM_CONTAINER=megamoe-beta1-eight
bash "$MM_ROOT/start-eight.sh" 0 1 2 3 4 5 6 7
```

## 2. 在目标 Python 环境重编一次

从本指南所在目录执行。源码归档包含支持 SiTU 的 DeepGEMM-Ascend 构建源码、第三方头文件和 bench.py。现有 EP8 离线包的预编译扩展面向 torch 2.10。用下面的独立目录编译，可以让两种模型共用 2.13 扩展并保留原验收环境。

```bash
echo 'b0ea802fae88a1672c245975715ab38153208e8f4f3374a1a8a13e5cc48b2b3b  megamoe-beta1-src.tar.gz' | sha256sum -c -
docker cp megamoe-beta1-src.tar.gz "$MM_CONTAINER":/tmp/
docker exec "$MM_CONTAINER" bash -ec '
  source /recipe/env.sh
  mkdir -p /work/model-megamoe
  cd /work/model-megamoe
  tar xzf /tmp/megamoe-beta1-src.tar.gz
  cd dg
  sed -i "/^#include <cstdint>/a #include <type_traits>" deep_gemm/include/deep_gemm/common.hpp
  DG_USE_LOCAL_VERSION=0 python setup.py build_ext --inplace
  python -c "import torch, torch_npu, deep_gemm; print(torch.__version__, torch_npu.__version__, deep_gemm.__file__, torch.npu.device_count())"
'
```

检查打印的模块路径位于 /work/model-megamoe/dg 内，EP8 应看到 8 卡。若只验证 GLM 的 SwiGLU 形状，可沿用 06 的原测试入口，将 hidden、intermediate-hidden、num-experts、num-topk 分别设为 6144、2048、256、8。06 的原命令含 --skip-prof，仅用于检查正确性。

## 3. 在同一口径下测两个模型

```bash
docker exec "$MM_CONTAINER" bash -ec '
  source /recipe/env.sh
  cd /work/model-megamoe
  export PYTHONPATH="$PWD/dg"
  export GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 HCCL_OP_EXPANSION_MODE=CCU_SCHED
  for model in glm kimi; do
    python -m torch.distributed.run --standalone --nproc-per-node=8 bench.py "$model" --tokens 4 8 16 32
  done
' > ep8.log 2>&1
grep '^{' ep8.log
```

| bench 参数 | 路由输入宽度 | 中间维 | 路由专家 | Top-K | 激活 |
|---|---:|---:|---:|---:|---|
| glm | 6144 | 2048 | 256 | 8 | SwiGLU |
| kimi | 3584 | 3072 | 896 | 16 | SiTU，β=4，linear β=25 |

每条记录对应一个模型和一个每 rank token 数。两次命令均正常退出且共输出 8 条 PASS 后，读取 median_us。它取每轮最慢 rank 的平均设备回放时间，再取五轮中位数。PASS 检查各 rank 输出有限且非全零。计时范围只含路由专家，排除输入准备、共享专家及 Kimi 的两侧投影。Kimi EP8 每卡有 112 个路由专家，初始化权重变换有额外显存峰值。

本配方验证范围为单机同域。跨机 EP16/32/64 需要对应的通信实现和多节点启动配置，先验证目标拓扑上的对称缓冲区和融合算子回放。
