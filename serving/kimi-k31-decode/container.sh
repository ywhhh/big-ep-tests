#!/usr/bin/env bash
# Called by node.py. Arguments are passed as an argv array without shell expansion.
set -euo pipefail
umask 077
ulimit -c 0
HERE=$(cd "$(dirname "$0")" && pwd)
O=${1:?node output directory}
shift
: "${WORK:?absolute shared work directory}" "${IMAGE:?Apptainer image path}"
mkdir -p "$O"/{tmp/inside,home,work,cache,apptainer,log}
export TMPDIR=$O/tmp HOME=$O/home XDG_CACHE_HOME=$O/cache APPTAINER_TMPDIR=$O/tmp APPTAINER_CACHEDIR=$O/apptainer
args=(--bind "$O/tmp/inside:/tmp" --bind "$HERE:/bench:ro" --bind "$O:/out"
      --bind "$WORK/conf:/bench/conf:ro" --bind "$WORK/runtime:/bench/runtime:ro"
      --bind "$WORK/src/ported/vllm_ascend:/vllm-workspace/vllm-ascend/vllm_ascend:ro")
for p in /var/log/hinic/hiudma3/udma_version /dev/davinci{0..15} /dev/davinci_manager /dev/hisi_hdc /dev/hisi_soc_cache_mgmt /dev/ubcore /dev/uburma /dev/ubagg /dev/ummu /dev/infiniband /usr/local/Ascend/driver /usr/local/dcmi /usr/local/sbin/npu-smi /etc/ascend_install.info /etc/hdcBasic.cfg /etc/hccn.conf /etc/hccl_rootinfo.json /etc/cloud/topo /etc/libibverbs.d /usr/lib64/libibverbs /usr/lib64/liburma.so.0.0.3 /usr/lib64/liburma_common.so.0.0.1 /usr/lib64/urma; do
 if [[ ${CPU_ONLY:-0} == 1 && $p == /dev/* ]]; then continue; fi
 if [[ -e $p ]]; then args+=(--bind "$p:$p:ro"); fi
done
exec apptainer --quiet exec --cleanenv --contain --workdir "$O/work" --pwd /out \
  --env-file "${IMAGE_ENV:-$HERE/cann93.env}" --env ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  --env PYTHONDONTWRITEBYTECODE=1 --env ASCEND_PROCESS_LOG_PATH=/out/log \
  --env HF_HUB_OFFLINE=1 --env HF_HOME=/out/cache/hf --env TORCH_HOME=/out/cache/torch \
  --env XDG_CACHE_HOME=/out/cache --env VLLM_NO_USAGE_STATS=1 --env OMP_NUM_THREADS=4 \
  "${args[@]}" --scratch /var/log/hiudma3 --scratch /var/log/hiroce5 "$IMAGE" \
  /bin/bash -c '
    export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python HOME=/out/home TMPDIR=/tmp
    export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model,ascend_model_loader,ascend_service_profiling
    export PYTHONPATH=/bench/service:/bench/runtime/vendor:/bench/runtime/vllm-0.34.0:/vllm-workspace/vllm-ascend:${PYTHONPATH:-}
    exec "$@"
  ' kimi "$@"
