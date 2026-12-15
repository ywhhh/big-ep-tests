# 隔离机部署 DeepInfer MegaMoE 单机双卡测试环境

适用范围为 Linux aarch64、Ascend 950DT、同一 scale-up 域内的两张空闲卡。目标机直接使用 Quay CANN 9.3.0-beta.1 开发镜像，在一个可重复启动的容器内构建。测试使用随机生成的输入和权重，覆盖 DeepInfer vendor 的融合 MegaMoE 算子。PC16 的物理卡 8、9 已通过 BF16 SYRK、双进程 HCCL 求和及 MegaMoE 数值正确性测试。完整模型推理、跨机通信和性能指标超出本次验收范围。

本文是唯一需要带入目标机的文件。下载地址、校验和、完整补丁和运行代码都在附录。可以传入本文，也可以直接在目标机粘贴附录中的 Bash 代码。目标机全程只访问公网和自己的本地磁盘。

## 1. 先核算部署窗口

| 目标机已有资源 | 仍需准备 | 时间估算 |
|---|---|---|
| 已缓存下文指定的基础镜像 | 18 个 RPM、31 个 wheel，合计约 537 MiB，另有浅克隆源码 | 10 Mbit/s 持续有效带宽下，仅包下载约 7.5 分钟 |
| 基础镜像也需拉取 | 另加约 6.02 GiB 压缩镜像层 | 同样带宽下，仅镜像约 86 分钟 |

以上按数据量估算。另留镜像解压、重试、编译三个 wheel 和首次 NPU JIT 的时间。若有准备窗口，先在**目标机本地**完成第 2、3 节。镜像缓存在 Docker 的数据目录，源码和依赖缓存在后文的工作目录。正式窗口可以断网执行第 4、5 节。

## 2. 宿主机检查与配方准备

宿主机需要 Bash、Docker、Git、curl、Python 3.8+，以及与 950DT 和该 CANN 版本兼容的驱动、通信设备与本机拓扑配置。先用现场已安装的驱动工具确认卡号、健康状态和占用，再选同一通信域的两卡。以下命令在目标机同一个 Bash 会话执行，使用有 Docker 权限的账号。Docker 数据目录和工作目录都需要可用磁盘空间。

```bash
uname -m                     # aarch64
npu-smi info
docker info --format '{{.DockerRootDir}}'
df -h "$(docker info --format '{{.DockerRootDir}}')" "$PWD"
python3 --version
git --version
curl --version
```

将本文保存为当前目录的 `megamoe.md`。以下命令把附录解出到专用目录；若只能粘贴文本，先执行前两行，再粘贴整个附录代码块。工作目录应位于本机持久磁盘，避免在部署中途清理。

```bash
export MM_ROOT="$PWD/megamoe-beta1"
mkdir -p "$MM_ROOT/recipe" "$MM_ROOT/inputs"
awk '/^<!-- RECIPE-BEGIN -->$/{p=1;next} /^<!-- RECIPE-END -->$/{p=0} p && !/^```/' megamoe.md > "$MM_ROOT/unpack.sh"
bash "$MM_ROOT/unpack.sh"
test -s "$MM_ROOT/recipe/beta1-single-node.patch"
```

## 3. 在目标机预取一次

公网来源为 quay.io 及其镜像层重定向地址、github.com、repo.huaweicloud.com、download.pytorch.org 和 files.pythonhosted.org。宿主机和 Docker daemon 各自需要能访问其下载源。按不可变摘要校验镜像；即使目标机通过其他标签加载了同一 image ID，也可直接使用。

### 按流量计费时选择下载源

2026-12-15 在一台 ARM64 跳板机上，下载同一份 NumPy wheel 时，华为云镜像完整下载约 14.25 MB，平均 82.1 MB/s。files.pythonhosted.org 的 18 秒请求仅收到约 0.24 MB。Quay 大层的单连接分段请求约 0.09–0.10 MB/s。样本时长、缓存和路由有差异，以上数值只用于说明当次选源，不能代表实例带宽上限。

- RPM 已使用 repo.huaweicloud.com。对清单中来自 files.pythonhosted.org 的 wheel，可将 URL 前缀 `https://files.pythonhosted.org/packages/` 替换为 `https://mirrors.huaweicloud.com/repository/pypi/packages/`。保留文件名和 SHA-256。若镜像缺包，只回退缺失或校验失败的文件。PyTorch 专用源的 CPU wheel 沿用清单地址。
- 对 Quay 基础镜像，可在生成的 `recipe/base.sh` 中仅将 `quay.io/ascend/cann@` 换成 `quay.nju.edu.cn/ascend/cann@`。当次两个源的 manifest 摘要一致。保留原摘要及 arm64 image ID 检查。若镜像源不可用，先停止该拉取，再切回上游。
- 已有缓存时先核对 image ID 和依赖哈希。每份文件只启动一个下载任务，避免同时运行全量拉取和分段下载。跨源续传时确认 HTTP 206 和 Content-Range 与缺失区间一致，并逐层校验 SHA-256。Docker 拉取与外部分片工具通常不能互用未完成的缓存。

以下命令在生成配方后、首次预取前执行。按需选择对应行。先保留一份原始配方，便于回退。

```bash
cd "$MM_ROOT/recipe"
cp -n downloads.tsv downloads.tsv.upstream
cp -n base.sh base.sh.upstream
sed -i 's|https://files\.pythonhosted\.org/packages/|https://mirrors.huaweicloud.com/repository/pypi/packages/|g' downloads.tsv
sed -i 's|quay\.io/ascend/cann@|quay.nju.edu.cn/ascend/cann@|g' base.sh
```

### 执行预取

```bash
bash "$MM_ROOT/recipe/base.sh"
python3 "$MM_ROOT/recipe/fetch.py" "$MM_ROOT/inputs"
```

下载程序对完成的包校验 SHA-256，重跑时跳过已验证的包。未完成的包保留为 .part 并尝试续传。如果服务端不支持 Range，程序从头重下该包。Git 仅取固定提交和 Ascend 两个 vendor 所需的子模块。完成标志是 `49 public packages verified`。下载完成后保持 inputs 原样，容器会在自己的可写层复制并修改源码。

## 4. 启动容器并构建

将例中的 8 和 9 改为目标机实际选定的物理设备编号。脚本透传指定设备、当前主机存在的 UB 通信设备、驱动与拓扑文件。容器采用独立的断网网络命名空间。包、源码和脚本通过只读挂载进入容器，编译结果留在容器的 /work 中。以下示例使用固定容器名，重新登录后请重新设置 MM_ROOT，并沿用同一容器名。

```bash
export MM_CONTAINER=megamoe-beta1-test
bash "$MM_ROOT/recipe/start.sh" 8 9
set -o pipefail
docker exec "$MM_CONTAINER" bash /recipe/prepare-build.sh 2>&1 | tee "$MM_ROOT/build.log"
```

看到 `BUILD PASS` 后进入验收。构建使用镜像内的 Python 3.12 和 CANN、缓存内的 GCC 14 与 CPython aarch64 wheel。脚本先给 DeepEP 应用 ACL IPC 单机补丁，以设备进程 PID 和 IPC key 建立对端显存映射，同时保留 Jetty 通道。DeepGEMM 的设备端头文件修正在 build.sh 中。三个本地构建的 wheel 位于 /work/built，Python 包版本记录在 /work/freeze.txt。

## 5. 双卡验收与复跑

```bash
set -o pipefail
docker exec "$MM_CONTAINER" bash /recipe/test.sh 2>&1 | tee "$MM_ROOT/validation.log"
```

| 阶段 | 通过条件 |
|---|---|
| 运行库与设备 | 加载 libhcomm.so、libopapi.so 和 Python 扩展，GemmSyrk 两个符号存在，torch.npu.device_count() 为 2 |
| BF16 SYRK | 32×32 BF16 单位矩阵计算结果与输入完全一致，输出 BF16 SYRK PASS |
| HCCL | 两个本地 rank 各自绑定逻辑设备 0、1，对数值 1 和 2 求和；两个进程都断言结果为 3 并正常退出 |
| MegaMoE | 两进程，8 tokens、hidden 5120、intermediate 2304、16 experts、top-6、RMSNorm，运行一次正确性检查；上游用例输出 PASS，整个命令退出码为 0 |

复跑可直接执行本节命令。若容器已停止，先执行 `docker start "$MM_CONTAINER"`。完成后可执行 `docker stop "$MM_CONTAINER"` 释放设备。保留该容器即可保留编译结果。日志写在宿主工作目录。

## 正式 decode 性能测试与参考 trace 的对齐口径

第 5 节用于验证环境。正式测量以 DeepInfer decode 的实际调用为准。历史基线固定为 DeepInfer `68f0edb` 及其 vendor 提交。若要测更新版本，记录新提交、vendor 提交、实际入图方式和 kernel 名。用相同输入核对主模型及 draft 的调用次数、每次有效 token 数、张量形状和路由，再比较设备时延。

| 项目 | 正式方案 |
|---|---|
| 对齐基线 | 16.8 ms 参考 trace，DEP8、每 DP rank 用户 BS16、DSpark5、64K 上下文、强均开启。按相同 trace 边界比较 decode 周期，主模型与 draft 分开统计。 |
| 扫描范围 | 总 rank 16、32、64、128；沿用此前方案 EP=DP=总 rank。每 DP rank 的用户 BS 为 1、2、4、8、16、32、40、48；DSpark 固定 nextn=5。用户 BS 与算子 token 维度分别记录。 |
| 路由配对 | 每个点各测强均开、关，共 64 个配置。同组固定模型、权重、请求、拓扑、专家布局和图执行模式。记录每层活跃物理专家数及各 rank 接收分配数。 |
| 强均开 | 走 DeepInfer gate 强均分支，为每个有效 token 从物理专家池伪随机选择互异的 top-k，并生成对应权重。历史主模型 top-6，draft top-3。 |
| 强均关 | 走模型 gate，使用输入和 gate 权重选出逻辑专家并映射到物理副本；若做算子回放，采集端到端同层的 expert ID 和路由权重。使用假模型权重时单独标记，路由分布需重新验证。 |

历史版 benchmark 在初始化时把 DEEPINFER_FORCE_LOAD_BALANCE 写为 1。运行配对前需让入口保留外部指定的 0/1，并记录进程中的最终值。单算子的 uniform/skew 可作敏感性对照。当前 beta.1 补丁仅支持单机单个 scale-up 域；正式矩阵涉及跨域时需另行验证对应通信实现。历史主模型/draft 物理专家数分别为 416/160，EP64 和 EP128 运行前还需核对专家布局支持。本文附录仅实现第 5 节的双卡验收。

## 故障定位

- **基础镜像拉取中断**。重跑 base.sh，Docker 会复用已完成的层。最大单层约 5.5 GiB，窗口紧时优先准备它。核对目标机的 Docker daemon 代理设置和磁盘余量。
- **下载或哈希校验失败**。查看报错中的文件名和 URL，检查公网出口、代理或磁盘，重跑 fetch.py。哈希不符的临时文件会被移除。若本地已有这个包的正确副本，可按附录文件名放入 inputs/rpms 或 inputs/wheels 后重跑校验。
- **构建报告 HcommChannelGetRemoteMems 缺失**。确认使用 prepare-build.sh 入口、固定的 DeepEP 提交和 beta.1 补丁。直接调用 build.sh 会遗漏 DeepEP 的补丁步骤。构建失败后可在原容器重跑 prepare-build.sh。
- **容器看到 0 张卡或 HCCL 失败**。先在宿主机核对设备编号、域和空闲状态。PC16 曾遇到空闲容器占着设备，即使 npu-smi 未列出计算进程。用 docker inspect 核对其他容器设备映射，并核对宿主拓扑、驱动挂载和 /dev/ub* 节点。需换卡或更改挂载时，改用新的 MM_CONTAINER 名称重做第 4 节。
- **首次 MegaMoE 编译耗时**。保留 validation.log，先区分 SYRK、通信初始化与首次算子 JIT 所处阶段。验收依据为实际 PASS 和进程退出码。

## 附录：在目标机生成配方的完整代码

在设定 MM_ROOT 后执行下列完整代码块。下载清单为制表符分隔文本，补丁须保留原始空白。

<!-- RECIPE-BEGIN -->
```bash
set -eu
cd "${MM_ROOT:?set MM_ROOT}/recipe"
cat > base.sh <<'MM_FILE_END'
#!/usr/bin/env bash
set -euo pipefail
id=sha256:519c8361df55c4bcc4505b833a37f23f4b3680bd331e43f6629e97323644d4d2
base=quay.io/ascend/cann@sha256:6db3135acda5754ebf13406c940601b809d1fe809fac4da94bf30f6d96b9fd74
docker image inspect "$id" >/dev/null 2>&1 || docker pull --platform linux/arm64 "$base"
test "$(docker image inspect -f '{{.Architecture}}' "$id")" = arm64
MM_FILE_END
cat > fetch.py <<'MM_FILE_END'
"""Fetch pinned public inputs on an Internet-connected host."""
import argparse
import concurrent.futures
import hashlib
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('destination', type=Path)
args = parser.parse_args()
dest = args.destination.resolve()
dest.mkdir(parents=True, exist_ok=True)


def download(row):
    digest, name, url = row.split('\t')
    path = dest / ('rpms' if name.endswith('.rpm') else 'wheels') / name
    path.parent.mkdir(exist_ok=True)
    if path.exists() and sha256(path) == digest:
        return
    tmp = path.with_name(name + '.part')
    cmd = ['curl', '-fLsS', '--retry', '3', '--connect-timeout', '30', '-o', str(tmp)]
    if not tmp.exists() or sha256(tmp) != digest:
        result = subprocess.run(cmd + ['-C', '-', url])
        if result.returncode in (33, 36):
            subprocess.run(cmd + [url], check=True)
        else:
            result.check_returncode()
    if sha256(tmp) != digest:
        tmp.unlink()
        raise ValueError(f'{name}: SHA-256 mismatch')
    tmp.replace(path)


def sha256(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
        return digest.hexdigest()


def git(path, *args):
    subprocess.run(['git', '-C', path, *args], check=True)


def checkout(name, commit):
    path = dest / 'src' / name
    path.mkdir(parents=True, exist_ok=True)
    git(path, 'init', '-q')
    if subprocess.run(['git', '-C', path, 'cat-file', '-e', commit], stderr=subprocess.DEVNULL).returncode:
        git(path, 'fetch', '--depth=1', f'https://github.com/deepseek-ai/{name}.git', commit)
    git(path, 'checkout', '-q', '--detach', commit)
    return path


rows = Path(__file__).with_name('downloads.tsv').read_text().splitlines()
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    jobs = [pool.submit(download, row) for row in rows]
    repo = checkout('DeepInfer', '68f0edbe7f273b2465303b014a5b763b0d3643df')
    git(repo, 'submodule', 'update', '--init', '--recursive', '--depth=1',
        '--', 'vendor/DeepEP-Ascend', 'vendor/DeepGEMM-Ascend')
    checkout('TileKernels', '370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18')
    for job in jobs:
        job.result()
print(f'{len(rows)} public packages verified in {dest}')
MM_FILE_END
cat > start.sh <<'MM_FILE_END'
#!/usr/bin/env bash
set -euo pipefail
image=sha256:519c8361df55c4bcc4505b833a37f23f4b3680bd331e43f6629e97323644d4d2
: "${MM_CONTAINER:?set MM_CONTAINER}" "${MM_ROOT:?set MM_ROOT}"
[[ ${1:-} =~ ^[0-9]+$ && ${2:-} =~ ^[0-9]+$ && $1 != "$2" ]]
test -d /usr/local/Ascend/driver
test -d "$MM_ROOT/inputs/src/DeepInfer"
devices=()
for f in "/dev/davinci$1" "/dev/davinci$2" /dev/davinci_manager; do
  test -c "$f"
  devices+=(--device "$f")
done
for f in /dev/devmm_svm /dev/hisi_hdc /dev/ummu /dev/ummu/* /dev/iommu /dev/ubagg /dev/unified_bus /dev/ubcore/* /dev/uburma/*; do
  [[ ! -c $f ]] || devices+=(--device "$f")
done
mounts=(-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro)
for f in /usr/local/dcmi /etc/cloud/topo /etc/hccn.conf /etc/hccl_rootinfo.json; do
  [[ ! -e $f ]] || mounts+=(-v "$f:$f:ro")
done
docker run -d --name "$MM_CONTAINER" --network none --shm-size=16g --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
  "${devices[@]}" "${mounts[@]}" -v "$MM_ROOT/inputs:/inputs:ro" -v "$MM_ROOT/recipe:/recipe:ro" --entrypoint /bin/sleep "$image" infinity
MM_FILE_END
cat > prepare-build.sh <<'MM_FILE_END'
#!/usr/bin/env bash
set -euo pipefail
mkdir -p /work
cd /work
while IFS=$'	' read -r digest name url; do
  case "$name" in *.whl) dir=wheels ;; *.rpm) dir=rpms ;; *) exit 1 ;; esac
  echo "$digest  /inputs/$dir/$name" | sha256sum -c
done < /recipe/downloads.tsv
for dir in rpms wheels; do ln -sfnT "/inputs/$dir" "$dir"; done
if [[ ! -d src ]]; then
  staging=$(mktemp -d /work/source.XXXXXX)
  cp -a /inputs/src "$staging/"
  mv "$staging/src" src
  rmdir "$staging"
fi
cd src/DeepInfer/vendor/DeepEP-Ascend
git config --global --add safe.directory "$PWD"
if ! git apply --reverse --check /recipe/beta1-single-node.patch 2>/dev/null; then
  git apply --check /recipe/beta1-single-node.patch
  git apply /recipe/beta1-single-node.patch
fi
bash /recipe/build.sh
echo "BUILD PASS"
MM_FILE_END
cat > env.sh <<'MM_FILE_END'
unset PYTHONPATH LD_LIBRARY_PATH
source /usr/local/Ascend/cann-9.3.0-beta.1/set_env.sh
source /work/env/bin/activate
toolset=/opt/openEuler/gcc-toolset-14/root/usr
export PATH="$toolset/bin:$PATH"
export LD_LIBRARY_PATH="$toolset/lib64:$LD_LIBRARY_PATH:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver"
export CC=gcc CXX=g++ MAX_JOBS=2 DG_USE_LOCAL_VERSION=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PIP_NO_INDEX=1
MM_FILE_END
cat > build.sh <<'MM_FILE_END'
#!/usr/bin/env bash
set -eo pipefail
cd /work
rpm -Uvh --replacepkgs rpms/*.rpm
/usr/local/python3.12.16/bin/python3 -m venv --system-site-packages /work/env
source /recipe/env.sh
python -m pip install --no-index --no-deps wheels/*.whl
cd /work/src/DeepInfer
for repo in /work/src/TileKernels "$PWD"/vendor/{DeepGEMM-Ascend,DeepEP-Ascend}; do
  git config --global --add safe.directory "$repo"
done
# common.hpp uses std::is_same_v. Include its defining header directly for bisheng.
python - <<'PY'
from pathlib import Path
p = Path('vendor/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/common.hpp')
src = p.read_text()
if '#include <utility>' in src:
    p.write_text(src.replace('#include <utility>', '#include <type_traits>'))
assert '#include <type_traits>' in p.read_text()
PY
mkdir -p /work/built
for pkg in /work/src/TileKernels vendor/DeepGEMM-Ascend vendor/DeepEP-Ascend; do
  python -m pip wheel --no-deps --no-build-isolation -w /work/built "$pkg"
done
python -m pip install --no-deps /work/built/*.whl
python -m pip freeze > /work/freeze.txt
MM_FILE_END
cat > allreduce.py <<'MM_FILE_END'
import os
import torch
import torch_npu
import torch.distributed as dist

rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(rank)
dist.init_process_group("hccl")
try:
    value = torch.tensor([rank + 1.0], device=f"npu:{rank}")
    dist.all_reduce(value)
    assert value.item() == 3.0
finally:
    dist.destroy_process_group()
MM_FILE_END
cat > test.sh <<'MM_FILE_END'
#!/usr/bin/env bash
set -exo pipefail
cd /work
source /recipe/env.sh
python - <<'PY'
import ctypes
ctypes.CDLL('libhcomm.so')
ops=ctypes.CDLL('libopapi.so')
assert ops.aclnnGemmSyrk and ops.aclnnGemmSyrkGetWorkspaceSize
import torch,torch_npu,deep_gemm,deep_ep
print(torch.npu.device_count(), deep_gemm.__file__, deep_ep.__file__, flush=True)
assert torch.npu.device_count() == 2
x=torch.eye(32,dtype=torch.bfloat16).npu()
y=torch.empty_like(x)
deep_gemm.batched_syrk(x,y)
assert torch.equal(y.cpu(),x.cpu())
print('BF16 SYRK PASS',flush=True)
PY
python -m torch.distributed.run --standalone --nproc-per-node=2 /recipe/allreduce.py
cd /work
python -u /work/src/DeepInfer/vendor/DeepGEMM-Ascend/tests/test_mega_moe.py --num-processes 2 --hidden 5120 --intermediate-hidden 2304 --num-experts 16 --num-topk 6 --num-tokens 8 --rms-norm 1 --rms-eps 1e-6 --num-correctness-tests 1 --skip-prof
MM_FILE_END
cat > downloads.tsv <<'MM_FILE_END'
026afb5edbbbac858729f4d3d53ac45463693f041907540ffb738eacaa6b5b09	elfutils-devel-0.190-11.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/OS/aarch64/Packages/elfutils-devel-0.190-11.oe2403sp4.aarch64.rpm
620c6148453e341e47351c077a51644a6d17c6c396d002a38d550aa34d8d6f0b	elfutils-libelf-devel-0.190-11.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/OS/aarch64/Packages/elfutils-libelf-devel-0.190-11.oe2403sp4.aarch64.rpm
e0bfb318a4ff6a75c9ffe76b95174e1988770e8cad885ea88db4e021f58b7111	gcc-toolset-14-binutils-2.42-7.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/everything/aarch64/Packages/gcc-toolset-14-binutils-2.42-7.oe2403sp4.aarch64.rpm
4eee699887d365a066054311f7253588d82713537281c0aa7dcb0e6452dd62ea	gcc-toolset-14-binutils-gold-2.42-7.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/everything/aarch64/Packages/gcc-toolset-14-binutils-gold-2.42-7.oe2403sp4.aarch64.rpm
22c4375e7f9d7b8fb6acc31cfd60d54daa71513daff20b2032d8e1b3dbfbcb21	gcc-toolset-14-cpp-14.3.1-18.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/everything/aarch64/Packages/gcc-toolset-14-cpp-14.3.1-18.oe2403sp4.aarch64.rpm
0b838c2e4551600a04b85ab2846972d7fcd843c433108cff32fd0c5e6fa37205	gcc-toolset-14-gcc-14.3.1-18.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/everything/aarch64/Packages/gcc-toolset-14-gcc-14.3.1-18.oe2403sp4.aarch64.rpm
b3867cae9d91e8452f869561e9930ffd6f44940a7eeca0136bb30b99ab4ea3d1	gcc-toolset-14-gcc-c++-14.3.1-18.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/everything/aarch64/Packages/gcc-toolset-14-gcc-c++-14.3.1-18.oe2403sp4.aarch64.rpm
bacdbcc005b0bf2f193e4b1232f0c5f8493972fe95836a0ed55bf609984c9076	gcc-toolset-14-libasan-14.3.1-18.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/everything/aarch64/Packages/gcc-toolset-14-libasan-14.3.1-18.oe2403sp4.aarch64.rpm
a04f8e98cc57bce77ea7c02b9bf4bdb7b0bdce36bf54ba1fdbdda57200211539	gcc-toolset-14-libgcc-14.3.1-18.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/everything/aarch64/Packages/gcc-toolset-14-libgcc-14.3.1-18.oe2403sp4.aarch64.rpm
f433128e85d78588dcf8a97cc1c885e82506c97c2bd8bbe1a2007ff3b4753c76	gcc-toolset-14-libgomp-14.3.1-18.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/everything/aarch64/Packages/gcc-toolset-14-libgomp-14.3.1-18.oe2403sp4.aarch64.rpm
9c952f84a67cc467ae1293df714e247b3da3d37fbb1beae633287ee2dd25bec9	gcc-toolset-14-libstdc++-14.3.1-18.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/everything/aarch64/Packages/gcc-toolset-14-libstdc++-14.3.1-18.oe2403sp4.aarch64.rpm
b54882dfad0244b45757c2de86cc355004e5703fa81e21d03ad119216da639ef	gcc-toolset-14-libstdc++-devel-14.3.1-18.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/everything/aarch64/Packages/gcc-toolset-14-libstdc++-devel-14.3.1-18.oe2403sp4.aarch64.rpm
af4bd177940f9a765d74f2d8d82afcceb5cab543f6e35ee41a70aab8bcc282b2	isl-0.24-2.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/everything/aarch64/Packages/isl-0.24-2.oe2403sp4.aarch64.rpm
20f1d3d3bcb91ee91010faf701a28e021b74e38c11cbdce4e563717ada85edaa	jansson-2.14-4.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/OS/aarch64/Packages/jansson-2.14-4.oe2403sp4.aarch64.rpm
71dc6742b5dbe21f417519df90ddbca1d151a324e4bf461dcccb0cafeddfd7eb	xz-5.4.7-8.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/OS/aarch64/Packages/xz-5.4.7-8.oe2403sp4.aarch64.rpm
c04e32871ec55f290cc5c76d9f33ce02e1cd2ea5f01988c1fdf9d1ec61f00627	xz-devel-5.4.7-8.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/OS/aarch64/Packages/xz-devel-5.4.7-8.oe2403sp4.aarch64.rpm
228245e86f5eff4a663734a6a3702b61893d148426d943afa7e65a978d437615	zlib-devel-1.2.13-5.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/OS/aarch64/Packages/zlib-devel-1.2.13-5.oe2403sp4.aarch64.rpm
b903f836ef7c9ea4c5b116cfb2421e3c6159e5c07f23dcd4516d55e033c362a0	zstd-devel-1.5.5-4.oe2403sp4.aarch64.rpm	https://repo.huaweicloud.com/openeuler/openEuler-24.03-LTS-SP4/OS/aarch64/Packages/zstd-devel-1.5.5-4.oe2403sp4.aarch64.rpm
a8b845c8dff498fb981c1dda36c954549204191b485a385845e604966594d0b2	apache_tvm_ffi-0.1.11-cp312-abi3-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl	https://files.pythonhosted.org/packages/7d/80/963c991934a4eb0fa0c0178f51963333fe14a96b732009da642b6bf6b42e/apache_tvm_ffi-0.1.11-cp312-abi3-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl
a78cb0a9bb3ae94042f7763a0123fd79faab5e29b08ae32f1f3051c2dc3cb8c1	clang_format-22.1.3-py2.py3-none-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl	https://files.pythonhosted.org/packages/89/70/fbcd04748965d1552d42207eca2bd4e4a7662673aea7f50478ca70e9c89e/clang_format-22.1.3-py2.py3-none-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl
54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193	einops-0.8.2-py3-none-any.whl	https://files.pythonhosted.org/packages/2a/09/f8d8f8f31e4483c10a906437b4ce31bdf3d6d417b73fe33f1a8b59e34228/einops-0.8.2-py3-none-any.whl
3d00c692fb717fd511abeb44b8c5d00340c36938c12d6538ba989fe764e79630	ninja-1.13.0-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl	https://files.pythonhosted.org/packages/8e/de/6e1cd6b84b412ac1ef327b76f0641aeb5dcc01e9d3f9eee0286d0c34fd93/ninja-1.13.0-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl
8b973c57ff8e184109db042c842423ff4f60446239bd585a5131cc47f06f789d	numpy-2.3.5-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl	https://files.pythonhosted.org/packages/74/78/fcd41e5a0ce4f3f7b003da85825acddae6d7ecb60cf25194741b036ca7d6/numpy-2.3.5-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl
b0726cecd84f9474419d67252add4ac0cd9811b04d61123054b9fb6f57df6e9e	psutil-7.2.2-cp36-abi3-manylinux2014_aarch64.manylinux_2_17_aarch64.manylinux_2_28_aarch64.whl	https://files.pythonhosted.org/packages/63/65/37648c0c158dc222aba51c089eb3bdfa238e621674dc42d48706e639204f/psutil-7.2.2-cp36-abi3-manylinux2014_aarch64.manylinux_2_17_aarch64.manylinux_2_28_aarch64.whl
aa8f0aa6e0a94d3b64adfc38f560f33f15e589be2175e103c0a33c6bce55ee89	pybind11-3.0.1-py3-none-any.whl	https://files.pythonhosted.org/packages/cd/8a/37362fc2b949d5f733a8b0f2ff51ba423914cabefe69f1d1b6aab710f5fe/pybind11-3.0.1-py3-none-any.whl
10824cd2fc5cbbee032b8fb39e6f6c08de232deb309bc66d786a6c6e8a4601bd	pybind11_stubgen-2.5.5-py3-none-any.whl	https://files.pythonhosted.org/packages/4f/e4/4f2d41881fae547f06ffa4c9748fa8ed13c4db5c830ff268b84175546b3c/pybind11_stubgen-2.5.5-py3-none-any.whl
e091cc3e99d2141a0ba2847328f5479b05d94a6635cb96148ccb3f34671bd8f5	sympy-1.14.0-py3-none-any.whl	https://files.pythonhosted.org/packages/a2/09/77d55d46fd61b4a135c444fc97158ef34a095e5681d0a6c10b75bf356191/sympy-1.14.0-py3-none-any.whl
77343b47643eaab07d8c1f8314c6c33e4992cb07883207796c900b719626524f	tilelang-0.1.15-cp39-abi3-manylinux_2_34_aarch64.whl	https://files.pythonhosted.org/packages/b2/cc/74b077cfd53ca589c76e9f4dfb02016a83c8683b17c93b120da480ab51d4/tilelang-0.1.15-cp39-abi3-manylinux_2_34_aarch64.whl
6f307c2c32d764ffc6ff6893b801fad6d4752f3e67966cb8abf1843427c02604	torch-2.13.0+cpu-cp312-cp312-manylinux_2_28_aarch64.whl	https://download.pytorch.org/whl/cpu/torch-2.13.0%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl
3562ee411258676f9c38b8ad39306d1c8d027b6a86f6a87c920d2d009a9d1510	torch_c_dlpack_ext-0.1.5-cp312-cp312-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl	https://files.pythonhosted.org/packages/87/06/8d760997307a5c3be4384424667bf31aae0a42060838c532c7d846516175/torch_c_dlpack_ext-0.1.5-cp312-cp312-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl
ebb895735bf3c347e8c971c3f9083bb5ec032a1b139876ce019f03ee408d81fa	torch_npu-2.13.0-cp312-cp312-manylinux_2_28_aarch64.whl	https://files.pythonhosted.org/packages/90/59/6ec980395aaac2b6000a73241c497c4c856b5a71bd3de8f3a36a4bd6be98/torch_npu-2.13.0-cp312-cp312-manylinux_2_28_aarch64.whl
ee1e4c0e59148062281c49d80b25b67771a127c85fc9676d3be5f243206826bf	tqdm-4.67.3-py3-none-any.whl	https://files.pythonhosted.org/packages/16/e1/3079a9ff9b8e11b846c6ac5c8b5bfb7ff225eee721825310c91b3b50304f/tqdm-4.67.3-py3-none-any.whl
30a88be89ff1f2755297f81e8080d88b795dd98720c3f9fa2acf93873182cc95	tree_sitter-0.26.0-cp312-cp312-manylinux2014_aarch64.manylinux_2_17_aarch64.manylinux_2_28_aarch64.whl	https://files.pythonhosted.org/packages/78/0a/8a6f08559182643a814a4ab559948ae817b2851890fd9b995a4fff6541ce/tree_sitter-0.26.0-cp312-cp312-manylinux2014_aarch64.manylinux_2_17_aarch64.manylinux_2_28_aarch64.whl
ccc43ddf1279d5d5a4ef190373f4cb16522801bec4492bcd4754edf2aeba2b7b	tree_sitter_cpp-0.23.4-cp39-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl	https://files.pythonhosted.org/packages/b3/7b/dd38c049b10ed7fda118b903a1d28a8b55a36b98c30606ef90e8f374c6de/tree_sitter_cpp-0.23.4-cp39-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
9497f2e696ee368862a181a90b2dcc03ca978cc4f602abd67c7d81022a6988e1	triton-3.7.1-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl	https://files.pythonhosted.org/packages/94/fa/f856e24deb462d5f18bd4b5a746957862ab9b6ee5834bda60605ec348366/triton-3.7.1-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl
62c7e9cbdd711932301f29919ad9158de9b2f58b4d281dd259bbcd0a2f408ba1	z3_solver-4.15.4.0-py3-none-manylinux_2_34_aarch64.whl	https://files.pythonhosted.org/packages/bf/2e/0b49f7e4e53817cfb09a0f6585012b782dfe0b666e8abefcb4fac0570606/z3_solver-4.15.4.0-py3-none-manylinux_2_34_aarch64.whl
1c99d261bd2d5f6b59325c92c73df481e05e57f19837bdca8413b9eac4bd8028	MarkupSafe-3.0.2-cp312-cp312-manylinux_2_17_aarch64.manylinux2014_aarch64.whl	https://files.pythonhosted.org/packages/e0/25/dd5c0f6ac1311e9b40f4af06c78efde0f3b5cbf02502f8ef9501294c425b/MarkupSafe-3.0.2-cp312-cp312-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
9acb47f6afd73f60dc1df93bb801b472f05ff42fa6c84167d25cb206be1fbf4a	cloudpickle-3.1.2-py3-none-any.whl	https://files.pythonhosted.org/packages/88/39/799be3f2f0f38cc727ee3b4f1445fe6d5e4133064ec2e4115069418a5bb6/cloudpickle-3.1.2-py3-none-any.whl
339b4732ffda5cd79b13f4e2711a31b0365ce445d95d243bb996273d072546a2	filelock-3.20.0-py3-none-any.whl	https://files.pythonhosted.org/packages/76/91/7216b27286936c16f5b4d0c530087e4a54eead683e6b0b73dd0c64844af6/filelock-3.20.0-py3-none-any.whl
7c7712353ae7d875407f97715f0e1ffcc21e33d5b24556cb1e090ae9409ec61d	fsspec-2025.10.0-py3-none-any.whl	https://files.pythonhosted.org/packages/eb/02/a6b21098b1d5d6249b7c5ab69dde30108a71e4e819d4a9778f1de1d5b70d/fsspec-2025.10.0-py3-none-any.whl
85ece4451f492d0c13c5dd7c13a64681a86afae63a5f347908daf103ce6d2f67	jinja2-3.1.6-py3-none-any.whl	https://files.pythonhosted.org/packages/62/a1/3d680cbfd5f4b8f15abc1d571870c5fc3e594bb582bc3b64ea099db13e56/jinja2-3.1.6-py3-none-any.whl
1db60c154989af253f6c4a34e8a540c2c9dce4d770784d426945e09908fbb177	ml_dtypes-0.5.3-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl	https://files.pythonhosted.org/packages/cf/89/11af9b0f21b99e6386b6581ab40fb38d03225f9de5f55cf52097047e2826/ml_dtypes-0.5.3-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl
a0b2b9fe80bbcd81a6647ff13108738cfb482d481d826cc0e02f5b35e5c88d2c	mpmath-1.3.0-py3-none-any.whl	https://files.pythonhosted.org/packages/43/e3/7d92a15f894aa0c9c4b49b8ee9ac9850d6e63b03c9c32c0367a13ae62209/mpmath-1.3.0-py3-none-any.whl
df5d4365b724cf81b8c6a7312509d0c22386097011ad1abe274afd5e9d3bbc5f	networkx-3.4.2-py3-none-any.whl	https://files.pythonhosted.org/packages/b9/54/dd730b32ea14ea797530a4479b2ed46a6fb250f682a9cfb997e968bf0261/networkx-3.4.2-py3-none-any.whl
29572ef2b1f17581046b3a2227d5c611fb25ec70ca1ba8554b24b0e69331a484	packaging-25.0-py3-none-any.whl	https://files.pythonhosted.org/packages/20/12/38679034af332785aac8774540895e234f4d07f7545804097de4b666afd8/packaging-25.0-py3-none-any.whl
062d34222ad13e0cc312a4c02d73f059e86a4acbfbdea8f8f76b28c99f306922	setuptools-80.9.0-py3-none-any.whl	https://files.pythonhosted.org/packages/a3/dc/17031897dae0efacfea57dfd3a82fdd2a2aeb58e0ff71b77b87e44edc772/setuptools-80.9.0-py3-none-any.whl
332ca0d43791b818b841213e76b1971b7711a960761c5bea5fc5cdb5196fbce3	setuptools_scm-8.3.1-py3-none-any.whl	https://files.pythonhosted.org/packages/ab/ac/8f96ba9b4cfe3e4ea201f23f4f97165862395e9331a424ed325ae37024a8/setuptools_scm-8.3.1-py3-none-any.whl
f0fa19c6845758ab08074a0cfa8b7aecb71c999ca73d62883bc25cc018c4e548	typing_extensions-4.15.0-py3-none-any.whl	https://files.pythonhosted.org/packages/18/67/36e9267722cc04a6b9f15c7f3441c2363321a3ea07da7ae0c0707beb2a9c/typing_extensions-4.15.0-py3-none-any.whl
708e7481cc80179af0e556bbf0cc00b8444c7321e2700b8d8580231d13017248	wheel-0.45.1-py3-none-any.whl	https://files.pythonhosted.org/packages/0b/2c/87f3254fd8ffd29e4c02732eee68a83a1d3c346ae39bc6822dcbcb697f2b/wheel-0.45.1-py3-none-any.whl
MM_FILE_END
cat > beta1-single-node.patch <<'MM_FILE_END'
--- a/csrc/kernels/comm/hcomm.hpp
+++ b/csrc/kernels/comm/hcomm.hpp
@@ -108,6 +108,7 @@
         EP_HOST_ASSERT(num_scaleup_ranks == 1 or num_scaleup_ranks % 2 == 0);
         EP_HOST_ASSERT(num_ranks % num_scaleup_ranks == 0);
         num_scaleout_ranks = num_ranks / num_scaleup_ranks;
+        EP_HOST_ASSERT(num_scaleout_ranks == 1 and "beta.1 IPC support requires a single scale-up domain");
         EP_HOST_ASSERT(num_scaleout_ranks <= kNumMaxScaleoutRanks);
         EP_HOST_ASSERT(num_scaleup_ranks == 1 or num_scaleup_jetties > 0);
         EP_HOST_ASSERT(num_scaleout_ranks == 1 or num_scaleout_jetties > 0);
@@ -135,7 +136,7 @@
                 create_scaleup_endpoints(topology.scaleup_eid, local);
             const auto peer_entries = comm::all_gather_fixed(group, local, num_cpu_timeout_secs);
             if (num_scaleup_ranks > 1) {
-                acquire_scaleup_mem_channels(peer_entries, num_cpu_timeout_secs);
+                map_peer_memory(group, num_cpu_timeout_secs);
                 acquire_scaleup_jetties(peer_entries, num_cpu_timeout_secs, host_device_context);
             }
             if (num_scaleout_ranks > 1)
@@ -165,12 +166,10 @@
             HCOMM_CHECK(HcommMemUnreg(scaleout_jetty_endpoints[i], scaleout_jetty_mem_handles[i]));
             HCOMM_CHECK(HcommEndpointDestroy(scaleout_jetty_endpoints[i]));
         }
-        // Release all UB_MEM imports and registrations before the allocation.
-        if (not scaleup_mem_channel_handles.empty()) {
-            HCOMM_CHECK(HcommChannelDestroy(scaleup_mem_channel_handles.data(), static_cast<uint32_t>(scaleup_mem_channel_handles.size())));
-            HCOMM_CHECK(HcommMemUnreg(scaleup_mem_endpoint, scaleup_mem_handle));
-            HCOMM_CHECK(HcommEndpointDestroy(scaleup_mem_endpoint));
-        }
+        for (const auto& key : imported_keys)
+            ACL_CHECK(aclrtIpcMemClose(key.c_str()));
+        if (ipc_key[0])
+            ACL_CHECK(aclrtIpcMemClose(ipc_key));
         memory.reset();
         buffer = nullptr;
     }
@@ -270,12 +269,6 @@
                                     &scaleup_jetty_mem_handles[i]));
         }
 
-        // The block-wide read/write mapping uses its own UB_MEM endpoint, like HCCL.
-        auto mem_desc = *desc;
-        mem_desc.protocol = COMM_PROTOCOL_UB_MEM;
-        HCOMM_CHECK(HcommEndpointCreate(&mem_desc, &scaleup_mem_endpoint));
-        HCOMM_CHECK(HcommMemReg(scaleup_mem_endpoint, buffer_uid.c_str(), &mem, &scaleup_mem_handle));
-        local.scaleup_mem = {mem_desc, get_listen_port(scaleup_mem_endpoint)};
         local.scaleup = {*desc, get_listen_port(scaleup_jetty_endpoints.front())};
     }
 
@@ -320,116 +313,38 @@
         return peers;
     }
 
-    // Match registration by tag and size; UB_MEM may leave the memory type unset.
-    uint64_t find_remote_registration(ChannelHandle channel) const {
-        uint32_t num_mems = 0;
-        CommMem* remote_mems = nullptr;
-        char** mem_tags = nullptr;
-        HCOMM_CHECK(HcommChannelGetRemoteMems(channel, &num_mems, &remote_mems, &mem_tags));
-
-        uint64_t peer_ptr = 0;
-        int num_matches = 0;
-        for (uint32_t mem_idx = 0; mem_idx < num_mems; ++ mem_idx) {
-            if (mem_tags[mem_idx] == nullptr or std::strcmp(mem_tags[mem_idx], buffer_uid.c_str()) != 0 or
-                remote_mems[mem_idx].size != static_cast<uint64_t>(num_bytes))
+    char ipc_key[128]{};
+    std::vector<std::string> imported_keys;
+
+    void map_peer_memory(const comm::ProcessGroup& group, int timeout) {
+        int32_t pid = 0;
+        ACL_CHECK(aclrtDeviceGetBareTgid(&pid));
+        const auto pids = comm::all_gather_fixed(group, pid, timeout);
+        ACL_CHECK(aclrtIpcMemGetExportKey(buffer, num_bytes, ipc_key, sizeof(ipc_key), 0));
+        for (auto peer_pid : pids) {
+            if (peer_pid != pid)
+                ACL_CHECK(aclrtIpcMemSetImportPid(ipc_key, &peer_pid, 1));
+        }
+        struct Record { char key[128]; int64_t size; };
+        Record local{};
+        std::memcpy(local.key, ipc_key, sizeof(ipc_key));
+        local.size = num_bytes;
+        const auto peers = comm::all_gather_fixed(group, local, timeout);
+        for (int rank = 0; rank < num_ranks; ++rank) {
+            if (rank == rank_idx)
                 continue;
-            peer_ptr = reinterpret_cast<uint64_t>(remote_mems[mem_idx].addr);
-            ++ num_matches;
-        }
-        EP_HOST_ASSERT(num_matches == 1 and "the peer registration is not unique");
-        EP_HOST_ASSERT(peer_ptr != 0);
-        return peer_ptr;
-    }
-
-    // One UBMEM channel per non-self peer of this rank's scale-up block; resolves
-    // scaleup_peer_ptrs to each remote's registered workspace address.
-    void acquire_scaleup_mem_channels(const std::vector<PeerEndpoints>& peer_entries, const int& num_cpu_timeout_secs) {
-        const auto num_peers = num_scaleup_ranks - 1;
-        // A single-rank block has no peer to wire up.
-        if (num_peers == 0)
-            return;
-
-        std::vector<HcommChannelDesc> descs(num_peers);
-        scaleup_mem_channel_names.resize(descs.size());
-        for (size_t i = 0; i < descs.size(); ++ i) {
-            const auto peer_rank_idx = scaleup_peer_rank(i);
-            const auto& remote = peer_entries[peer_rank_idx].scaleup_mem;
-            EP_HOST_ASSERT(remote.port != 0 and "the peer did not publish a UB_MEM endpoint");
-            scaleup_mem_channel_names[i] = buffer_uid + "/ubmem/" + std::to_string(std::min(rank_idx, peer_rank_idx)) + "-" +
-                std::to_string(std::max(rank_idx, peer_rank_idx));
-            EP_HOST_ASSERT(scaleup_mem_channel_names[i].size() <= HCOMM_CHANNEL_NAME_MAX_LEN);
-            auto& desc = descs[i];
-            HCOMM_CHECK(HcommChannelDescInit(&desc, 1));
-            desc.remoteEndpoint = remote.desc;
-            desc.memHandles = &scaleup_mem_handle;
-            desc.memHandleNum = 1;
-            desc.role = rank_idx < peer_rank_idx ? HCOMM_SOCKET_ROLE_SERVER : HCOMM_SOCKET_ROLE_CLIENT;
-            desc.port = peer_entries[std::min(rank_idx, peer_rank_idx)].scaleup_mem.port;
-            desc.channelName = scaleup_mem_channel_names[i].c_str();
-        }
-        scaleup_mem_channel_handles.resize(descs.size());
-        HCOMM_CHECK(HcommChannelCreate(scaleup_mem_endpoint, CommEngine::COMM_ENGINE_AIV,
-                                      descs.data(), static_cast<uint32_t>(descs.size()), scaleup_mem_channel_handles.data()));
-        wait_for_channels(scaleup_mem_channel_handles, num_cpu_timeout_secs);
-
-        for (size_t i = 0; i < descs.size(); ++ i) {
-            const auto peer_rank_idx = scaleup_peer_rank(i);
-            scaleup_peer_ptrs[peer_rank_idx % num_scaleup_ranks] = find_remote_registration(scaleup_mem_channel_handles[i]);
+            EP_HOST_ASSERT(peers[rank].size == num_bytes);
+            void* ptr = nullptr;
+            ACL_CHECK(aclrtIpcMemImportByKey(&ptr, peers[rank].key, ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS));
+            imported_keys.emplace_back(peers[rank].key);
+            scaleup_peer_ptrs[rank] = reinterpret_cast<uint64_t>(ptr);
         }
     }
 
     // Acquire exactly one shared Jetty per AIV, with separate channels for peer metadata.
     void acquire_scaleout_jetties(const std::vector<PeerEndpoints>& peer_entries, const int& num_cpu_timeout_secs,
                                   layout::DeviceContext& host_device_context) {
-        const int num_peers = num_scaleout_ranks - 1;
-        const auto num_channels = math::max(num_scaleout_jetties, num_peers);
-        const auto peers = build_scaleout_peers(peer_entries, num_channels, COMM_PROTOCOL_UB_RTP,
-                                              "no URMA link to the peer scale-out group");
-
-        // Number channels independently for each peer to match both ends of the connection.
-        HcommChannelConfig config = nullptr;
-        HCOMM_CHECK(HcommChannelConfigCreate(&config));
-        HCOMM_CHECK(HcommChannelConfigSetInt(config, HCOMM_CHANNEL_CONFIG_TYPE_IS_SHARED_QUEUE, 1));
-        scaleout_channel_handles.resize(num_channels);
-        scaleout_channel_names.resize(num_channels);
-        std::vector<int> peer_channel_counts(num_scaleout_ranks, 0);
-        for (int channel_idx = 0; channel_idx < num_channels; ++ channel_idx) {
-            const auto peer_rank_idx = peers[channel_idx].first;
-            const auto peer_idx = peer_rank_idx / num_scaleup_ranks;
-            const auto pair_idx = peer_channel_counts[peer_idx] ++;
-            scaleout_channel_names[channel_idx] = buffer_uid + "/scaleout/" +
-                std::to_string(std::min(rank_idx, peer_rank_idx)) + "-" +
-                std::to_string(std::max(rank_idx, peer_rank_idx)) + "/" + std::to_string(pair_idx);
-            EP_HOST_ASSERT(scaleout_channel_names[channel_idx].size() <= HCOMM_CHANNEL_NAME_MAX_LEN);
-            HcommChannelDesc desc = make_peer_desc(peers[channel_idx].second);
-            desc.memHandles = &scaleout_jetty_mem_handles[channel_idx % num_scaleout_jetties];
-            desc.memHandleNum = 1;
-            // The lower rank listens; the higher rank connects socket.
-            desc.role = rank_idx < peer_rank_idx ? HCOMM_SOCKET_ROLE_SERVER : HCOMM_SOCKET_ROLE_CLIENT;
-            desc.port = peer_entries[std::min(rank_idx, peer_rank_idx)].scaleout.port;
-            desc.channelName = scaleout_channel_names[channel_idx].c_str();
-            HCOMM_CHECK(HcommChannelCreateWithConfig(scaleout_jetty_endpoints[channel_idx % num_scaleout_jetties], CommEngine::COMM_ENGINE_AIV,
-                                                     &desc, 1, config, scaleout_channel_handles.data() + channel_idx));
-        }
-        HCOMM_CHECK(HcommChannelConfigDestroy(config));
-        wait_for_channels(scaleout_channel_handles, num_cpu_timeout_secs);
-
-        // Device code indexes this table by both AIV and non-self peer.
-        for (size_t channel_idx = 0; channel_idx < scaleout_channel_handles.size(); ++ channel_idx)
-            host_device_context.scaleout_jetties[channel_idx] = scaleout_channel_handles[channel_idx];
-
-        scaleout_peer_ptrs.assign(num_scaleout_ranks, 0);
-        for (int channel_idx = 0; channel_idx < num_peers; ++ channel_idx) {
-            char** mem_tags = nullptr;
-            CommMem* remote_mems = nullptr;
-            uint32_t num_mems = 0;
-            HCOMM_CHECK(HcommChannelGetRemoteMems(scaleout_channel_handles[channel_idx], &num_mems, &remote_mems, &mem_tags));
-            EP_HOST_ASSERT(num_mems == 1 and remote_mems != nullptr and mem_tags != nullptr);
-            EP_HOST_ASSERT(mem_tags[0] != nullptr and buffer_uid == mem_tags[0]);
-            EP_HOST_ASSERT(remote_mems[0].addr != nullptr and remote_mems[0].size == static_cast<uint64_t>(num_bytes));
-            const int peer_idx = peers[channel_idx].first / num_scaleup_ranks;
-            scaleout_peer_ptrs[peer_idx] = reinterpret_cast<uint64_t>(remote_mems[0].addr);
-        }
+        EP_HOST_UNREACHABLE("beta.1 IPC does not support scale-out");
     }
 
     // Acquire exactly one shared Jetty per AIV, with separate channels for peer metadata.
MM_FILE_END
```
<!-- RECIPE-END -->
