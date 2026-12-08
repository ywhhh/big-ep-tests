# 950DT 单机 8 卡运行 DeepGEMM-Ascend MegaMoE

目标是在独立的 Ascend 950DT 机器上，离线跑通 Kimi K3.1 Pro、GLM-5.3 和 DeepSeek-V4.1-Flash 的 W4A8 路由专家单算子。三个模型共用一个镜像和一个支持 SiTU 的 DeepGEMM 扩展。脚本在 NPU 上生成输入、权重和路由，不需要模型 checkpoint、tokenizer、vLLM 服务或客户端请求。

## 1. 准备镜像和测试包

将 [megamoe_950dt.tar.gz](megamoe_950dt.tar.gz) 和基础镜像 tar 放在目标机的 `~/megamoe-deploy/` 目录。测试包包含已编译的 SiTU 扩展、JIT 头文件和启动脚本。

基础镜像 tag 为 `vllm-ascend-a5:034-cann930-20261203b`。从已加载该镜像的源机器导出，然后连同测试包传输。将 `target` 改成目标机器的 SSH 地址，在仓库根目录执行。

```bash
target='用户@目标机'
docker save -o vllm-ascend-a5-034-cann930-20261203b.tar vllm-ascend-a5:034-cann930-20261203b
ssh "$target" 'mkdir -p ~/megamoe-deploy'
rsync -ahP vllm-ascend-a5-034-cann930-20261203b.tar megamoe/megamoe_950dt.tar.gz "$target:megamoe-deploy/"
```

已有同版本镜像归档时可直接传输。镜像约 23 GB。

## 2. 在目标机导入并核验

以下命令都在**目标机宿主机**执行。环境需要 Docker、aarch64 CPU、已安装并可用的 Ascend 驱动和 8 张同机互联的 950DT。归档和 Docker 解包后的镜像各占一份磁盘空间；将归档所在文件系统和 Docker 数据目录的可用空间分别核对。

```bash
cd ~/megamoe-deploy
uname -m
npu-smi info
docker info --format '{{.DockerRootDir}}'
docker load -i vllm-ascend-a5-034-cann930-20261203b.tar
docker image inspect vllm-ascend-a5:034-cann930-20261203b \
    --format '{{.Architecture}} {{.Id}}'
tar -xzf megamoe_950dt.tar.gz
cd megamoe_950dt
sha256sum -c SHA256SUMS
```

预期镜像为 `arm64 sha256:ae8b2dcfa5f2a0d6959900d47c0b1d7ba2a33c5c63747971cdb8bbb7b4fd29cc`。配套扩展按该镜像的 Python 3.12.13、PyTorch 2.10.0 和 torch_npu 2.10.0.post7 构建，SiTU 实现来自源码版本 `38e510a`。直接用包内扩展即可，首次运行由镜像内 Bisheng 编译设备内核。

## 3. 跑三个模型

```bash
bash container.sh all
```

脚本创建临时容器，映射**目标机自己的**驱动和 HCCL 拓扑，通过 torch.distributed 在本机启动 8 个进程。依次运行三个模型，每个模型默认测每卡 4、8、16、32 个 token。完整日志写在宿主机的 `results/run-*.log`。容器退出后保留日志，下次新建容器会重新建立临时 JIT 缓存。

只跑一个模型，或指定每卡进入本次 forward 的 token 数：

```bash
bash container.sh kimi --tokens 16 32
bash container.sh glm --tokens 24 48
bash container.sh dsv41 --tokens 4 8 16 32
```

`--tokens` 表示**每个 EP rank 送入这一层的 token 行数**。例如 BS4、3 个草稿全部参加验证时，主模型这一步用 16 行。脚本不运行草稿模型。

| 参数 | 路由专家输入宽度 | 专家中间维 | 专家数 | Top-K | 激活 |
|---|---:|---:|---:|---:|---|
| `kimi` | 3584 | 3072 | 896 | 16 | SiTU，β=4，linear β=25 |
| `glm` | 6144 | 2048 | 256 | 8 | SwiGLU |
| `dsv41` | 5120 | 2304 | 384 | 6 | SwiGLU，clamp=10 |

此处按当前环境的 **DeepSeek-V4.1-Flash** 主模型配置定义 `dsv41`。Kimi 使用 latent 投影后的 3584 维输入。三组均为 FP8 激活、MXFP4 路由权重、BF16 输出，EP8 上分别为每卡 112、32、48 个路由专家。

## 4. 判读结果

默认 `all` 命令成功退出，并共输出 12 条含 `"status": "PASS"` 的 JSON 记录（每个模型 4 条）。可在目标机提取本次结果：

```bash
log=$(ls -t results/run-*.log | head -1)
grep '^{' "$log"
```

`median_us` 是 **MegaMoE 单算子图回放耗时，单位 µs**。先预热 5 次，再测 5 轮、每轮回放 20 次；每轮取 8 个 rank 中的最大平均耗时，最后取 5 轮中位数。输入量化、Top-K 构造、写入对称缓冲区和权重变换都在计时前完成。该口径只覆盖路由专家，省略共享专家、Kimi 的两侧投影、attention 和请求调度。`PASS` 检查所有 rank 正常回放且输出有限、非全零。数值精度对拍和整模型 TPOT 需要另测。

208 单机 EP8 已用全新临时容器完成上述 12 个用例，实测记录见同包的 [208_ep8.jsonl](208_ep8.jsonl)。

## 5. 启动失败时

| 现象 | 处理 |
|---|---|
| `docker load` 后 image ID 不符，或导入扩展时报 `undefined symbol` | 核对第 2 步 image ID 和 `SHA256SUMS`，使用镜像自带的 Python 运行 `container.sh`。 |
| HCCL 初始化失败、端口占用 | 确认 8 卡可见，目标机的 `/etc/hccl_rootinfo.json` 及其引用的拓扑文件与本机一致。脚本使用的 host 端口范围是 61700–61740，NPU 端口范围是 61741–61780。 |
| 启动时 NPU 显存不足 | 用 `npu-smi info` 核对每卡可用显存。Kimi EP8 每卡初始化 112 个专家，权重变换时原始和变换后张量会同时存在。 |
| Bisheng 在 C++20 的 `stl_pair.h` 报重复声明 | 保留 `run.sh` 内配置的 `CCC_OVERRIDE_OPTIONS`；它是这版镜像在 950DT 上 JIT 编译时使用的兼容参数。 |
