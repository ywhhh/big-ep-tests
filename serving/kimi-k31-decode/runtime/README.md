# 运行环境与假权重准备

从测试目录运行下列命令。四台机器使用同一套共享文件时，只需准备一次。原始环境为 AArch64、Python 3.12.13、CANN 9.3.0.P257、vLLM 0.34.0 和 vLLM Ascend `0.1.dev1+g7dcdb690c`，含 A5 原生算子。无卡自检读取的 PyTorch 为 `2.10.0+cpu`，torch-npu 为 `2.10.0.post7`。容器需要与宿主驱动兼容，并已提供 PyTorch、torch-npu、Triton、vLLM CLI 及插件的安装元数据。这里不提供镜像、原生库或模型文件。

## 准备

`WORK` 为共享工作目录的绝对路径，首次运行需没有同名产物。`PLUGIN` 指向原镜像内含 `vllm_ascend/` 的已构建目录。可在带 Git 的镜像内运行准备脚本，也可在宿主上读取同一份镜像的解包目录。镜像内原路径为 `/vllm-workspace/vllm-ascend`。对于 Apptainer 镜像，在宿主上先提取插件。

```bash
mkdir -p "$WORK/image-source" "$WORK/tmp"
export TMPDIR="$WORK/tmp" APPTAINER_TMPDIR="$WORK/tmp" APPTAINER_CACHEDIR="$WORK/apptainer-cache"
apptainer exec --contain --cleanenv --bind "$WORK/image-source:/export" "$IMAGE" \
    cp -a /vllm-workspace/vllm-ascend/vllm_ascend /export/
export PLUGIN="$WORK/image-source"
python3 -B runtime/prepare.py --work "$WORK" --plugin "$PLUGIN"
```

如果使用的是原始 SquashFS 文件，也可以改用下列步骤。两种方式只执行一种。

```bash
mkdir -p "$WORK"
unsquashfs -d "$WORK/image-source" "$IMAGE" vllm-workspace/vllm-ascend/vllm_ascend
export PLUGIN="$WORK/image-source/vllm-workspace/vllm-ascend"
python3 -B runtime/prepare.py --work "$WORK" --plugin "$PLUGIN"
```

脚本只依赖 Python 标准库和 Git，会复制一份插件并在副本上执行 `git apply`。脚本检查原插件及修改后 20 个文件的 SHA256。直接替换插件版本可能改变算子或分组行为。遇到哈希错误请检查输入版本，不要跳过校验。

- vLLM 来自 [PyPI 0.34.0](https://pypi.org/project/vllm/0.34.0/) 源码包，对应提交 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。提取 Python 包和许可，沿用镜像的 Ascend 原生库。
- localTP 取自 [vLLM Ascend PR #21624](https://github.com/vllm-project/vllm-ascend/pull/21624) 的 18 个插件文件差异。测试使用的 PR head 为 `7b104820ad721c368b962dbbb03f5adc17f81992`。移植时只调整了 worker 中已有的 V2 条件判断所在的一行补丁上下文。脚本会检查调整后的补丁摘要。
- 主模型取自 [Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp](https://www.modelscope.cn/models/Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp)，只用量化描述、分词器、配置和处理器等 12 个文件。草稿模型使用 [Inferact/Kimi-K3.1-Pro-DSpark-preview](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark-preview) 的 `config.json`。文件名与 SHA256 见 `manifest.json`。启用 `trust_remote_code` 前请审查模型目录中的 Python 文件。
- `load_format=dummy` 由引擎创建参数。主模型仍执行 93 层，草稿模型 5 层。无须下载 safetensors。结果用于性能和显存分析，不能验证生成质量。

受限网络下，先在有访问权限的环境保存上述材料。PR 文件列表使用 GitHub API 的 JSON 输出，需包含所有文件与各文件的补丁。离线模式需同时传入下列四个参数，目录可含多余文件，脚本只复制清单中的文件。

```bash
# 在可联网的环境获取所用 PR 的文件列表
curl -fLsS 'https://api.github.com/repos/vllm-project/vllm-ascend/pulls/21624/files?per_page=100' -o "$INPUT/21624.files"

# 在测试环境使用已保存的四项输入
python3 -B runtime/prepare.py --work "$WORK" --plugin "$PLUGIN" \
    --sdist "$INPUT/vllm-0.34.0.tar.gz" --pr-files "$INPUT/21624.files" \
    --target "$INPUT/target" --draft "$INPUT/draft"
```

## 补丁与容器挂载

`decode.patch` 针对本基准接入模拟 KV 的物理页布局、调度器活动页统计、Worker 显存采集和 API 绑卡。仅在此次基准的容器中挂载这些代码。启用 72 GiB 时在创建 API 子进程前限制可见设备，并在进程中使用逻辑设备 0。144 GiB 使用最初的进程内绑卡方案。两组启动参数和 API 绑卡方式都发生变化，比较带宽时请固定容量。

| 工作目录产物 | 容器位置 |
|---|---|
| `conf/target`、`conf/draft` | `/bench/conf/target`、`/bench/conf/draft` |
| `runtime/vllm-0.34.0` | `/bench/runtime/vllm-0.34.0` |
| `src/ported/vllm_ascend` | `/vllm-workspace/vllm-ascend/vllm_ascend` |
| 可选的 `runtime/vendor` | `/bench/runtime/vendor` |

历史镜像的 NumPy 与 SciPy 存在多份文件叠加，使用镜像内 wheel RECORD 导出了 NumPy 1.26.4 和 SciPy 1.13.1。复现原镜像时，在镜像内运行 `python3 -B runtime/vendor_from_image.py --work "$WORK"`，需将工作目录以可写方式挂载，并在同一解释器中能访问相应 wheel 的元数据。依赖已经一致的镜像可跳过这一步。

## 启动前自检

使用上层 `container.sh` 的挂载及环境设置。每个测试节点各执行一次。多机并行时给每台机器指定独立的检查输出目录。CPU_ONLY 模式不映射 NPU 设备，自检会导入框架相关模块，不启动推理服务。

```bash
CPU_ONLY=1 bash container.sh "$WORK/check-$NODE_RANK" python3 -B - < runtime/verify.py
```

无卡自检显示版本、路径、`DecodeBenchConnector`、位置接受率 `[1, 0.7, 0]` 和源码语法校验结果。导入模型及 Runner 会让 Triton 查询设备架构，无卡模式只编译检查这三个模块。要进一步验证设备侧导入，在已确认独占且空闲的节点执行下列命令。完整多机通信和模拟页写入还需服务启动和请求验证。

```bash
bash container.sh "$WORK/check-device-$NODE_RANK" python3 -B - --with-device < runtime/verify.py
```
