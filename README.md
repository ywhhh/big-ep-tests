# 大ep测试

在 Ascend 950DT 上运行 Kimi K3.1 Pro、GLM-5.3 和 DeepSeek-V4.1-Flash 的 DeepGEMM-Ascend MegaMoE 单算子测试，并用 HBM 读带宽限制工具观察带宽变化对耗时的影响。

- [Kimi K3.1 Pro EP64 Decode 完整测试流程](serving/kimi-k31-decode/README.md) 包含 4 机 64 卡部署、模拟 KV 和假权重、2T 读限速、72 GiB 容量模拟及[六组实测结果](serving/kimi-k31-decode/results/README.md)。
- [MegaMoE 部署指南](megamoe/README.md) 包含镜像导入、单机 8 卡启动和计时口径。配套离线包位于同目录。
- [HBM 带宽限制工具及使用方法](bandwidth/README.md) 包含编译、查看设备、干跑、限速、实测和恢复流程。作用对象是 NPU 的 HBM 读带宽。
- [HBM 容量预占工具 memlimit](memlimit/README.md) 支持按目标空闲量或固定容量预占多卡 HBM，提供预演、查询、手动释放和定时释放。

在仓库根目录编译带宽工具并检查设备：

```bash
make -C bandwidth
bandwidth/bwlimit list
bandwidth/bwlimit apply --devices 0 --limit 1024 --dry-run
```

测量 EP8 时，先在原配置下运行一次，再对参与测试的所有卡施加相同限制并重复相同 workload。测试后从同一 state 目录恢复原配置。每种条件都保留每卡 token 数和 `median_us`。
