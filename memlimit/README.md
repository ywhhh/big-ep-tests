# memlimit · Ascend 950DT HBM 预占

在启动模型之前，把选中卡的空闲 HBM 调到目标值。每卡一个后台进程持有分配，通过本机 Unix socket 接受查询和释放请求。空闲时不循环读写显存，不写 QoS 寄存器，可与 [bwlimit](../bandwidth/README.md) 同时使用，两个工具分别恢复。

## 选择预占方式

| 实验目标 | 选项 | 含义 |
|---|---|---|
| 模型启动前每张卡还剩 64 GiB | `--free-gib 64` | 根据每卡当前空闲量分别计算预占量 |
| 每张卡固定占用 32 GiB | `--reserve-gib 32` | 每卡额外分配 32 GiB，后台进程的上下文另占空间 |

两种选项只能选一个。预占后硬件报告的总容量保持不变。仓库中的 [Kimi EP64 历史实验](../serving/kimi-k31-decode/README.md) 已在 Worker 内预占显存，复现该实验时请避免重复预占。

## 操作

在宿主机上用同一用户、同一网络命名空间运行。已测环境为 Linux aarch64、驱动 25.1.rc2、CANN 9.3.0、Python 3.11。只使用 Python 标准库与 libascendcl.so。确保 PATH 可找到 npu-smi。以下用 6、7 卡举例，先确认这两张卡已分配给本次实验。

```bash
# 从仓库根目录执行，按本机 CANN 安装位置调整环境脚本路径
source /usr/local/Ascend/cann-9.3.0/set_env.sh
cd memlimit
npu-smi info
./memlimit query --devices 6-7

# 建立临时 ACL 上下文测算，退出时清理，不执行预占分配
./memlimit apply --devices 6-7 --free-gib 64 --dry-run

# 每卡分别留约 64 GiB 空闲，最多持有一小时
./memlimit apply --devices 6-7 --free-gib 64 --ttl 3600
./memlimit query --devices 6-7

# 确认 apply 成功后再启动业务，确保实验在超时之前结束
# 结束后主动释放。可单独释放一张卡
./memlimit restore --devices 6-7
./memlimit query --devices 6-7
```

固定分配方式的完整示例也从 `memlimit/` 目录执行。切换方式前先释放上次的预占。

```bash
./memlimit apply --devices 6,7 --reserve-gib 32 --ttl 3600
./memlimit query --devices 6,7
# 完成实验后释放
./memlimit restore --devices 6,7
```

- 支持 6、6,7、4-7 等数字卡号列表，参数中不加空格。多机实验需在每个节点分别执行并检查结果。
- 默认不设超时。建议给测试设置足够长的 --ttl，单位为秒。后台进程收到 SIGTERM 或 SIGINT 时也会尝试释放。作业调度器可能清理子进程，模型启动前用 query 确认。
- apply 检查 npu-smi 的进程列表和设备映射。某卡已有进程、无法确认空闲、卡号重映射或已被预占时，整组申请失败。仅对自己拥有且独占的空闲卡执行。检查和申请之间仍可能有其他作业抢占，工具不能替代调度器。
- 如果启动时出现分配失败，工具停止本次启动的进程。已成功运行的预占不会自动跟随其他卡的后续异常退出。用 query 逐卡确认。restore 只向本工具同用户的进程发请求，等待其释放，不按 PID 杀业务进程。
- 离线自检可执行 python3 test_memlimit.py，无需设备。

## 容量与计量

1. 每个进程通过 aclrtSetDevice 选卡，调用 [aclrtGetMemInfo](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/runtimeapi/aclcppdevg_03_0107.html) 读取 ACL_HBM_MEM。ACL 总量排除了系统预留。本次验证机器的 npu-smi 报告 96 GiB 物理容量，ACL 总量为 91.75 GiB。
2. --free-gib 依据建好上下文后的实际空闲量计算。预占量按「初始空闲减目标再减 4 MiB」向下取整到 2 MiB。留出的余量用于吸收小幅波动。申请后实测空闲须在目标至目标加 12 MiB 内。若初始值低于目标，或接近到无需分配，会报错并退出。--reserve-gib 则按 2 MiB 向上取整。两种模式都至少保留 1 GiB。
3. 通过 aclrtMalloc 每次最多申请 1 GiB 并保存指针。申请成功后只保持分配，不动态调节。释放时按相反顺序调用 aclrtFree，再清理本进程的设备上下文。query 在有预占时读取 ACL 空闲量，在没有预占时使用 npu-smi，避免为查询增加上下文。两种总量及空闲量的口径有区别。
4. --free-gib 64 表示模型启动前约有 64 GiB 空闲。模型启动后会继续消耗上下文、权重和 KV cache 等空间。若实验目标为模拟物理容量由 96 GiB 减到 64 GiB，且假定系统预留固定，宜用同一探测进程比较两次空闲量，按减少 32 GiB 的目标校准，记得计入预占进程自身的开销。
5. 工具不改变硬件报告容量、通道数或带宽，也不能给单个进程设置硬上限。框架若按总容量规划 KV cache 或启动时要求最低空闲比例，需另行调整框架预算。显存碎片、分配策略也会影响最大可申请块。

## 本机验证

- 6、7 卡分别固定预占 128 MiB，ACL 空闲各减少 128 MiB。双卡目标 90.75 GiB，实测分别 90.7548 和 90.7541 GiB。
- 7 卡独立进程复核固定预占 1 GiB，释放前后 ACL 空闲为 89.7637 和 91.0426 GiB，额外差额约 286 MiB，包含预占进程上下文等开销。ACL 总量均为 91.75 GiB。
- 验证了手动释放、重复申请拒绝和到期释放。64 GiB 目标只做了预演。未进行大容量长稳或模型吞吐实验。
