# bwlimit —— Ascend HBM 内存带宽限制工具

> 目标机器：Ascend 950DT（9582），驱动 25.1.rc2，CANN 9.2
> 实现方式：**厂商 DSMI QoS / MATA 硬件限速**（不是后台跑压力进程的软限速）
> 已验证：npu0 单卡闭环（apply → 测带宽 → restore → 复测），npu0+npu1 多卡 apply/restore

---

## 1. 它做什么

`bwlimit` 通过 DSMI 的 `dsmi_set_device_info(DSMI_MAIN_CMD_QOS, ...)` 写
**MATA（Memory Access Throttling / QoS）** 寄存器，把指定 NPU 的 HBM 读带宽限制到
`--limit` 指定的值；`restore` 把 apply 前保存的 MATA/GBL 原始配置写回
（除 driver 会自动加的 `<target>:` 名字前缀会归一外，其余字段逐字节一致）。

- 单卡：`--devices 0`
- 多卡：`--devices 0,1,2,3` 或 `0-7`；每张卡独立配置、独立 state 文件
- 恢复：`restore` 读取每卡的原始 48 字节快照并写回；进程被 kill 也能恢复
- 安全默认：`restore --force` 在无 state 时写回厂商默认（bwMax=4092, hardlimit=0）

典型用途：在 4T HBM 的 950DT 上模拟 2T / 1T / 512G 等低带宽环境，观察 kernel / 模型性能变化。

---

## 2. 架构

```
bwlimit (ELF, ~75 KB)
  │ 1. /proc/self/exe 解析自身目录
  │ 2. dlopen("<dir>/libbwqos.so")
  │ 3. dlsym("bwqos_main") 并调用
  ▼
libbwqos.so (核心逻辑, ~134 KB)
  │ CLI 解析 / 设备枚举 / state 保存与恢复 / 日志
  │
  │ dlopen("libdrvdsmi_host.so") + dlsym
  ▼
DSMI 驱动接口
  dsmi_get_device_count / dsmi_get_chip_info
  dsmi_get_device_info / dsmi_set_device_info
  │
  ▼
硬件寄存器：MATA 带宽水线 (bw_high) + 全局 QoS (fuse/retry)
```

和参考设计一致：**CLI 薄壳 + 核心动态库 + DSMI 下发**。区别是 `bwlimit` 直接
`dlsym` 了 `bwqos_main`，没有额外的参数编解码层；所有 QoS 结构体来自
`/usr/local/Ascend/driver/include/dsmi_common_interface.h`，二进制布局在运行时校验
（get 的缓冲区必须**正好 48 字节**，大于 48 会被驱动拒绝）。

### DSMI 命令编码（实测）

| 对象 | main cmd | sub cmd | 结构体 / 大小 |
|---|---|---|---|
| MATA target | `DSMI_MAIN_CMD_QOS` (13) | `(target << 8) \| 0` | `qos_mata_config` / 48 B |
| 全局 QoS | 13 | `3` | `qos_gbl_config` / 48 B |
| Master 映射 | 13 | `(master << 8) \| 1` | `qos_master_config` / 80 B |

`get` 和 `set` 使用同一个 sub cmd；`target` 是 MPAM ID，`0` 对应 `0:OTHERS` 默认流量类。

---

## 3. 构建

```bash
cd bandwidth  # 在仓库根目录执行
make                 # 生成 ./bwlimit 和 ./libbwqos.so
make check           # 只读/干跑自检，不写硬件
```

依赖：

- `gcc`（aarch64）
- `/usr/local/Ascend/driver/include/dsmi_common_interface.h`
- 运行时 `libdrvdsmi_host.so`（工具会用 `LD_LIBRARY_PATH`、`DSMI_LIB`、
  `$ASCEND_HOME_PATH/driver/lib64/driver` 等候选路径查找；不需要在编译期链接）

如果运行时报 `cannot load libdrvdsmi_host.so`：

```bash
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH
# 或
export DSMI_LIB=/usr/local/Ascend/driver/lib64/driver/libdrvdsmi_host.so
```

---

## 4. 快速开始（npu0）

```bash
cd bandwidth  # 在仓库根目录执行

# 1) 看设备与当前 QoS
./bwlimit list
./bwlimit show --devices 0 --target 0

# 2) 先干跑，确认要写什么
./bwlimit apply --devices 0 --limit 1024 --dry-run

# 3) 限到 1024 GB/s（约 1T）
./bwlimit apply --devices 0 --limit 1024

# 4) 用读带宽探针量一下（探针需要 torch_npu；工具本身不需要）
# 先激活本机已安装 torch_npu 的 Python 环境
ASCEND_RT_VISIBLE_DEVICES=0 python3 tools/bw_probe.py --mode read --seconds 3
#   或一条命令跑完 baseline → apply → 测量 → restore → 复测：
DEV=0 LIMIT=1024 DURATION=3 MODES="read add" ./verify.sh

# 5) 恢复
./bwlimit restore --devices 0
./bwlimit show --devices 0 --target 0
```

### 多卡

```bash
./bwlimit apply   --devices 0,1,2,3 --limit 2T
./bwlimit status  --devices 0,1,2,3
./bwlimit restore --devices 0,1,2,3

# 范围写法、全部设备
./bwlimit apply --devices 0-3 --limit 2048
./bwlimit apply --all --limit 1T
```

每张卡保存自己的 `state/devN.state`；`restore --devices 0,1` 只恢复这两张。

---

## 5. 命令参考

### `apply`

```bash
./bwlimit apply (--devices LIST | --all) --limit VALUE [options]
```

| 选项 | 默认 | 说明 |
|---|---|---|
| `--limit VALUE` | 必填 | 读带宽上限；`1024` / `1024G` / `2T` / `max`；纯数字单位是 GB/s（十进制） |
| `--target N` | 0 | MATA target / MPAM ID，0..63；0 = `OTHERS` 默认流量类 |
| `--bw-min VALUE` | 0 | `bw_low` 最小带宽水线 |
| `--hardlimit 0\|1` | 1 | **必须为 1 才真正限速**；0 = 只配置不强制（实测无效） |
| `--name NAME` | `others` | target 名字；驱动会存成 `<target>:<name>` |
| `--die-type N` | 0 | die 选择字段，默认 0 |
| `--granularity N` | 4 | MATA 带宽寄存器步长（GB/s）；请求值**向下取整**到 N 的倍数；`1` = 不量化 |
| `--tolerance N` | 4 | 读回校验允许的偏差（GB/s）；`0` = 必须完全一致 |
| `--fuse-mode N` | 2 | 全局 `mpamqos_fuse_mode`：0 平均 / 1 max / 2 replace；**实测 2 才能让 MATA 生效** |
| `--auto-fuse 0\|1` | 0 | 全局 `autoqos_fuse_en`，0 = 启用 auto QoS |
| `--retry A,B` | 120,146 | 全局低优先级 retry 水线；合法范围 64..146；**不要传 0**（参考文档记录会卡死 d2d） |
| `--no-gbl` | 关 | 只写 MATA、不写全局 QoS；实测通常不生效，仅调试用 |
| `--force` | 关 | 已存在 state 时先 restore 再 apply |
| `--dry-run` | 关 | 只打印计划，不写硬件 |
| `--keep-going` | 关 | 多卡时某张失败后继续；默认失败即回滚本次已成功的卡 |
| `--state-dir DIR` | `<工具目录>/state` | 原始配置快照目录 |

`apply` 的顺序：读取原始 MATA/GBL → **先写 state** → 写 GBL → 写 MATA → 读回校验。
任何一步失败都会回滚并删除 state。

### `restore`

```bash
./bwlimit restore (--devices LIST | --all) [--force] [--dry-run]
```

- 有 state：把 `mata_orig` / `gbl_orig` 两个 48 字节结构写回，然后删除 state
  （driver 的 `<target>:` 名字前缀会归一，其余字段逐字节一致）。
- 无 state 且 `--force`：写安全默认（MATA 4092/0/hardlimit=0/name=others；
  GBL 1/1/0/0/120/0）。
- 无 state 且无 `--force`：跳过并提示（不报错）。
- `restore` 是幂等的；重复执行只会提示 no saved state。

### `show` / `status` / `list`

```bash
./bwlimit list
./bwlimit show   --devices 0 --target 0
./bwlimit show   --devices 0 --all-targets        # 0..15
./bwlimit status --devices 0,1
./bwlimit status --all --json
```

`show` 读当前 MATA/GBL；`status` 额外显示是否有本工具保存的 state。

### `master`（可选，容器内通常只读）

```bash
./bwlimit master --devices 0 --master 10 --get
./bwlimit master --devices 0 --master 10 --mpamid 0 --qos 0 --pmg 255 --bitmap 0x1 --mode 0
```

master 映射用于把 SDMA/AIC/AIV 等流量路由到某个 MPAM ID。实测：

- AIC(10) / AIV(12) 默认已经是 `mpamid=0`，所以 AI kernel 的限速不需要改 master。
- 容器内 `dsmi_set_device_info(..., MASTER_CONFIG, ...)` 返回 **ret=17**（不允许），
  与 `npu-smi set` 在容器内被禁用一致。`--get` 可正常读。
- SDMA(13) 默认 `mpamid=255, mode=2`，可能部分绕过限速；如果工作负载大量走 SDMA，
  需要在宿主机上用 `qos_tool`/`npu-smi` 调整 master 映射。

---

## 6. 实测结果（npu0，2026-10-22）

探针：`tools/bw_probe.py`，256 MiB/张量，3 s；GB/s 为十进制。

| 配置 | read（纯读） | add（2读+1写） | copy（1读+1写） | fill（纯写） |
|---|---:|---:|---:|---:|
| 不限速（4092） | 3011 | 3169 | 3259 | 3573 |
| `--limit 2048` | — | 2328 | 2596 | — |
| `--limit 2000`（`2T`） | 1908 | 2270 | — | — |
| `--limit 1024` | **1033** | 1237 | 1396 | 2028 |
| `--limit 512` | — | 627 | 714 | — |
| `--limit 1024 --hardlimit 0` | — | 3231（无效） | 3243（无效） | — |
| restore 后 | 3011 | 3169 | 3259 | 3573 |

结论：

1. **`bw_high` 最直接对应“读带宽”**：纯读探针在 1024 配置下实测 **1033 GB/s**
   （+0.9%），与参考文档里 `ascend-dmi d2d` 的 ~1036 一致。
2. 混合/写负载会超过配置值：`add` 约 1.2×，`copy` 约 1.4×，`fill` 约 2×。
   原因是写路径有独立水线/请求槽位，`hardlimit` 主要卡住读侧。
3. 若要对某个具体工作负载做“总带宽上限”，先用 `tools/bw_probe.py` 测它的
   read/write 比例，再按上表反推一个更低的 `--limit`；工具本身不猜测负载组成。
4. `hardlimit=0` 时 MATA 只写配置、不强制，带宽完全不变；**限速必须 `hardlimit=1`**。
5. `--limit 4092` 等于厂商“不限速”值；要彻底恢复请用 `restore`（它会写回原始配置）。

### 硬件粒度（重要）

`bw_high` 寄存器步长是 **4 GB/s，向下取整**（本机实测）：

| 请求 | 实际写入/读回 |
|---:|---:|
| 1001 / 1002 / 1003 | 1000 |
| 1004 / 1005 | 1004 |
| 1637 / 1638 / 1639 | 1636 |
| 1640 | 1640 |
| 2046 / 2047 | 2044 |
| 4090 / 4091 | 4088 |
| 4092 | 4092（厂商 max） |

因此 `--limit 1638` 会成功写成 **1636**，而不是失败：

```bash
./bwlimit apply --devices 0 --limit 1638
# [dev 0] note: hardware granularity 4 GB/s: requested limit=1638 ... -> applied limit=1636
# [dev 0] applied: target=0 limit=1636 GB/s (requested 1638) ...
```

旧版本（无量化）会在这里报
`read-back verification failed (wanted 1638/1, got 1636/1); rolling back`；
更新后自动向下量化。工具默认：

- `--granularity 4`：先向下量化，state 里记录 `limit=1636` 和
  `limit_requested=1638`；`status` 会显示两者。
- `--tolerance 4`：读回与目标差 ≤4 GB/s 视为成功（防止不同驱动版本的舍入差异）；
  `--tolerance 0` 可要求完全一致。
- 若其他平台寄存器更细，`--granularity 1` 关闭量化。

### 恢复验证

```
apply 1024 → read 1033.1 → restore → read 3010.7   （npu0）
apply 2T   → read 1908.0 → restore → read 3008.3   （npu0）
apply 2048 on 0,1 → 两卡 state 均生成 → restore → 两卡 MATA/GBL 均回到原值
```

---

## 7. state 与崩溃恢复

`apply` 在写硬件**之前**创建：

```
state/dev0.state     # 文本；mata_orig/gbl_orig 是 96 个十六进制字符
state/dev1.state
```

内容示例：

```
BWLIMIT_STATE_V1
device=0
target=0
limit=1024
bw_low=0
hardlimit=1
die_type=0
name=others
applied_at=2026-10-22T15:45:26+0800
mata_orig=00000000fc0f0000...
gbl_orig=0100000001000000...
```

如果 `apply` 或终端被 `kill -9`：

```bash
./bwlimit status --devices 0      # 看 state 是否还在
./bwlimit restore --devices 0     # 用保存的原始结构恢复
```

如果 state 文件也丢了，`restore --force` 写安全默认（4092 / hardlimit=0）。

---

## 8. 语义、限制与注意事项

1. **这是硬件水线，不是精确整形**。`bw_high` 是 MATA 的读侧上限，实测纯读误差
   <5%，但混合读写会超出；不要把它当成“总带宽精确等于 N”。
2. **卡级生效**：写的是整张卡的 QoS 寄存器，会影响该卡上所有进程/租户。
   跑之前确认卡空闲；共享机器上不要在有别人作业时 apply。
3. **不持久化**：参考文档确认重启后寄存器回默认值；`restore` 只是为了不重启就恢复。
4. **容器权限**：本机 `npu-smi set` 在容器内被禁止；DSMI 的 **MATA/GBL 写可用**，
   master 写返回 17。工具在容器内能完成限速/恢复。
5. **默认 target 0**：`0:OTHERS`。如果你的业务流量被打了别的 MPAM ID，
   用 `--target N` 或先 `show --all-targets` 找到对应 target。
6. **`--retry` 不要填 0**：合法范围 64..146。默认 120,146 是实测安全的组合。
   参考文档记录过 `--retry=120,0` 导致所有卡 d2d 卡死。
7. **driver 会归一化部分 GBL 字段**：apply 后 `show` 可能看到
   `auto_fuse_en=1 / retry_stop=0`（即使传了 0/146），但 `fuse_mode=2` 会保留，
   限速已生效；`restore` 仍会把 apply 前的原始 GBL 写回。
8. **恢复优先**：实验结束、脚本异常、Ctrl-C 后都执行一次
   `./bwlimit restore --devices <list>`；`verify.sh` 已用 trap 自动恢复。
9. **驱动路径**：工具内部会 dlopen 驱动库；新 shell 若没有 `LD_LIBRARY_PATH`，
   工具会尝试 `/usr/local/Ascend/driver/lib64/driver` 等绝对路径。仍失败时设 `DSMI_LIB`。

---

## 9. 目录

```
bandwidth/
├── bwlimit                 # 薄壳 ELF（dlopen libbwqos.so）
├── libbwqos.so             # 核心：CLI + QoS 逻辑 + state
├── Makefile
├── README.md
├── verify.sh               # apply → 测量 → restore → 复测
├── state/                  # 运行时 state（每卡一个 devN.state）
├── src/
│   ├── bwlimit.c           # 薄壳
│   ├── bwqos.c             # CLI / apply / restore / show / status / master
│   ├── qos_dsmi.c          # DSMI dlopen + QoS get/set 封装
│   └── qos_dsmi.h
├── tools/
│   └── bw_probe.py         # read / add / copy / fill 带宽探针
└── tests/
    └── (保留给后续回归用例)
```

---

## 10. 快速排障

| 现象 | 处理 |
|---|---|
| `cannot load libdrvdsmi_host.so` | 设 `LD_LIBRARY_PATH` 或 `DSMI_LIB`；确认 `/usr/local/Ascend/driver` 存在 |
| `get MATA ... ret=65534` | target 超出平台支持范围；用 `show --all-targets` 看可用 target |
| `apply` 成功但带宽不变 | 确认 `--hardlimit 1`；确认 `--fuse-mode 2`；确认没有 `--no-gbl`；确认测的是 read 路径 |
| `master ... ret=17` | 容器内 master 寄存器只读；到宿主机用 `npu-smi`/`qos_tool` 配置 |
| `ret=17` 出现在 MATA/GBL | 检查是否 root、驱动是否正常、容器是否限制；`npu-smi info` 是否健康 |
| 恢复后名字变成 `0:0:others` | 已在 1.0.0+ 中处理（写回时剥离重复前缀）；重新 apply/restore 一次即可归一 |
| `wanted 1638, got 1636` | 1.0.1 起按 4 GB/s 粒度自动向下量化；旧版本升级/重新 `make` 即可 |
| 设备卡死/超时 | 立即 `restore --devices N`；再 `npu-smi info` 看健康状态；等 HBM 回基线 |
