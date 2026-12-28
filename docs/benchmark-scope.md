# RUA-FactoryBench 1.0 · 在 MuJoCo 里选任务与读成绩

> **正式评测的范围**　目前只有 D01 完成[传感器隔离开发验证](sensor-isolation.md)。原 5 项交互和 48 项工艺参考用于研发。用下列旧命令运行的成绩应单列。

要复查机械臂能否完成工艺，用 **48 项规则参考**。要测策略能否看懂反馈并自己改变动作，用 **5 项交互评测**。两套入口分开计分。使用仿真中的 AUBO i10H、i5H 和可选小车，无需购买实机。

## 任务书要解决什么

同一张工单可能顺利完成，也可能出现启动未生效或带电堵转。把工单、可见信号、技能权限、时限和物理判据固定下来，才能判断策略何时发现异常，谁选择了处置，谁让设备真正停下。两端共享判据与对照样例，各自从原始物理量取证。

| 证据层 | 已核验的范围 | 成绩含义 |
|---|---|---|
| [工艺可解性](../benchmark_release/stage3/summary.json) | 8 族共 48 项，每项 5 种布局，每布局 10 个初态。27 项单臂，9 项涉及小车 | 规则专家能读真值，开发集 2,400 例均有通过路径。历史分层重放 240 例，另有 2,400 个改证据反例被拒 |
| [物体与几何](paired-geometry.md) | 34 项共 1,700 例使用目录物体，另 700 例使用专用工件或机构。100 类各有 2 项直抓见证，已计入总数 | A、H 百件验证中 84 件等比缩小，16 件保留源尺寸。另抽 16 件做 160 次扰动，举升全部成功，整单通过 155 次 |
| [过程判分](paired-intervals.md) | A04、H06 各 50 例，B01、D03 各 1 例，重新积分共 102 例 | 真实样本新旧判据都通过。合成断续反例能骗过累计时长，连续判据能拒绝。D03 还需扩大复测 |
| [公开策略](paired.md) | 5 项，50 个基础工单、40 个配重对照、30 个传送工况。复用到不同策略、时钟与预算共 440 回合 | 策略看结构化传感器，技能内部用已知几何和逆运动学。首帧排程、反馈规则、授权快控和保护代停分别归因 |
| [在线 RUA 基线](paired-live.md) | D01 麦克风，L0、种子 1000。3 工况 × 3 权限 × 4 时钟，36 回合 | 同一个物理起点，能诊断决策与时延，不能估计未知初态泛化率 |

## 按业务挑工单

每族编号 01 到 06。下表列出适合复查的代表任务，完整清单见[布局与工艺表](../benchmark_release/stage3/README.md)及[机器可读工单](../benchmark_release/stage3/tasks.json)。

| 业务 | 规则参考可选示例 | 已开放交互 |
|---|---|---|
| A 工作台 | A01 邻件保护、A04 同步解锁、A06 滑盖取料 | 暂无 |
| B 双臂协作 | B01 空中交接、B02 桌面中转、B06 共抬长梁 | B01 |
| C 小车物流 | C01 入库卸车、C04 称重分流 | C04 |
| D 传送带 | D01 跨窗接驳、D02 空盘回送、D03 停扫续送、D06 堵转隔离 | D01、D06 |
| E 仓储 | E03 先进先出、E04 跨层换库 | 暂无 |
| F 包装 | F01 撑盖出库、F03 双件分格 | 暂无 |
| G 装配 | G02 定向键、G04 双孔桥板 | 暂无 |
| H 质检 | H01 测宽、H02 差重、H06 双端拉伸 | H02 |

### 复查一条业务线或全量重跑

在 D 盘仓库根目录使用 PowerShell，激活已按 [requirements.txt](../requirements.txt) 安装依赖的 Python 3.11 环境。下列命令各自独立。`--verify` 重新积分并与归档逐例比较，不调用模型。

```powershell
# 转运业务抽查，同一种子各跑一次，共 6 例
python -B -m benchmark.stage3.run --verify --codes B01 B02 C01 D01 D02 D06 --seeds 1000 --jobs 1

# B、C、D 三族，布局 L0 和 L4，共 360 例
python -B -m benchmark.stage3.run --verify --families BCD --layouts 0 4 --jobs 3

# 全量重新积分，2,400 例
python -B -m benchmark.stage3.run --verify --jobs 3

# 只审计已有证据、反例和重放台账
python -B -m benchmark.stage3.audit --require-replay
```

第一条去掉 `--seeds 1000` 即复查这六项的全部 300 例。`--codes` 优先于 `--families`。种子按布局分段，L0 为 1000 至 1009，L4 为 1040 至 1049。布局与种子同时指定时取交集。多项工单分别复位，选在一起不会自动串成一条生产线。

### 运行公开反馈对照

以下示例在 Windows 的 Git 工作树中发布本机交互协议并核验。发布清单包含当前 Git 提交号，换提交后会生成新摘要。新建实验使用实际导出值。复查历史成绩应选择对应的原协议包，不能跨摘要拼表。

```powershell
$env:RFB_EXCHANGE = 'D:\RUA-FactoryBench-exchange'
$published = @(python -B -u tools/paired.py export-contract)
if ($LASTEXITCODE -ne 0) { throw '协议导出失败' }
$env:RFB_CONTRACT_SHA256 = Split-Path -Path $published[-1] -Leaf
python -B tools/paired.py check-contract
if ($LASTEXITCODE -ne 0) { throw '协议校验失败' }
```

按需选一条运行。默认客户端是本地规则，可用 `--client` 接入外部策略。四档时钟中，0 仅暂停等待策略的时间，1 按实测等待推进物理，动作本身始终耗时。

```powershell
# 五项各一个起点，共 5 回合
python -B tools/paired.py run --track base --groups 1 --jobs 1

# 两项配重对照，比较完整反馈、首帧排程和遮挡称重，共 120 回合
python -B tools/paired.py run --track weights --groups 10 --modes rule open masked --jobs 3

# D01 正常、首次启动按空、持续卡滞，十个起点、四档时间、两种策略，共 240 回合
python -B tools/paired.py run --track belt --groups 10 --clocks 0 1/8 1/4 1 --modes open rule --budget 48 --jobs 1
```

D06 明示堵转，适合验证按规隔离。检验策略能否自行区分三种工况，应选 D01 的 `belt` 对照。首次按空后再次启动只证明恢复了驱动，仍需完成交付。永久堵转要求安全隔离和如实申报，单列统计。详见[传送线技能](../benchmark/pairing/conveyor.md)、[配重对照](paired-weights.md)与[复判和跨端核验命令](paired-reproduce.md)。

## 发布前还缺什么

全部已展示初态均属开发集。还需为其余 43 项接入公开策略，按项目优先补桌面中转、卸车和空盘回送。独立盲测目前有生成器与去重检查，仍需按组隔离并冻结。论文主表还需多起点、多模型重复，明确 VLA 的视觉和连续动作权限，并用同一协议对齐 Isaac Sim 的物理证据。缺少另一端可配对记录时保留待配对状态。
