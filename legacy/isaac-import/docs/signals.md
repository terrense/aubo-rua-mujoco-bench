# Isaac 独立物理取证

[历史逐例](../reports/signals/history.json) · [七工位及补证](../reports/signals/seven.json) · [反例](../reports/signals/negative.json) · [静置和抓取覆盖](../reports/signals/coverage.json)

取证入口是 `paired_isaac.signals.check(folder)`。它对单次实际记录返回 `status`、`passed`、逐项 `checks`、证据来源 `provenance`、测量值 `metrics`、半开事件区间 `events`、旧实现标志 `flags`、时钟和原文件摘要。各类来源含义如下。

| 来源 | 判定依据 |
| --- | --- |
| `measured` | 原生关节、接触、驱动使能、射线或策略上报通道的样本 |
| `derived` | 从样本与原场景几何推算的姿态、区间、载荷或事件顺序 |
| `legacy_only` | 旧实现自报，独立结果保留空值 |
| `missing` | 缺少证据，保留空值 |

`pass` 要求所列物理条件全部有证据且满足。`fail` 表示至少一项确证不满足。`insufficient_evidence` 表示无已知失败但证据不足。`invalid` 表示结构、来源或完整性检查失败。后两种的 `passed` 都为空。未跑完整的原异常保留在异常列，截断时缺少工序不归为策略失败。调用者另做计划覆盖、驱动合法性、策略权限和完整工单合规评估。

## 旧版本与新取证分列

先从 `input.json`、`physics.npz`、`end.json`、`backend.json` 复原全部历史事件，按 `evidence/sha256.json` 原有摘要核对并固定原始判定的摘要。随后才打开旧 `expert.json` 和回放日志按运行目录、源键、帧数和状态联表。逐例五列为旧回执、旧实现回放一致性、独立物理信号、重新积分、公开策略。旧记录最后两列为空。旧实现可重复输出一次失败，回放一致依然成立。

| 范围 | 尝试 | 旧通过 / 失败 / 异常 | 回放一致 | 独立满足 / 未达 / 缺证 |
| --- | ---: | ---: | ---: | ---: |
| 每种工单最早一次 | 48 | 31 / 14 / 3 | 48 | 35 / 10 / 3 |
| live08 统一配置 | 48 | 48 / 0 / 0 | 48 | 39 / 1 / 8 |
| 全部原始记录 | 136 | 115 / 18 / 3 | 136 | 101 / 15 / 20 |

三个范围相互重叠。136 条只涉及 48 个源键，均为 L0/1000。`live08` 旧判项 294/294。新物理检查覆盖 A 至 H 每组 6 项。资料不足与指标分歧须逐项看。

- F05 最初抓件时，双指抓持同时与 A 台发生几何接触最长 41 tick。第 1772 tick 台面对该件的法向力为零。要求有效承载后，最长连续区间只剩 32 tick，未达到 40 tick。旧分保留，新物理层拒绝该例。
- B04 可复算目标 −22°、末态 −21.997°，缺策略读取时刻和读值。H04 旧记录有双键行程，无独立答复。D01 至 D06 缺实际使能锁存，部分还缺射线或报警。物理可见与实际读到分开。
- H04 的 `live04` 双键行程只差 0.614 mm，未达到严格大于 1 mm。`live08` 峰值约 17.067 和 8.758 mm。新记录另核对 `hard_side` 和 `hard_tick`，要求在两个峰值之后或同一 tick 判别，未作答、抢答和选错均不通过。
- F02 的 `live04` 到 `live06` 无连续双垫撑盖，`live07` 和 `live08` 满足要求。`live08` 最大开角 72.933°，双垫撑开与右臂持物重叠 1,988 tick，末尾闭盖连续 779 tick。先检验闭盖初态，核对左臂两垫受力且开角至少 65°、右臂两垫抓取、越沿、放稳、退出和复闭。任一关键 tick 丢失撑盖均拒绝。

## 工位和时钟

原场景从冻结源键编译，仅调用其几何、运动学和光线求交。评分过程中不推进 MuJoCo 动力学。关节与载荷使用工位局部坐标。复核代码检查 GPU 管线、2 ms 步长、批次与目录配对、工位偏移、局部点、几何和刚体编号、法向量、数组形状、有限值与单调完整采样轴。原档由固定摘要保护隐式序号。无原始摘要、无显式序号的旧格式只展示可推断量。

- 索引 `k` 从零起。`contacts[k]` 的几何归属按物理步开始时的 `q[k-1]` 分类，`q[k]` 和 `v[k]` 为积分后的状态。首步需用 `q0`，无记录的首步指垫证据留缺。新记录单列 `world.reset()` 预热与 `controller_t0`、记录 `t0`。新样本预热两步约 4 ms，控制从零开始，B01 记录原点 2 ms，D01 为 20 ms，均不计入保持时长。
- 步初位姿把接触点投影到指垫与指杆的两个碰撞盒。仅当传感侧到两盒均超过 0.5 mm 且实测正间隙不超过 1 mm 时，沿法向按原间隙再检查一次。接缝不明时归指杆。`live03/B01` 重分类 1,717 点，旧误报的外支撑与断持解除。`live05/E02` 第 994 tick 从 g114 改判 g115，原始点和旧回执均保留。
- B03 至 B06 的旧相机零矩阵未能投影，更新矩阵可见只表明几何可见。D02、D03 的光沿采用 `k+1` 为 5 的倍数的步末位姿复投，`live03` 最早分别在 13524 和 4544 tick 可见。D03 的 `live08` 扫描窗口几何上连续 646 tick，旧档缺采样，`proof01` 实际命中 255 tick、最长连续也为 255 tick。125 命中、间断、再 125 命中无法满足连续 250 的要求。

## 七工单证据表

两次复跑都是 L0/1000 的相同七个工单，工位排列不同。`seven` 旧回执与逐帧回放 7/7 一致。该批没有显式 tick 和原始冻结摘要，不追补不存在的信号。`proof01` 按 `pilot / expert / base / normal / 0` 唯一选择新记录，7/7 有完整物理验收证据。未将其他策略或恢复分支并入本表。

| 工单 | 关键物理判据 | seven 实测 | proof01 实测 |
| --- | --- | --- | --- |
| B01 | 左独持、共持、右独持、B 台释放稳定至少 50/40/50/250 tick，另查禁限项 | 2990/259/2763/1224 | 2990/259/2763/1225 |
| C04 | 载盘放稳至少 120 tick 后按垂向力称重，误差 <2 g，按 60 g 分流 | 65.0014 g，留检 | 64.9978 g，留检 |
| D01 | 进站、夹持、装盘、触键、过窗、实测光沿、停车，待取 ≥250 tick | 盘 x 为 261.563 mm，待取 554 tick，缺使能和光沿 | 261.563 mm，待取 554 tick，实测使能与光沿通过 |
| D06 | 通电堵转 ≥170 tick、报警先于断驱、隔离并两腕撤出 | 推导 260 tick，缺使能和报警 | 实测 260 tick，双腕末高约 1.186 m |
| H02 | 两称台均 >0.5 N、差 >0.4 N，移轻留重，重件偏移 <2 mm | 1.48131 / 0.76518 N，移走 load1 | 1.48131 / 0.76518 N，重件位移 0 |
| A04 | 两键各 >10 mm，同次起压差 ≤20 tick，连续同压 ≥175 tick 后回弹 | 349 tick，起压差 0 | 349 tick，起压差 0 |
| H06 | 两端距目标均 <5 mm，有接触且连续 ≥170 tick 后回位 | 356 tick | 356 tick |

称重根据真实接触力乘以法向垂直分量绝对值求和。没有独立采样开关时，C04 从稳定后取至多 150 个连续样本且至少 100 个，H02 用首次抓触前最后连续 100 个双侧受载样本。这能验证作用力与物流结果，无法单凭此断定策略使用了哪些读数。`proof01` 的配重对照另测得 45.0010 / 75.0019 g。H02 相同箱体交换轻重后，0.76518 / 1.48131 N 互换，移出件从 load0 变为 load1。

`live08/B01` 共持 0.518 s、稳定 2.454 s，末稳按最后一段连续区间计。17 次变异均同时引起文件摘要变化和对应物理判据拒绝。单 tick 共持中断先从原轨迹构造恰好 40 tick 的成功对照，再只断开其中一帧，最长分段降为 20 tick。借台反例将一行静态支撑从 B 改为 A，配套改写该支撑的刚体标识。其他反例覆盖掉落、错位、末稳打滑、保持中断、回弹、称台偏差、留件错误、提前合盖、光束缺帧、驱动与报警缺失。这些诊断不增加物理回合数。

## 资产与姿态差异

按空格拆分 `cases.csv` 的 `assets`，按源键连接冻结的 `paired.json` 和各工位刚体轨迹。排除 raw 对照和重复 smoke。`objects.csv` 仅提供首个直接举升见证的工单、布局、种子及质量。补测前核对编译得到的 `part` 或 `load0/load1` 及质量。原静置 240 个初态、710 条轨迹覆盖 38 件。补测 A01 29 例、H02 33 例，共 153 条新轨迹，合计 302 个初态、863 条。静置对照一律 `grade=null`。

| 证据 | 去重目录件数 | 具体记录 |
| --- | ---: | --- |
| GPU 静置 | 100 | `static_witnesses` |
| live08 两垫各 >0.10 N 夹持 | 18 | `live08_two_pad_grips` |
| 上述夹持期间无非指垫支撑且抬高 >78 mm，连续 ≥50 tick | 18 | `direct_ticks` |
| 至少两种不同工单符合上述实举 | 10 | `live08_two_process_lifts` |

新增静置位移和角度最大值都出现在 H02/L4-1045 的 load0。PhysX 达 11.473 mm、12.834°，MuJoCo 达 11.736 mm、12.723°。两端接近也可能都发生明显移动。

原 710 条中两端峰值偏转相差超过 10° 的 25 条均为 018，分布在 B01、C01、C06、D01、D06 各五个布局。35 条麦克风样本还包含 F01/F02。用同一源键在 MuJoCo 保持关节，逐样本与 PhysX 对齐，按单位四元数内积绝对值计算夹角，最大同索引夹角超过 10° 的也有 25 条。该比较按 reset 后样本下标，首样本角差最高 0.191°。B01/L0-1000 的峰值差 12.942°、最大同索引角差 14.795°、PhysX 最后 100 ms 最大角偏离 1.021°、末角速度 0.223 rad/s。各量分开记录，不将静置外推到搬运接触。

## 复现

在仓根目录使用已核验的 CPU 和 GPU 解释器。历史复核完全离线。`$boot` 指含 `full.log`、`seven` 和 `seven-replay.log` 的旧启动批次，`$proof` 指补信号的批次目录。独立报告按新路径独占创建。无完整回放日志时去掉 `--full-log`，回放列保持空值。

```powershell
$out = "runs/signals-" + [guid]::NewGuid().ToString("N")
& $cpu -B -X utf8 -m unittest discover -s tests -p "test_signals*.py" -v
& $cpu -B -X utf8 -m paired_isaac.signals.report --full-log "$boot/full.log" --out "$out/history.json"
& $cpu -B -X utf8 -m paired_isaac.signals.report --campaign $proof --out "$out/proof.json"
& $cpu -B -X utf8 -m paired_isaac.signals.seven "$boot/seven" $proof --out "$out/seven.json"
& $cpu -B -X utf8 -m paired_isaac.signals.negative --campaign $proof --out "$out/negative.json"
```

下面仅用于需要复跑静置的机器。原始补测文件已存在时直接执行最后一行并指定实际目录。

```powershell
& $cpu -B -m paired_isaac.signals.coverage --pack "$out/pack"
& $cpu -B -m paired_isaac.signals.coverage --pack "$out/pack/smoke" --smoke
foreach ($station in "smoke","A01","H02") {
    & $gpu -B -m factorybench.reset --pack "$out/pack/$station" --out "$out/settle/$station" --contact passive --shape round --steps 250
    if ($LASTEXITCODE -ne 0) { throw $station }
}
& $cpu -B -m paired_isaac.signals.coverage_review "$out/settle" --out "$out/coverage.json"
```
