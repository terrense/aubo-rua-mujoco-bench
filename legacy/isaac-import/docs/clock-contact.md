# 单站跟时与麦克风接触验收

[实时步进诊断与同条件物理复核](step-performance.md) · [复现实验](paired.md) · [机器可读判定](../reports/paired/readiness.json) · [历史静置分歧](reset-onset.md) · [采集与回归摘要](../reports/paired/rt-verification.json)

## 结论

B01 单站夹持与交接通过。D01 全速和四分之一速未通过计时门槛。三种速率的物理信号均满足正常交付，全速和四分之一速的两条记录均不进入有效分母。恢复网格仍为 66/120，完整计时网格仍为 78/720。剩余 54 条属于剩余 642 条中的一部分。没有将本次注入延迟的压力试验计入无延迟规则网格。

每条记录完整保留物理步、公开请求和原始回执。单站、无渲染、GPU 管线、2 ms 物理步、32/8 求解器迭代配置不变。每次运行独占同一个 timing.lock。时钟判据按每次请求检查，任一请求超过 4 ms 或 50 步观测年龄便令该回合基础设施无效。继续保留对实际动作和物理量的判定，便于诊断。

## D01 为什么没有通过全速验收

以 L0/1000 的正常支路为例。公开反馈规则，共 48 轮预算，实际每次使用 23 轮。三档分别注入 12、24、36 ms 的人工等待，确保较慢档位至少有两步实际积分。这三次不估计模型速度，也不构成相同延迟下的速率因果对照。

| 仿真秒 / 墙钟秒 | 注入等待 | 等待中实际步数 | 超限请求 | 跟时中位数 | P95 | 最大 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 12 ms | 138 | 23/23 | 52.596 ms | 55.683 ms | 55.902 ms |
| 1/4 | 24 ms | 69 | 22/23 | 4.670 ms | 5.152 ms | 5.413 ms |
| 1/8 | 36 ms | 46 | 0/23 | 1.383 ms | 1.478 ms | 1.497 ms |

1. 工作线程在每个单站回合开始前建立。策略收到公开观测后，按单调时钟推进已到期的完整物理步。决策返回后仍要真实完成到期步，记录最后提交瞬间。单步起止与 Kit 侧的命令接收、PhysX 积分和 GPU 回读使用同一个 Windows 性能计数器。
2. 审计从原始纳秒计算等待步数和误差。到期步数等于策略返回前按速率折算的完整 2 ms 步数。跟时误差等于实际推进的仿真时间与从请求开始至动作提交的墙钟时间乘以速率之差的绝对值。每一步都要覆盖真实的 GPU 状态回读。禁止提前推进、重复、缺帧和用线程返回时刻冒充提交。保护或截止中断另记私有事件。即使控制回放证明是工艺联锁，时钟失效仍优先。
3. 全速每次需要 6 步。首个请求在第 80 步采样，第 86 步提交，误差 55.726 ms。等待中 138 个实测 PhysX 步的中位耗时为 7.026 ms，包含控制与回传后为 10.486 ms。最快的积分也要 5.486 ms。仅 6 次最快积分就要约 32.9 ms，而 12 ms 仿真时间加容许误差只有 16 ms。减少 Python 分配和合并 GPU 目标上传不足以弥补差额。
4. 另做 600 步无策略性能探针，前后各 300 步比较 world.step 与张量接口直接步进，未改变判据或在正式工单切换求解器。两个窗口的单步耗时中位数分别为 7.346 ms 和 7.076 ms。两个窗口串行，不能估计接口的纯因果影响。原来的 12 ms 试验跟时中位数为 63.277 ms，当时存在额外负载，不能将本次下降全归给改动。1/8 速只验证了这个开发起点，不能代替 1 倍速。

## 夹持期间的滚阻

旧版在第 k 步使用第 k−1 步支撑载荷计算力矩。夹爪初次碰到工件时，前一帧仍由台面正常承重，故出现一帧重叠。现在先按步初实际刚体姿态，把所有启用的指垫和麦克风碰撞段投影至工件坐标系。在分离距离的保守下界不大于 1.010 mm 时撤去本步外加滚阻。1 mm 来自两侧接触偏置，0.010 mm 为数值余量。包围盒会在接触前提前抑制力矩，代价单列。没有改前帧载荷、实际接触、质量、惯量、几何或 2.5 mm 力臂。该机制只覆盖 62 g 运输麦克风。

离线用八个角点重新投影，通过 q0 或 q[k−1] 正运动学校验指体位姿。重建上一步载荷、力矩、门控和实测接触。在接触时仍有外加力矩、丢失新门控信号或几何记录不一致，新增记录按基础设施异常处理。旧轨迹按原方法审计，未做追溯修饰。

| 同一采集版本 | 实际触垫步 | 触垫时非零滚阻 | 近场抑制原本非零的步数 |
|---|---:|---:|---:|
| B01 交接 | 6,565 | 0 | 14 |
| D01 全速 | 2,490 | 0 | 15 |
| D01 四分之一速 | 2,486 | 0 | 13 |
| D01 八分之一速 | 2,486 | 0 | 15 |

四条同版采集共 14,027 个触垫步，逐步检查均为零。全速及四分之一速的时间判定无效，两条记录仍可用于力矩诊断。B01 共持 259 步，B 台稳放 1,226 步。更早的一次 B01 单站采用改上传前的代码，也独立通过，不重复计入同版表。原 94 条动态记录的 78 个残余步仍保留。姿态差分存在局部正功，结果只能证明触垫期没有外加滚阻，不能推断所有子步都耗能或已经实机标定。

## 双端配对

复查时本机交换目录只有 Isaac 的 10 个已封存包。480 条早期记录与本轮 5 条独立记录均为 provisional，未读到可校验的共享协议或 MuJoCo READY。未配对 485 条，双端有效对 0。不能把压力测试、静置对照或历史 MuJoCo 专家通过用作同一策略的配对成绩。

新的合并表增加 first_observed_tick、first_observed_ms 和 channels。仅在协议、规格、策略、权限、预算、时钟和样本键通过核验的有效对上比较。独立保持区间按半开起止沿拆开，若相同起点的持续时长不同，首差定位在先结束的那一步。按通道核对公开传感器、请求、回执、设备、保护及观测年龄。仅移除传输 nonce，时钟通道比较实际观测帧龄。数值差是首个记录差别，不能直接认定为工艺超限或根因。缺少同构输入时列待补证据。

## 复现与续跑

先按 [运行说明](paired.md) 设置已有 CPU 和 GPU 解释器、许可及交换根目录。用新路径运行。当前设备预期 qualify-clock 返回 3 并阻止后续命令。每条试验都是单站独立进程。

```powershell
$id = [guid]::NewGuid().ToString('N').Substring(0,12)
$r = "runs/clock-$id"
& $cpu -B tools/paired.py qualify-clock --prepare-only --out "$r/plan"
if ($LASTEXITCODE) { throw "Probe manifest failed" }
foreach ($k in 'handoff','full','quarter','eighth') {
    & $cpu -B tools/paired.py run --gpu $gpu --manifest "$r/plan/$k.json" --out "$r/$k"
    if ($LASTEXITCODE) { throw "Acquisition failed $k" }
    & $cpu -B tools/paired.py regrade --run "$r/$k" --out "$r/grade-$k" --replay
    if ($LASTEXITCODE) { throw "Regrade failed $k" }
}
& $cpu -B tools/paired.py qualify-clock --handoff "$r/handoff" --full "$r/full" --quarter "$r/quarter" --eighth "$r/eighth" --out "$r/gate.json"
if ($LASTEXITCODE) { throw "Single-station validation blocked expansion" }
$sourceViews = @('runs/rf-proof','runs/rf-clock','runs/rf-delay','runs/rf-expanded-v4','runs/rf-poll')
& $cpu -B -m paired_isaac.remaining $sourceViews --out "$r/left"
if ($LASTEXITCODE) { throw "Invalid source views" }
foreach ($part in 'recovery','paused-extra','clock-extra') {
    & $cpu -B tools/paired.py run --gpu $gpu --manifest "$r/left/$part.json" --out "$r/$part"
    if ($LASTEXITCODE) { throw "Preserve incomplete batch $part" }
    & $cpu -B tools/paired.py regrade --run "$r/$part" --out "$r/grade-$part" --replay
    if ($LASTEXITCODE) { throw "Preserve incomplete regrade $part" }
}
```

在本机也可完全离线重做门槛复核与诊断页。已有旧采集要求相同版本的控制代码，不能在替换版本后把旧结果认作新代码实测。单站门槛返回 3 并不阻止只读查看失败。

```powershell
$id = [guid]::NewGuid().ToString('N').Substring(0,12)
& $cpu -B tools/paired.py qualify-clock --handoff runs/rt-handoff-02 --full runs/rt-wall-01 --quarter runs/rt-quarter-01 --eighth runs/rt-eighth-01 --out "runs/gate-$id.json"
& $cpu -B -m paired_isaac.diagnostic_view --gate "runs/gate-$id.json" --join runs/rt-cross-01/summary.json --out "runs/diagnostics-$id.html"
$bundles = (Get-ChildItem "$env:RFB_EXCHANGE/results/isaac" -Directory -Filter 'isaac-dev-20261228-*').FullName
& $cpu -B tools/paired.py check-contract
& $cpu -B tools/paired.py compare --isaac $bundles --out "runs/unpaired-$id"
if ($env:RFB_LOCAL_ADAPTER) {
    & $cpu -B tools/paired.py compare --isaac $bundles --adapter $env:RFB_LOCAL_ADAPTER --rejudge --out "runs/join-$id"
}
```

共享适配器必须按收到的合同核对，见[交换说明](exchange.md)。候选摘要锁定先于执行适配器。若对端字段或样本定义不同，保留拒绝原因，不能按同种子强行连接。

## 兼容性回归

旧版完整工艺联锁中止会用 exception 结束。第一次将计时校验合入历史重判时，错误地将 21 次物理中止判成基础设施异常，同时为早期指标增加了时钟字段。原始视图未被覆盖，第一次差异报告为 `runs/rt-old-recheck-01.json`。修正后，只有在物理判项未通过、异常与已知联锁吻合、步数完整、逐条控制及传感器回放一致时，才能将此种中止归为有效失败。时钟失效仍然优先。新时钟明细单列，保留历史指标含义。截断一帧、重放失败以及伪造时间不得借此重新进入分母。

最终使用同一份本地判据复核了 485 条记录。原 480 条的 13 个对照字段逐项一致。新增 5 条与首版视图相比有 3 条仅指标结构不同。早期 B01 的三个计时字段移出 metrics，两条计时无效的 D01 增补两个空的申报字段。所有记录的判项、事件、拒绝原因和结果一致。与本轮修正后的五份视图再比较，差异为零。详见[按文件列出的摘要与退出码](../reports/paired/rt-verification.json)。

## 本次核查记录

| PowerShell 操作 | 退出码 | 解释 |
|---|---:|---|
| `& $cpu -B tools/check.py` 和 `& $cpu -B tools/check.py --full --jobs 2` | 0 | 两次检查均完成。完整检查核验历史录像和轨迹。 |
| `& $cpu -B -m paired_isaac.usd_check $gpu` | 0 | 单独补验 CPU 环境缺少的 USD 依赖项 |
| `tools/paired.py run` 和 `regrade --replay` | 0 | 五次采集、控制回放完成。三条有效，两条跟时无效。 |
| `-m paired_isaac.consistency` | 1 → 1 → 0 | 初始 407 条差异，修正后只余 3 条指标结构差异，最终视图重放一致 |
| `tools/paired.py export`、`check-result` 和 `compare` | 0 | 本地结果包完整，未匹配记录逐例列出 |
| `tools/paired.py check-contract` 和 `qualify-clock` | 3 | 分别为共享协议未就绪、单站计时未通过 |

本地可打开 `runs/rt-diagnostics.html` 逐请求检查超限，或查看 `runs/rt-cross-01/differences.csv` 核对未配对原因。两者均由记录生成。单站任务上限未变。若未来达到计时门槛，按[历史单站耗时](paired-results.md)估算，534 个非零速条件每次约 207.76 秒，共 30.8 小时，已含 54 个恢复条件。其余 108 个暂停条件按五批估算另需 28 至 56 分钟。新硬件或新后端须重新测时，以上不包含调试、再验证、复判和录像开销。
