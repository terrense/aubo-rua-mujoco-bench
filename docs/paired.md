# Isaac 2.0 开发实验复核

[实时步进诊断与同条件物理复核](step-performance.md) · [后续单站跟时与触垫滚阻复核](clock-contact.md) · [双端静置分歧](reset-onset.md)

[本次实测结果](paired-results.md)和[运行台账](../reports/paired/ledger.json)列出实际执行范围、未跑条件及失败记录。入口为 `tools/paired.py`。[证据审计](signals.md)、[公开技能](skills.md)、[麦克风](mic-transfer.md)和[协议交换](exchange.md)分别说明细节。这套代码在 v0.2.1 之外运行，旧入口、归档与版本锁保持不变。

## 证据边界

基线为 `d86f5886f9c66f6ce7fab74f0701491116a20c76`，上游为 `15fba868c0e4b7fa2c0e06efd31204012a0e62e4`。开始时 main 工作树干净。两个解释器分别承担几何、控制与 CUDA 仿真。所有动力学积分来自本机 Isaac Sim 5.1.0.0 和 PhysX。CPU 中 MuJoCo 的运动学、几何射线和控制逻辑不负责积分。旧静置保持的独立对照单列。无实机或付费推理调用。

从输入、末态、测量矩阵和后端声明先重建物理，再读旧回执。表中旧版“回放通过”指控制指令逐步一致，失败轨迹也可一致。物理独立判分检查任务要求的事实，公开合规还要检查动作权限、时限、申报与接管。缺传感器不能由成功回执补齐。原始逐例结果见 [历史表](../reports/signals/history.json) 和 [七项对照](../reports/signals/seven.json)。所有 2,400 个源键、公开 5×2 样本和本次新运行都是开发数据。

工位统一用右手系、Z 向上、m/kg/s/rad/N、四元数 WXYZ。自由体位置与线速度在局部工位坐标系，角速度按刚体局部表达，滚阻日志角速度为世界系。以场景关节和工具几何的局部变换定义工具系。原始世界坐标减 `offset_m` 回到工位。触点属于步初，q/v 为步末；其中 k 表示区间 [k,k+1)，首次决策可见的是已完成 t 步后的 t−1 号样本。仿真每步 2 ms，复位实测预热两步，记录 q0/v0。控制器时间从 0 开始，源档 t0 独立保存。传感器来自物理接触、位置编码、公开的量化读数和几何射线，未把离线 RTX 影片作为在线 RGB-D。

## 从干净的 Windows PowerShell 开始

在仓库根目录执行。下例沿用[安装说明](setup.md)中的两个虚拟环境。如果已有环境，直接将 `$cpu` 和 `$gpu` 指向对应解释器。按[交换说明](exchange.md)确认两端使用同一共享目录。仅在已接受 NVIDIA 许可并确认当前会话授权后运行 GPU 阶段。

```powershell
$env:PYTHONUTF8 = '1'
$cpu = (Resolve-Path -LiteralPath '.venv-cpu/Scripts/python.exe' -ErrorAction Stop).Path
$gpu = (Resolve-Path -LiteralPath '.venv-gpu/Scripts/python.exe' -ErrorAction Stop).Path
# 可选。若两仓位于同一父目录，可取消下一行的注释，显式指定同级共享目录。
# $env:RFB_EXCHANGE = Join-Path (Split-Path -Parent $PWD.Path) 'RUA-FactoryBench-exchange'
$exchange = & $cpu -B -c "from paired_isaac.launch import exchange_root; print(exchange_root())"
if ($LASTEXITCODE -or -not $exchange) { throw 'Exchange path unavailable' }
$id = [guid]::NewGuid().ToString('N').Substring(0,12)
$root = "runs/r$id"
New-Item -ItemType Directory -Path $root -ErrorAction Stop | Out-Null
git status --short
git rev-parse HEAD
& $cpu -B -X utf8 tools/paired.py doctor
& $cpu -B -X utf8 tools/check.py
& $cpu -B -X utf8 tools/check.py --full --jobs 2 2>&1 | Out-File -Encoding utf8 "$root/full.log"
if ($LASTEXITCODE) { throw "full check failed" }
& $cpu -B -m catalog resolve B01 0 1000
& $cpu -B -m factorybench.drift_review evidence/drift --json
& $cpu -B -m paired_isaac.signals.report --full-log "$root/full.log" --out "$root/history.json"
& $cpu -B tools/paired.py check-contract --out "$root/contract.json"
& $gpu -B tools/doctor.py
& $gpu -B -m factorybench.campaign --help
```

`check-contract` 返回 3 表示暂时没有唯一可用包，此时独立结果使用 provisional 和空合同摘要。日志显式以 UTF-8 保存，推荐 PowerShell 7。以下命令只在有会话许可时继续。

```powershell
if ($env:OMNI_KIT_ACCEPT_EULA -ne 'YES') { throw "Kit licence confirmation unavailable" }
$pilot = @('B01','C04','D01','D06','H02','A04','H06')
& $cpu -B -m factorybench.compile --tasks $pilot --layout 0 --seed 1000 --out "$root/pack"
foreach ($tag in 'single','seven') {
    $tasks = if ($tag -eq 'single') { 'B01' } else { $pilot }
    & $cpu -B -m paired_isaac.launch --gpu $gpu --log "$root/$tag.log" -- -m factorybench.campaign --cpu-python $cpu --pack "$root/pack" --out "$root/$tag" --tasks $tasks --shape round --gentle --compliant --soft-tip
    if ($LASTEXITCODE) { throw "GPU failed $tag" }
    & $cpu -B -m factorybench.qualify --only-replay "$root/$tag" 2>&1 | Out-File -Encoding utf8 "$root/$tag-replay.log"
    if ($LASTEXITCODE) { throw "Replay failed $tag" }
}
& $cpu -B tools/paired.py matrix --out "$root/design" --holdout
& $cpu -B tools/paired.py run --suite proof --out "$root/proof" --gpu $gpu
& $cpu -B tools/paired.py regrade --run "$root/proof" --out "$root/proof-view" --replay
& $cpu -B tools/paired.py run --suite clock-small --out "$root/clock" --gpu $gpu
& $cpu -B tools/paired.py regrade --run "$root/clock" --out "$root/clock-view" --replay
& $cpu -B tools/paired.py run --suite blocked-plus --out "$root/p1" --gpu $gpu
& $cpu -B tools/paired.py regrade --run "$root/p1" --out "$root/p1-view" --replay
$views = @("$root/proof-view","$root/clock-view","$root/p1-view")
& $cpu -B -m paired_isaac.diagnose $views
& $cpu -B -m paired_isaac.view $views --out "$root/evidence.html"
& $cpu -B -m paired_isaac.rollup $views --out "$root/totals"
& $cpu -B -m paired_isaac.mic --run "$root/proof" "$root/clock" "$root/p1" --no-history --out "$root/motion"
```

## 不重跑历史的用法

`proof` 共 23 条，含 5 项专家和 5 项反馈、A04/H06/D03 专家、两对配重与 6 个暂停恢复条件。`clock-small` 另跑 6 个 ρ=1 单站。每次启动由本端独占同一 timing.lock，先查 Kit 占用，记录驱动、显存和运行时间。无头执行与渲染分开。批量模式下所有工位共享物理时钟，只允许暂停档。单站策略请求以单调墙钟计时；在等待中按 ρ 推进已经到期的完整物理步。观测最大允许年龄 50 tick、跟时误差上限 4 ms、启动前 GPU 利用率上限 25%，这些是开发用预设估计。超时、缺证、时钟失效各自列出。小于 2 ms 的决策可能没有到期的步，不能以此推断对慢客户端也符合实时性。

单个自定义清单可以使用 JSON 数组，每条至少给 code、layout、seed、variant、replicate。以 `--manifest $path` 取代 `--suite`。加 `--prepare-only` 只编译。用完全相同的命令加 `--resume` 仅领取未启动的工单。已有启动记录但未完整封存的批次按基础设施异常保留，另起新运行才可重新尝试。文件摘要、计划、控制代码或重复键冲突均拒绝。每个批次的原始目录在 `batches/<batch>/<episode_id>`。新视图保存物理分项、旧判项、公开记录、标准事件及逐例文件。每次复判、导出或合并使用新路径。

## 扩展与留出

`blocked` 安排八批，每批 35 个工位。`blocked-plus` 用同样八批，每批固定前 35 个位置，并加九个工位。总共 352 条，含 90 条其余开发起点、156 条配重、72 条恢复、30 条麦克风搬运、4 条工装对照。按 plan.json 的顺序分批，配重兄弟、相同预算的三支恢复和同一布局下的几何、滚阻、缓行对照重复使用相同工位坐标。额外的 32/64 轮试验分散在各自批次内，须检查观测前缀，不能与 48 轮自动合并。每项采样取 L0 至 L4 的 1000/1001、1012/1013、1024/1025、1036/1037、1048/1049。源归档完整性在变体生成前验证。C04 改质量与惯量，H02 使用相同的蓝色箱体外观及碰撞代理，在两侧换位 78/151 g 和相应惯量。没有对载物施加吸附约束。

普通记录取 30,000 个物理步为本开发控制器的停止预算，所有 D01 反事实严格共用 60 s。观察、动作、Finish 都扣一次请求，重发同一请求不重复执行。保护器在实测带电低速连续 900 步时接管。临时按空限制执行行程。永久堵转用实际关节止挡，目标保持正向进给直到停键生效。处理前后供电锁存和速度分开。到位范围、原件支撑、半秒稳放、停机复核与撤臂的物理约束不以回执替代。

完整网格可以单独新跑。下列是独立重跑命令，含先前已经出现的条件，统计时不得重复拼接。
```powershell
foreach ($suite in 'expert','public','weights','recovery','timing') {
    & $cpu -B tools/paired.py run --manifest "$root/design/$suite.json" --out "$root/grid-$suite" --gpu $gpu
    if ($LASTEXITCODE) { throw "Stopped $suite" }
    & $cpu -B tools/paired.py regrade --run "$root/grid-$suite" --out "$root/view-$suite" --replay
    if ($LASTEXITCODE) { throw "Regrade failed $suite" }
    & $cpu -B -m paired_isaac.rollup "$root/view-$suite" --out "$root/totals-$suite"
}
```
`recovery` 是 10×3×2×2。含 32/48/64 轮与 0、1/8、1/4、1 倍速的 `timing` 是 720 条，与前者重叠。单次复判输出 summary.json，rollup 汇总后每个网格的计划、已跑、有效、缺证、超时、未跑、基础设施无效均可从 counts.json 复核。开发实验不提供模型结论。外部本地客户端见 `paired_isaac/client.py`，本次没有已授权模型参与。模型分层委托和默认快控尚无实测。候选留出按新夹具位置与新物体族整组生成，测试目录只写在 runs 下。几何尚未在双端实体验证，标为不可参评，严禁以开发集结果作为盲测。

## 交换和二次审查

```powershell
$published = @()
foreach ($v in $views) {
    $rid = 'isaac-' + [guid]::NewGuid().ToString('N')
    & $cpu -B tools/paired.py export --publish --provisional --run-id $rid --rows "$v/episodes.jsonl" --metadata "$v/metadata.json" --episode-root "$v/evidence"
    if ($LASTEXITCODE) { throw "Cannot publish $rid" }
    $published += Join-Path $exchange "results/isaac/$rid"
}
& $cpu -B tools/paired.py compare --isaac $published --out "$root/pending"
```

对端 READY 出现时，先按 [交换说明](exchange.md) 验证共享包及纯 Python 标准向量，显式选定经核查的本地适配器，以 `compare --rejudge` 在新目录重判与合并。不要手改旧目录的合同字段。未匹配的行不进入双端有效分母。

## 独立补测与采样复核

```powershell
& $cpu -B -m paired_isaac.usd_check $gpu
& $cpu -B -m paired_isaac.signals.coverage --pack "$root/static-pack"
& $cpu -B -m paired_isaac.signals.coverage --pack "$root/static-pack/smoke" --smoke
foreach ($part in 'smoke','A01','H02') {
    & $cpu -B -m paired_isaac.launch --gpu $gpu --log "$root/static/$part.log" -- -m factorybench.reset --pack "$root/static-pack/$part" --out "$root/static/$part" --contact passive --shape round --steps 250
    if ($LASTEXITCODE) { throw "Reset failed $part" }
}
& $cpu -B -m paired_isaac.signals.coverage_review "$root/static" --out "$root/static.json"
$proofBatch = (Get-ChildItem "$root/proof/batches" -Directory | Select-Object -First 1).FullName
& $cpu -B -m paired_isaac.signals.seven "$root/seven" $proofBatch --out "$root/seven.json"
& $cpu -B -m paired_isaac.signals.negative --campaign $proofBatch --out "$root/negative.json"
& $cpu -B tools/paired.py run --suite poll --out "$root/poll" --gpu $gpu
& $cpu -B tools/paired.py regrade --run "$root/poll" --out "$root/poll-view" --replay
& $cpu -B -m paired_isaac.results "$root/poll-view" --out "$root/poll-summary.json"
$delay = '[{"code":"D01","layout":0,"seed":1000,"variant":"base","replicate":0,"policy":"feedback","purpose":"recovery","rho":1.0,"delay_ms":12.0}]'
[IO.File]::WriteAllText((Join-Path (Resolve-Path $root) 'delay.json'),$delay,[Text.UTF8Encoding]::new($false))
& $cpu -B tools/paired.py run --manifest "$root/delay.json" --out "$root/delay" --gpu $gpu
& $cpu -B tools/paired.py regrade --run "$root/delay" --out "$root/delay-view" --replay
& $cpu -B -m paired_isaac.results $views "$root/delay-view" --out "$root/main-study.json"
```

补测 poll 单独计数。公开权限固定为 loading-poll-125-v1，进料、抓取与放置动作完成后，继续正常积分到下一次 125 步轮询。轮询基准为本轮首个公开观测时刻。设备真实动作结束保留在 `controller_motion_end` 事件中，公开回执以轮询返回时间为准。策略没有获得故障类型或未来事件。此改动改变动作耗时，须按独立配置比较，不覆盖原始结果。前三组补测为 L4/1048、L2/1025、L3/1037 的公开双策略与三分支，配重对照为 C04 的全部 80 条。两支配重位于完全相同的工位；D01 三支使用相同坐标和不同的并行工位总数，报告前缀和数量差异。

`coverage_review` 直接调用 `factorybench.pair.compare` 对补测初态执行独立保持对照，门槛与旧版相同，静置成绩为空。`--follow 5400` 可在 regrade 中等待每个新批次封存，超时则中止生成视图。停止或失败的批次保留原目录。用新输出目录重新做离线判分，不运行 GPU。复判不会加载结果包中的 Python 源文件。若当前受信代码和采集快照不同，报告标注 `identical_controller_sources=false`，回放仍要逐步核对控制与测量，不能声称旧实现字节完全一致。

公开重判的目录规范见 [交换说明](exchange.md)。独立运行配备第三方插件时，`LocalClient` 只接收受信的本地文件和预先核对的摘要。本次无模型接入。已运行的策略为公开规则及对照。

## 使用本机已封存的五个运行

本节只读复核，使用首段定义的 `$cpu` 与解析后的 `$exchange`。在仓库根目录执行下列命令。无需重新采集。最后一行在本地预先绑定了经核验的共享判分适配器时才执行。没有受信适配器时保持未配对，不自动运行来自交换目录的代码。

```powershell
$id = [guid]::NewGuid().ToString('N').Substring(0,12)
$main = @('runs/rf-proof','runs/rf-clock','runs/rf-delay','runs/rf-expanded-v4')
$all = $main + @('runs/rf-poll')
& $cpu -B -m paired_isaac.results $main --out "runs/main-$id.json"
& $cpu -B -m paired_isaac.results runs/rf-poll --out "runs/poll-$id.json"
& $cpu -B -m paired_isaac.rollup $main --out "runs/counts-$id"
& $cpu -B -m paired_isaac.view $all --out "runs/events-$id.html"
& $cpu -B -m paired_isaac.remaining $all --out "runs/left-$id"
& $cpu -B tools/paired.py run --manifest "runs/left-$id/recovery.json" --prepare-only --out "runs/prepare-$id"
& $cpu -B -m paired_isaac.ledger --boot runs/paired-boot-20261228-095501 --runs runs/signals-reset01 runs/paired-proof-1008 runs/paired-clock-1011 runs/paired-delay-1025 runs/paired-p1-1048 runs/paired-poll-1201 --quarantine runs/paired-p1-1028 --out "runs/ledger-$id.json"
$bundles = @('proof','clock','delay','expanded-v4','poll') | ForEach-Object { Join-Path $exchange "results/isaac/isaac-dev-20261228-$_-01" }
foreach ($b in $bundles) {
    & $cpu -B tools/paired.py check-result $b
    if ($LASTEXITCODE) { throw "Bad bundle $b" }
}
& $cpu -B tools/paired.py compare --isaac $bundles --out "runs/pending-$id"
if ($env:RFB_LOCAL_ADAPTER) {
    $adapter = (Resolve-Path -LiteralPath $env:RFB_LOCAL_ADAPTER).Path
    & $cpu -B tools/paired.py check-contract --adapter $adapter
    if ($LASTEXITCODE) { throw "Paired judge unavailable" }
    & $cpu -B tools/paired.py compare --isaac $bundles --adapter $adapter --rejudge --out ("runs/merged-" + [guid]::NewGuid().ToString('N'))
}
```

无共享包时只验证本地格式与合成夹具，见 [exchange.md](exchange.md)。`RFB_LOCAL_ADAPTER` 指本地可信桥接程序的绝对路径，`RFB_CONTRACT_SHA256` 可锁合同。最后一条合并命令会再次校验摘要和标准输入，自行发现对端 READY。若共享包的语义、公开消息或必需信号与临时版本不同，须先实现对应绑定并确认是否需要补采。

`remaining` 按已尝试的开发条件去重，包含未达标与基础设施无效的记录，不自动重试。检查结果分成 recovery、paused-extra、clock-extra 三个互不重叠的清单。上述命令的 prepare-only 只核对输入。计时尚未通过带延迟试验，不能把清单当作有效实测。后续不同控制器或算力条件应另列配置，禁止覆盖这份实验。

本批历史采集使用 Windows 的默认交换目录。`export --publish` 仅在交换目录中发布本端结果包，代码仓库的同步另行进行。复核历史包时请指向实际存放这些包的位置。

## 用同一版本重判所有封存信号

不同工位目录的代码摘要不完全相同。下面检查五个原始采集目录、采集封条、原计划和视图的对应关系，以当前同一套本地代码重新计算各项物理检查、策略合规、事件与指标。除核对工艺联锁的中止外，不重复控制器回放。此前独立的逐步控制回放由 regrade --replay 完成。任一字段不同返回 1 并输出对应记录，不改原判分。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
& $cpu -B -m paired_isaac.consistency --pair runs/paired-proof-1008 runs/rf-proof --pair runs/paired-clock-1011 runs/rf-clock --pair runs/paired-delay-1025 runs/rf-delay --pair runs/paired-p1-1048 runs/rf-expanded-v4 --pair runs/paired-poll-1201 runs/rf-poll --jobs 4 --out ("runs/paired-recheck-" + [guid]::NewGuid().ToString("N") + ".json")
```
