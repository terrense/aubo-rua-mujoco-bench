# RUA 在传送带上怎样提出、验证和记住一次处置

> **历史开发协议**　这里的结果保留用于复核原实验。正式评测要求隔离策略、传感器观测和仅由本局观测建立的反事实模型。D01 新入口与成绩见[传感器隔离协议](sensor-isolation.md)。

[实测结果](recovery.md) · [业务子集与全量](benchmark-scope.md) · [四档时钟基线](paired-live.md)

## 上游实现与本仓新增

上游固定在 [terrense/ros2-multimodal-robot-collab 的 1e33bea](https://github.com/terrense/ros2-multimodal-robot-collab/tree/1e33bea9cd762adf357afb35c35c5a4986427d38)。原版 [ClosedLoop 与 HostedModelPolicy](../llm/upstream/agent_harness/agent) 读取公开快照、回执和能力清单。运行时继续使用原版 ToolClient、ExecutionLedger 和独立策略进程。24 个 Git blob 的标识在 [sources.json](../llm/upstream/sources.json)。LOOP_RECEIPTS_RECOVERY 只赋予反馈和技能使用权限，单独使用时没有跨回合学习。

[上游研究计划](https://github.com/terrense/ros2-multimodal-robot-collab/blob/1e33bea9cd762adf357afb35c35c5a4986427d38/docs/plans/CLOSED_LOOP_AGENT_RESEARCH_MASTER_PLAN.md)提出先验证再记忆。本仓保留上游 [training/counterfactual.py](https://github.com/terrense/ros2-multimodal-robot-collab/blob/1e33bea9cd762adf357afb35c35c5a4986427d38/training/counterfactual.py) 的逐字节[镜像](../benchmark/pairing/recovery_upstream.py)，Git blob 为 `21c0033f6f93700d640f90c5097642d07e284082`，沿用 [MIT 许可](../llm/upstream/LICENSE)。该文件的 clone_verified 只接受上游 L1。MuJoCo 端自己实现物理复制，调用原版 verify_clone 和 state_hash 验证带物理证据的状态。没有把 MuJoCo 当成上游 L1，也没有获取真实机器人恢复权限。

## 一次无进展如何进入实验

1. **检测**　只看上一项操作与前后面板。执行器调用完成、所有公开传感器未变化、设备静止、无驱动、未报警、没有保护接管或快控按键动作时，允许一次搜索。等待和面板检查不作为执行器。每回合最多一次，不读取故障类别、私有触发位移、布局或裁判结果。这是人工设计的通用检测条件。不能据此声称模型独立发现异常，也不能推断它能解决动态故障。
2. **提议**　[提议接口](../benchmark/pairing/recovery_propose.py)将同一公开视图发给 DeepSeek Flash，要求提出 2 至 3 个不同的单步技能。候选必须通过当前权限和参数校验。没有提供标准答案、历史规则专家动作或故障标签。提议时不展示记忆，便于在同一组候选上切换记忆。提议和执行分开计数。
3. **验证**　[物理分叉](../benchmark/pairing/recovery_physics.py)在观察时刻复制 MuJoCo 的积分状态、模型和控制器状态。每个候选在独立副本上执行一次，另一份从同一状态等待完全相同的物理时长。控制器、载物、接触、按键行程、驱动沿和位移决定是否新增工单进展。越权、保护代停、碰撞或超时不能拿到正增益。比较时只将操作、调用状态、预测的公开传感器交给模型。增益、私有物理量、病例编号与判分留在评测端。接口提供额外的仿真预测能力，须和只读观测的系统分组报告。
4. **实际决策**　原版 RUA 再调用同一个模型选一个动作，可以拒绝所有候选。模型看到的是各副本从采样时刻起的预测。主场景按真实决策墙钟和 ρ 积分，候选生成、复制、模拟、最后一次推理的墙钟都计入。候选动作没有替主环境执行。每单 60 秒仿真上限，48 轮含 Finish。该实验按动作轮次对齐，增强组最多多一次提议请求，未匹配 token 预算。
5. **严格记忆**　[经验库](../benchmark/pairing/recovery_memory.py)从空库开始。只有分叉相对等时等待有实测增益、模型在主回合选择相同操作、执行成功且下一帧所有公开传感器与分叉一致时才记一条局部经验。只使用基础设施有效的轨迹。单步收益不代表整单成功。回合结束后更新，下回合才能读取。匹配键包含当前协议、公开工单、上一操作与参数、面板读数。还要检查动作在当前工具表中。它支持同站相同反馈的精确复用，不支持任意语义相似检索。
6. **复查**　[离线核验器](../benchmark/pairing/verify_memory.py)从头按顺序构造空库和每次可见的记录，核对提议、实际记忆输入、动作与写入。重新加载每回合初态，积分至分叉点，核对之前逐 tick 的全部信号、原观测、回执和快照哈希，再重跑每个分叉和等时等待。

## 如何读整单和同帧消融

- **整单配对**　上一批 36 格原始闭环与本次 36 格增强系统。逐对核对起点、权限、时钟、技能、任务和执行顺序。服务端采样、网络时间和请求次数会变化。只有一个物理起点，每格一次。即使某格改变了结局，也不能凭此归因于记忆。
- **同帧决策**　[遮挡实验](../benchmark/pairing/recovery_shadow.py)在主回合封存后重发原始公开输入。遇到严格记忆命中时，另做只显示经验、只显示分叉的单步请求。没有命中时，原始主动作已经代表只有当前分叉。额外请求没有控制设备。
- **先前分叉经验的探索性对照**　[独立诊断](../benchmark/pairing/prior_probes.py)放宽入库门槛，允许先前经完整物理重放证实有增益的候选进入独立库，即使当时未被模型选中。对当前第 n 回合只使用前 n−1 回合的经验，分别查询仅给历史经验、同时给经验和当前分叉的动作。与原始观测、仅给当前分叉的查询比较。当前工况标签和当前未验证的经验都不能成为检索键。这个对照是在看到早期等待行为后增加，只反映同一采样点上的选择，不计主回合重启或交付。不同查询不是确定性复现。

## 复现与费用边界

从[复现环境](paired-reproduce.md)第一节设置 Python 与数据盘。没有历史契约时按[导出说明](benchmark-scope.md)生成当前版本并固定实际返回的摘要。下列前两步不联网。在线运行应独占时钟，勿同时运行测试、渲染或另一个计时批次。密钥只经隐藏输入或进程环境注入。

```powershell
& $py -B -m unittest discover -s tests -p 'test_recovery*.py'
& $py -B -m benchmark.pairing.live --contract $env:RFB_CONTRACT_SHA256 --fixture --recovery
# 付费实测，下面两行各自生成独立批次。若已有基线，只需执行增强组。
& $py -B -m benchmark.pairing.live --contract $env:RFB_CONTRACT_SHA256 --live
& $py -B -m benchmark.pairing.live --contract $env:RFB_CONTRACT_SHA256 --live --recovery --shadow
```

将两次运行打印的目录绑定到 $base、$run，$run 需指向增强组。以下仅带 --live 的追加查询会联网，其他重判与配对均为离线，输出目录必须为新路径。

```powershell
$tag = [guid]::NewGuid().ToString('N')
$probes = Join-Path (Split-Path $run) ('probes-' + (Split-Path $run -Leaf))
& $py -B tools/paired.py regrade $run
& $py -B -m benchmark.pairing.live_audit $run "runs/audit-$tag"
& $py -B -m benchmark.pairing.live_report $run "runs/new-$tag"
& $py -B -m benchmark.pairing.live_report $base "runs/base-$tag"
& $py -B -m benchmark.pairing.live_findings $run "runs/new-$tag" "runs/stats-$tag"
& $py -B -m benchmark.pairing.verify_memory $run "runs/check-$tag.json" --probes $probes --jobs 2
& $py -B -m benchmark.pairing.memory_report $base $run "runs/base-$tag" "runs/new-$tag" "runs/check-$tag.json" "runs/pairs-$tag"
# 查看附加诊断计划。仅显式追加 --live 才会发送新的付费请求。
& $py -B -m benchmark.pairing.prior_probes $run "runs/check-$tag.json" "runs/prior-$tag"
# 显式付费追加更早分叉记忆的同帧选择。已有结果时跳过。
& $py -B -m benchmark.pairing.prior_probes $run "runs/check-$tag.json" "runs/prior-$tag" --live
# 固定每个反馈点的原始提交时刻，离线重放四种选择并导出附加对照
& $py -B -m benchmark.pairing.probe_effects $run "runs/prior-$tag" "runs/effects-$tag.json"
& $py -B -m benchmark.pairing.memory_report $base $run "runs/base-$tag" "runs/new-$tag" "runs/check-$tag.json" "runs/paired-extra-$tag" --diagnostic "runs/effects-$tag.json"
```

公开仓库保留代码、测试、精简对照和来源摘要。完整快照、提示、回答、传输标识、SQLite、传感器流、分叉取证和逐步网页只留在 D 盘的 runs 目录。旧批次的兼容审计保留原有标记。新适配器使用 perf_counter_ns 同时测父进程等待和子进程请求。
