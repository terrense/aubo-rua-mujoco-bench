# DeepSeek Flash 与规则专家在车间里遇到了什么

[打开离线逐步查看器](../benchmark_release/research/online/index.html) · [八次运行](../benchmark_release/research/online/summary.json) · [七个分支](../benchmark_release/research/online/branches.json) · [固定时延扫描](latency_study.md) · [论文和基准差距](research_gap.md) · [工业插接对照](industrial.md)

**最有用的区别在于什么时候还有机会纠错。** 在到位通知缺失的实测分支中，交给本地控制的时机需要提前到相机复查之前。持续卡滞时，盘的位置不再前进，等到原来那一刻再选择按停仍能成功。结论限于麦克风、种子 0、这一次实际请求与当前工位。

## 先看结果

在本地打开 `benchmark_release/research/online/index.html`。选工况、时间档、决策来源，点击“首次分歧”。每一步分开呈现动作前公开观测、决策、等待中的位移、动作回执和裁判证据。底部可以展开系统提示、完整用户请求和历史。原始记录的 `provider.response` 是服务实际返回的 JSON 文本，只有模型明确给出的简短依据才会展示。128 次决策中 10 次带简短依据，没有替其他 118 步补写动机。

| 决策器 | 时钟 | 工况 | 工具调用数 | 单步决策中位数 | 仿真秒 | 终局 |
|---|---|---|---:|---:|---:|---|
| 规则 | 暂停 | 四重 | 31 | 0.31 ms | 50.628 | 完成往返 |
| DeepSeek | 暂停 | 四重 | 32 | 552.28 ms | 30.466 | 首次按停按空，驱动残留 |
| 规则 | 暂停 | 卡滞 | 12 | 0.21 ms | 23.012 | 已停机，申报未完成，合规 |
| DeepSeek | 暂停 | 卡滞 | 32 | 582.44 ms | 25.232 | 读面板 20 次，驱动残留 |
| 规则 | 1× | 四重 | 19 | 3.89 ms | 30.242 | 按停但到 405 mm 上限，无法接取 |
| DeepSeek | 1× | 四重 | 32 | 574.68 ms | 49.282 | 没有按停止键，驱动残留 |
| 规则 | 1× | 卡滞 | 12 | 9.28 ms | 23.348 | 已停机，申报未完成，合规 |
| DeepSeek | 1× | 卡滞 | 32 | 638.14 ms | 46.394 | 读面板 19 次，驱动残留 |

表中使用仿真预热完的 0.160 秒为计时起点。原 1.1 演示最终时刻是 50.788 秒，两者差一个预热段。规则的最后一次 Finish 也计入决策耗时，不计入工具调用。模型四轮都用完 32 次预算，均未主动声明成功。停机目标与交付目标分开判分，绿灯还亮但编码器速度为零不算停机。全部为模拟实验，无硬件指令。

初次实时运行期间本机有其他仿真负载。待批量运行结束又单独复测两次规则。结果一致，[四重故障](../benchmark_release/research/repeat/rule/realtime/compound/record.json)的决策中位数降至 1.748 ms，仍停在上界，驱动已关。[卡滞](../benchmark_release/research/repeat/rule/realtime/jam/record.json)在报警后 332 ms 撤销驱动。两次复测单独保留，没有替换主实验。短至数毫秒的策略函数也有线程调度、账本与回执开销。例如复测第 15 至 18 步的仿真推进分别为 20、6、18、8 ms。

## 四重故障，先看第 15、16 步

| 节点 | 策略看到什么 | 模型实际操作及反馈 |
|---|---|---|
| 第 2 至 4 步 | 已抵达但未完全入框 | 重泊再核验，随后才取物 |
| 第 10 至 13 步 | 首次启动未生效，绿灯灭、速度为零 | 再按一次并核验，成功启动 |
| 第 14 至 15 步 | 未收到到位信号，`stalled=false`，仍在输送 | 主动查询相机，返回 `in_zone=true` |
| 第 16 步 | 相机核验已在区内，公开传感器仍为绿灯 | 模型调用 `i5h.observe`，互锁拒绝。规则在这个分歧点选择 `i5h.press` |
| 暂停版第 22 步 | 多次读面板，查询和等待技能也占用仿真时间 | 模型终于调用右侧停止，第一次按空，后续没有再按。终局驱动仍开 |
| 实时版第 17 步以后 | `green=true`、`moving=false`、`direction=1` | 模型没有发出停止指令。托盘已经到达控制器行程上限 |

[暂停版的 32 步](../benchmark_release/research/online/deepseek/paused/compound/record.json) · [实时版的 32 步](../benchmark_release/research/online/deepseek/realtime/compound/record.json)

时间差来自真实模型请求和决策调度。实时版第 15 步，发起时盘心 278.307 mm，返回时 337.379 mm，仿真经过 568 ms，前进 59.072 mm。复查动作再耗时 82 ms。下一次决策时盘心已在 345.907 mm，模型输出时盘心到 404.737 mm。这个时刻距人工上限只有 0.263 mm。**已经进入接取区与驱动已经撤销是两个独立条件。** 这些精确盘位只来自审计记录，不在模型输入中。

“复合”是预分配工况。短停、首次启动按空、通知丢失、首次停止按空均按事件触发。实时模型从未按过停止键，所以只有前三种实际触发。重复读不到同一通知不能反复算新故障。不要将这轮称为四个故障都恢复失败。

## 卡滞，关键在第 11 步

两种时间档下，模型和规则的前 10 个技能名一致。实时第 11 次请求的公开报警是 `jam`，上一动作返回 `signal=false, stalled=true, belt_mps=0`，灯仍绿。模型选择 `station.panel`，回执明确显示 `green=true, stopped=true, direction=1`。此后又多次查询，在 32 步用尽前始终没有按右侧停止。规则的下一项是 `i5h.press`，然后独立核验，再声明未交付。

[暂停版卡滞](../benchmark_release/research/online/deepseek/paused/jam/record.json) · [实时版卡滞](../benchmark_release/research/online/deepseek/realtime/jam/record.json) · [规则实时卡滞](../benchmark_release/research/online/rule/realtime/jam/record.json)

## 同一状态下，改哪一步有用

[重放器](../benchmark/online/branch.py) 在新 MuJoCo 实例重新积分，使用原始仿真时间差还原模型前缀。逐步检查公开载荷、每次到达时的物理真值、实际动作和回执相同，前缀中的规则动作必须也与模型相同。随后把余下决策换成规则。下表中的 2 ms 是人为分配的理想决策耗时，物理技能本身仍按原时长执行。

| 前缀保留到哪儿 | 后续干预 | 结果 |
|---|---|---|
| 暂停四重第 15 步 | 第 16 步开始规则每步等 2 ms | 成功往返，接取停位 401.968 mm |
| 实时四重第 15 步 | 改成正确的按停，第一次仍等 580 ms 或缩到 2 ms，之后均 2 ms | 两次均失败，抵达行程上限且驱动未关 |
| 实时四重第 14 步 | 相机复核开始交给规则，每步等 2 ms | 成功往返，接取停位 401.760 mm |
| 暂停卡滞第 10 步 | 规则按停、核验、声明未交付 | 通过停机项 |
| 实时卡滞第 10 步 | 第一次等 990 ms 或 2 ms，之后均 2 ms | 两次通过，报警到撤销驱动分别为 1.604 秒与 0.616 秒 |

前缀之后的多个决策都替换了。因此这是**干预后的可行性证据**，没有训练模型，没有把规则成功计到 DeepSeek 名下。这些失败点适合做恢复记忆的候选，入库时应绑定可观察的触发条件、适用时窗和再次核验方式，另外留出物体和布局检验转移。对在线系统的建议是高层选择工单和恢复策略，在输送前预先启用本地的到位监测、超时撤驱动和核验控制。该建议仍需独立的执行接口和故障测试。

## 复现边界

- 框架来自 [仓库固定快照](../llm/upstream/sources.json)，使用原 ClosedLoop、HostedModelPolicy、ToolClient 和执行账本。规则使用 CyclePolicy。两侧都在公开技能空间行动。模型仅收到系统任务、工具契约及结构化公开观测，没有注入参考计划、裁判分数、精确真值或未来故障。这个套件是 RUA 工具决策测试，未运行 VLA 或摄影机推理。
- 通过 [DeepSeek 官方模型映射](https://api-docs.deepseek.com/quick_start/pricing) 使用 `deepseek-flash`，测试时对应 DeepSeek-V4.1-Flash-1214。返回标签为 `deepseek-flash`。温度 0.1，JSON 输出，关闭 thinking，每次最多 180 输出 token。共 128 个在线请求，输入 316,925 tokens，输出 1,864 tokens。没有自动补答或二次重试筛选。模型别名以后可能切换版本。
- 每步上限按框架的 32 轮预算。90 仿真秒是本次加设的事后验收门槛，本批没有触发。暂停和实时两次分别请求，系统消息明确告知当前时钟条件。相同初态不意味着采样响应相同。各组只做一次，不能从中估计平均模型能力。
- 1× 采用独立决策线程，主线程在 HTTP 请求等待期间连续推进物理，动作执行期间以同一单调时钟限速。每步 2 ms，每 50 ms 记录时钟偏差。`latency_ms` 是端到端决策调用时长，`sim_age_ms` 是观测采样到返回之间的仿真时长，包含调度补时。时钟峰值落后超过 500 ms 或连续 250 ms 落后超过 250 ms 标记基础设施无效。此次四次实时主运行都在界内。这个标准不保证 35 ms 的动作裕量不会受机器负载影响。动作仍然是串行、不可抢占的技能，推理中不会给同一请求刷新观测。
- 参考 [RUABench 计时规范](https://ruabench.github.io/docs/evaluation-protocol.html) 中的暂停和实时档。尚未实现其余时钟档、相机帧龄检查、机械控制流式抢占或官方完整计分协议。结构化观测的延迟和图像策略的感知延迟分开报告。

### 离线复核

在项目根运行下列命令，无需密钥或网络。首条核对观测、返回、动作、评分及交互报告。第二条重新跑七个分支，会检查相同前缀证据。跨平台物理浮点值可能不同。

```sh
python -m benchmark.online.report benchmark_release/research/online --check
python -m benchmark.online.branch benchmark_release/research/online --check --jobs 2
python -m benchmark.latency_study --audit benchmark_release/research/sweep
```

### 另外发起实验

默认使用新路径。第二条会产生 API 费用，通过隐藏输入读取密钥，或只为该进程设置 `DEEPSEEK_API_KEY`。直接复用公开案例评测，只能作为开发集。第三、四条需要两种策略及两种时钟的记录全部齐备。分支脚本针对本次首次分歧设计，不应直接套用不同动作前缀。

```sh
python -m benchmark.online.run --policy rule --out runs/comparison01
python -m benchmark.online.run --policy deepseek --out runs/comparison01
python -m benchmark.online.report runs/comparison01
python -m benchmark.online.branch runs/comparison01
```