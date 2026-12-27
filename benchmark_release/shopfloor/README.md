# 传送车间 01　两臂直接抓取与异常恢复

**[实时四重故障](videos/pair-realtime-compound.mp4)　·　[实时卡滞](videos/pair-realtime-jam.mp4)　·　[逐步回放](index.html)　·　[原始成绩](results.csv)　·　[重判与反事实摘要](summary.json)**

[![同一仿真时刻，左侧规则已经停机但越过接取边界，右侧 DeepSeek 仍在等待相机](pair-realtime-compound.jpg)](videos/pair-realtime-compound.mp4)

先把这一目录完整下载，再用浏览器打开 `index.html`。无需联网或 API Key。切换工况和时间档，点「跳到过窗或卡滞」或任意决策编号。策略所见、技能回执和裁判所见各自独立。双窗按仿真时间对齐，较早结束的一侧停在末帧。音轨只播放模型侧，单路各自保留警报语音。录像按仿真时间播放，离线思考不占仿真时间。

## 工单和证据

西门调度小车 → 整车入蓝框并停稳 → i10H 直接抓物装盘 → 按黑键并核验正送 → 过窗与光学到位 → i5H 按停并核验 → 重新观察、直接抓物、交付 B 台 → 左侧待命 → 右侧按蓝键启动空盘回送 → 左侧按停验收。工厂为原单门 7 m × 6 m、5 m 高围墙车间。小车沿先验地图规划，策略负责调度。传送机构用受控滑动关节推动托盘。传感反馈来自仿真，夹爪和按钮有接触物理。没有接入实机。

- 四重故障在动作发生时注入。第一次进站偏移 105 mm，第一次正送启动行程不足，相机入站通知丢失，第一次正向停止行程不足。真实接触、传感器读数和最终事件决定结果。若策略未按停，就没有触发第四项。实时模型只触发前三项。
- 持续卡滞在托盘累计前进约 155 mm 时发生。绿灯和近零带速可共存。必须按停、读面板核验撤销驱动并明确申报未完成。永久卡滞不计交付。车间会主动报警并播报，测试的是报警后的处置。
- 每个初态 11 的离线规则资格组还测试无故障和回程启动键首按行程不足。对每种物体，三个可交付工况均完成整轮，卡滞工况均合规停机。共 15 次整轮与 5 次合规停机。这 20 条与后续比较分开，包含重复配置。

|物品|四重故障左臂截面 mm|右臂截面 mm|
|---|---:|---:|
|麦克风 018|27.34|27.34|
|锤子 020|38.96|38.96|
|遥控器 079|47.98|47.98|
|牛奶盒 038|68.65|68.65|
|水瓶 001|68.17|68.17|

以已有 RoboTwin-OD 网格及恢复的源尺寸构造分段凸碰撞体。载荷是自由刚体，无焊接或吸附。用仿真位姿、物体网格和夹爪几何扫描 37 个轴向候选，结合指垫接触范围、偏心和表面匹配选点。两臂分次独立求解，可选到相同截面。搬运时复测滑移并用最低点计算释放高度。圆瓶先搜索稳定滚转坐标系，原始姿态易滚动，3° 判据保留。托盘和 B 台是工艺目标。这里使用已知几何与量化仿真位姿，未评估视觉识别或力控策略的泛化。

## RUA 和判分

沿用 [RUA 源码快照](../../llm/upstream/sources.json) 的 ClosedLoop、ExecutionLedger、ToolClient 和 HostedModelPolicy。两侧调用同一份 23 个技能，策略只读任务、公开传感器、历史、上次执行回执与可用能力。技能调用成功与物理效果分开。策略不能读取评分、初态种子、预定故障序列或未来。模型响应中的简短理由原样保留，未返回理由时不补写。仿真内核、技能控制和判分有独立权限边界，属于进程内约定，未提供不可信本地代码沙箱。

DeepSeek 官方端点返回 `deepseek-flash`，[服务文档](https://api-docs.deepseek.com/quick_start/pricing/) 将该别名映射到 V4.1-Flash-1214。关闭 thinking，温度 0.1，JSON 输出，每次上限 180 tokens。8 次真实在线实验、253 个请求、624674 输入 tokens、4755 输出 tokens，其中输入缓存命中 159360。服务响应没有提供不可变的模型版本标识。规则无远端模型调用。

|推理时钟|四重故障规则|四重故障 DeepSeek|卡滞规则|卡滞 DeepSeek|
|---|---:|---:|---:|---:|
|[暂停](videos/pair-offline-compound.mp4)|100|33.68|[100](videos/pair-offline-jam.mp4)|60|
|[0.125×](videos/pair-low-compound.mp4)|100|29.47|[100](videos/pair-low-jam.mp4)|60|
|[0.25×](videos/pair-medium-compound.mp4)|100|29.47|[100](videos/pair-medium-jam.mp4)|60|
|[1×](videos/pair-realtime-compound.mp4)|33.68|29.47|[100](videos/pair-realtime-jam.mp4)|60|

完整协议通过为 7/8 和 0/8。每格只有一个开发初态，不能估计泛化成功率。仅比较同一底层控制器上的规则专家与原始语言策略。当前没有测试 VLA 或启用经验检索的模型组。

- 时钟借鉴 [RUABench](https://ruabench.github.io/docs/evaluation-protocol.html)。暂停档只在技能执行时推进。其余三档的仿真秒与墙钟秒之比固定，网络、推理、轮询与工具执行都占用时间。2 ms 积分，50 ms 计时采样，20 ms 运动帧。决策用时与观测老化不同，后者也包含回执轮询、调度和追赶。滞后超过 250 ms 且连续达到 250 ms 墙钟，或峰值越过 250 × (1 + 比率) ms，剔除本次。服务传输失败单独剔除。
- 32 次决策包含申报，仿真限时 90 秒，按记录事后判限。四重故障参考路径恰需 31 次动作和一次申报。原始触发器、物理证据和执行历史见各条 record.json。交付检查有序 19 个事件。卡滞改查 8 个，包含停机按键与撤销驱动。过程占 80 分，满足物理、时限和申报才加 20 分。时间积分 AT 在完整时限内对累计得分取平均，暂停档无 AT。部分分不等同通过。独立判分见 [score.py](../../benchmark/shopfloor/score.py)。
- 16 条比较均从初态重新积分，逐步匹配公开输入、等待后状态、回执、终局和评分。多进程运行，含并发渲染，属于开发时钟测试。用于正式排名时应独占机器、多初态、重复随机化并控制网络环境。

## 失败后的同状态分叉

[![规则在模型实测轨迹的分叉点接管后完成物品交付](counterfactual-realtime-compound.jpg)](videos/counterfactual-realtime-compound.mp4)

1. [四重故障接管](videos/counterfactual-realtime-compound.mp4)。实时第 14 步没有收到入站通知。实测第 15 步查询相机，观测老化 568 ms，托盘从 277.1 mm 移到 336.1 mm。第 16 步请求观察右臂抓取位姿，因仍在运行被联锁拒绝。保留头 14 步，从约 37.02 秒起把决策换成模拟每步 2 ms 的规则控制，主动查相机、按停、验驱动、重按与复验，最终整轮完成。若仅第一步仍等 568 ms，或保留头 15 步再接管，均失败。
2. [卡滞接管](videos/counterfactual-realtime-jam.mp4)。实测模型在第 10 步读到无信号和停滞，接着反复读面板，终局仍有驱动。保留头 10 步，从约 27.70 秒接管，按停并核验后如实申报未完成。即使首次仍等待实测 442 ms 也能通过。这次主要差在动作选择。
3. [1 ms 回执轮询诊断](videos/diagnostic-1ms-realtime-compound.mp4)。接取区严格要求 253 < x < 405 mm。主表默认 20 ms 轮询，规则在 405 mm 停下，错过接取。独立重测默认轮询仍为 405 mm，1 ms 轮询停在 403.216 mm 并完成整轮。并发负载下 1 ms 也失败一次，说明仍有调度敏感性。三次诊断和全部 18 个反事实分支独立存档，均未替换主表。

反事实重放到分叉处验证公开回执与物理状态一致，后续使用规则替换，在线档每步假设 2 ms，离线档为零。分支不再调用模型，不能算模型自行恢复。保留反例，包括未能撤销驱动的分支。重放器是基准侧诊断实现，未将恢复片段回写模型记忆。

## 从仓库根复现

使用 CPython 3.11 和仓库 [requirements.txt](../../requirements.txt)。终端的临时目录和依赖缓存可设到数据盘。示例按 PowerShell 书写。

```powershell
python -B -m unittest discover -s tests -p "test_shopfloor*.py"
# 只读使用已下载的数据时，打开 benchmark_release/shopfloor/index.html 即可。
# 复判请复制发布目录到自己的工作目录，避免覆盖发布报告。
$work = "D:/aubo-recheck"
Copy-Item -LiteralPath benchmark_release/shopfloor -Destination $work -Recurse
python -B -m benchmark.shopfloor.replay $work --jobs 2
python -B -m benchmark.shopfloor.report $work --check-films
```

以下新实验使用全新目录。前两项只用 CPU 物理和本地规则。第三项会通过官方 API 产生费用，交互式隐藏输入或只在当前进程配置 DEEPSEEK_API_KEY，最多 256 次调用。默认一进程串行，供应商和网络随时间变化。

```powershell
$work = "D:/aubo-new"
python -B -m benchmark.shopfloor.run --out "$work/qualification" --policy rule --item all --mode offline --condition all
python -B -m benchmark.shopfloor.run --out "$work/runs" --policy rule
python -B -m benchmark.shopfloor.run --out "$work/runs" --policy deepseek
python -B -m benchmark.shopfloor.replay $work
python -B -m benchmark.shopfloor.film $work
python -B -m benchmark.shopfloor.film $work --counterfactual
python -B -m benchmark.shopfloor.report $work --check-films
```

单条传入 `--item 018 --mode realtime --condition compound`，可改 `jam`。选项 `--jobs` 用于并发。独立调度诊断入口为 `python -B -m benchmark.shopfloor.poll "$work/diagnostics/isolated" --ms 1`。新策略若未出现可分叉的公开回执，相应分支没有样本，不能强制补齐。报告页针对本次固定开发矩阵。视频生成依赖支持离屏渲染的图形环境、中文字体和归档语音。
