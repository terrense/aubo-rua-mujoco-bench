<h1 align="center">RUA-FactoryBench · Isaac Sim</h1>

<p align="center">
  面向机器人智能体与视觉语言动作模型的工业操作与故障恢复基准<br>
  <strong>AUBO i10H × i5H</strong>　·　Isaac Sim 5.1　·　Isaac Lab 2.3　·　PhysX GPU
</p>

<p align="center">
  <a href="qualification/README.md">48 项工单录像</a>　·　
  <a href="docs/start.md">快速开始</a>　·　
  <a href="docs/skills.md">策略接口</a>　·　
  <a href="docs/paired-results.md">实测结果</a>　·　
  <a href="docs/signals.md">独立复判</a>
</p>

<p align="center">
  <strong>8</strong> 个任务族　 ·　 <strong>48</strong> 张工单　 ·　 <strong>100</strong> 类目录物体　 ·　 <strong>2,400</strong> 个公开初态
</p>

[![AUBO i10H 从小车取出麦克风，与 i5H 在空中共持。点击观看双臂交接完整录像。](examples/handoff/frame.png)](examples/handoff/wide.mp4)

<p align="center">
  <a href="examples/handoff/wide.mp4"><strong>▶ 观看完整交接 · 16.6 秒</strong></a>　·　
  <a href="examples/workshop/wide.mp4">观看输送车间往返</a><br>
  <sub>以上为双臂与车间示例。下方工单录像可逐项对照物理记录。</sub>
</p>

**左臂松手前，右臂接稳了吗？输送带停在半路时，驱动还通着吗？** RUA-FactoryBench 用每 2 毫秒记录的接触、关节状态与驱动信号回答这些问题。你可以从录像找到异常，回到原始轨迹复核，再让策略在同一张工单上选择重试、交付或停机隔离。

## 工单录像与失败案例

| B01 · 空中交接 | D01 · 跨窗接驳 | F02 · 入箱合盖 |
|:---:|:---:|:---:|
| [![双臂同时夹住麦克风](qualification/film08/B01/frame.png)](qualification/film08/B01/film.mp4) | [![机械臂从小车卸料，准备放上输送盘](qualification/film08/D01/frame.png)](qualification/film08/D01/film.mp4) | [![左臂撑盖，右臂送件入箱](qualification/film08/F02/frame.png)](qualification/film08/F02/film.mp4) |
| [▶ 17.7 秒](qualification/film08/B01/film.mp4) · [接触误判](qualification/film03/B01/film.mp4) | [▶ 32.8 秒](qualification/film08/D01/film.mp4) · [装盘中止](qualification/film03/D01/film.mp4) | [▶ 14.4 秒](qualification/film08/F02/film.mp4) · [撑盖失败](qualification/film06/F02/film.mp4) |

三段主片使用同一组公开初态 `L0 / 1000`。Isaac Sim RTX 按实际运行的物理状态重渲染，画面标注仿真时间。点击图片打开 MP4。克隆后可在浏览器中打开 [本地验收台](qualification/index.html)，按工单切换首轮、重试和判项，查看全部 136 次尝试。

以 **B01** 为例，i10H 须先独立举升至少 100 ms，双臂在空中连续共持至少 80 ms，i5H 接管后独持至少 100 ms，最后在 B 台释放并连续稳放至少 500 ms。统一批次测得共持 **518 ms**、稳放 **2,454 ms**。首次运行虽已放到台面，触点归属用了错误时刻的夹爪姿态，导致误判。[原始轨迹](qualification/live08/B01/physics.npz) · [判定记录](qualification/live08/B01/expert.json) · [失败分析](docs/qualification.md)

## 同一张工单，三种结局

D01 要求小车送来工件，机械臂装盘、按键启动，载盘过窗后在交接区停稳。恢复实验沿用同一起点，设备端可以限制首次按键行程，或在输送途中设置机械止挡。策略读取编码器、按键、接触和光学信号，事先看不到故障类别。

| 单站对照 · L0 / 1000 | 公开反馈规则 | 首帧开环计划 |
|---|---|---|
| 正常 | 到位后停带，盘内工件连续稳定 1.108 秒 | 交付完成 |
| 首次按空 | 实测行程 1.383 mm，低于 4 mm 门槛。发现未使能后重新按键，完成交付 | 未重试，载盘仍在起点却申报交付 |
| 持续堵转 | 确认带电停滞，撤驱动、复核、撤臂，申报隔离 | 独立保护接管停机，未完成自主隔离 |

这组[单站实测](docs/paired-results.md)共六个回合，两种策略各跑三种工况。保护接管单列，计分保留误报与未交付。高层策略通过 [公开技能接口](docs/skills.md) 请求动作，底层技能使用仿真几何和工位标定。在线观测为结构化传感信号，RTX 录像仅供复查。公开初态可用于复现实验，尚未开放模型盲测排名。

## 从哪里开始

| 你想做什么 | 从这里进入 |
|---|---|
| 看机器人完成工单 | [48 项录像与判定](qualification/README.md) · [双臂交接](examples/handoff/wide.mp4) · [传送车间](examples/workshop/wide.mp4) |
| 选择布局、物体和起点 | [查询工单](docs/start.md) · [物体目录](catalog/data/objects.csv) · [布局与初态](catalog/README.md) |
| 在自己的机器上复现 | [CPU 回放与 GPU 仿真](docs/start.md) · [软硬件要求](docs/setup.md) · [录制仿真](docs/qualification.md) |
| 研究策略何时应该重试 | [可见信号与动作](docs/skills.md) · [故障恢复对照](docs/paired-results.md) · [如何检验接触和停机](docs/signals.md) |

## 覆盖范围与证据边界

| 可核查的内容 | 已有证据 |
|---|---|
| [工单目录](catalog/README.md) | 8 个任务族、48 张工单、100 类目录物体。每张工单有 5 个布局，每个布局有 10 个公开初态，共 2,400 组。 |
| [第三阶段统一批次](qualification/summary.json) | 每张工单取一个初态，带真值的规则控制器按原判据通过 48 项。对同一批轨迹进行[独立复判](reports/signals/history.json)，39 项满足、1 项未达、8 项缺证。 |
| [策略对照](reports/paired/cases.jsonl) | B01、C04、D01、D06、H02 提供公开技能实验。配重测试比较完整反馈、首帧开环、遮挡称重与类别查表，分别核查分流选择和实际交付。 |
| [麦克风物理](docs/mic-transfer.md) | 62 g 麦克风的碰撞几何、滚阻和搬运速度分别对照。[单站接触复核](docs/clock-contact.md)检查夹持期间是否仍有外加滚阻。[实机标定表](calibration/README.md)列出待测参数。 |

本仓与 [MuJoCo 版](https://github.com/terrense/aubo-rua-mujoco-bench) 共享[工单、布局和初态定义](catalog/data/)。跨引擎比较还需对齐权限、时钟和判据。[逐步对照](docs/peer-evidence.md)展示了双臂交接和传送带最早出现差异的位置。[单站实测](docs/native-linux.md)中全速决策等待仍未达到 4 ms 跟时要求。全部仿真结果限于相应配置与开发初态，不能外推到实机。

[原始判据](docs/protocol.md) · [独立信号检查](docs/signals.md) · [传送车间](workshop/README.md) · [两端静置对照](docs/reset-onset.md) · [来源与许可](NOTICE.md)
