# AUBO 双臂递送 · MuJoCo 与 RUA

## 1.0 发布时的归档说明　[回到当前版本](README.md)

[正式成绩与归档](benchmark_release/v1/README.md) · [机器可读汇总](benchmark_release/v1/summary.json) · [主清单](benchmark_release/v1/episodes.jsonl) · [实验日志](EXPERIMENT_LOG.md)

先看 [传送带复合故障的逐步判分](docs/case_study.md)，再看 [五个工位实景](benchmark/layouts/README.md)、[评测协议](docs/protocol.md) 和 [公开基准对标](docs/benchmark_references.md)。克隆后直接打开 `benchmark_release/v1/index.html`，可以拖动录像、只看 RUA 的输入、对照裁判真值与筛选案例。

![过窗递送的决策与真值](benchmark_release/v1/reference.jpg)

主清单含 **5 个物理工位、3 类递送工艺、11 种物体、15 个命名条件、3,300 个回合**。按任务、工位、物体、种子配对。独立的 244 次恢复记忆对照和 8 个延迟对照不计入主清单。模型示例使用原 RUA 框架及归档 DeepSeek 响应。主批次由相同框架下的脚本策略执行。

| 环节 | 代码 | 使用场景 |
|---|---|---|
| Scene Generator | [scenes](benchmark/scenes.py) | 仿真几何、速度、抓取与治具 |
| Episode Generator | [episodes](benchmark/episodes.py) · [splits](benchmark/splits.py) | 固定种子、按物体或工位留出、组合测试 |
| Fault Injector | [faults](benchmark/faults.py) | 在物理或技能事件上注入干预 |
| Ground Truth Oracle | [oracle](benchmark/oracle.py) | 记录隐藏状态和物理证据 |
| Evaluator | [evaluator](benchmark/evaluator.py) · [score](benchmark/score.py) | 离线重判，独立统计交付、有效停止和未知中止 |

新电脑请从 [交接入口](AGENTS.md) 与 [Isaac Sim 2.0 工程交接](docs/ISAAC_SIM_2_HANDOFF.md) 开始。2.0 指计划中的下一代基准。当前发布实现使用 MuJoCo。复算历史批次与此版本的命令不同。

```sh
python -m benchmark.score --out benchmark_release/v1 --check
python -m benchmark.demo runs/demo01
python -m benchmark.report runs/demo01
python -m benchmark.collect --smoke --out runs/smoke01 --jobs 3
python -m benchmark.score --source runs/smoke01 --out runs/scored01
```

第一条只需 Python 3.11 标准库。其余物理仿真步骤先在根目录安装 `requirements.txt`。烟测和演示默认离线，不访问模型服务。另有 [RGB-D 观测与伺服探针](benchmark/visual.py) 供准备视觉策略接口，未评测 VLA 模型。

## 研究历史

用遨博 i10H 和 i5H 研究一个问题。**任务中途失败后，换一个动作能否改善真实模拟结果，又能否把这段经验用于别的物体？** 本仓库保留从规则专家、在线模型对照，到同一现场分支验证的实验。当前是纯仿真研究快照，不含机器人通信配置。

[换机交接](AGENTS.md) · [完整实验日志](EXPERIMENT_LOG.md) · [同状态恢复实验](counterfactual/README.md) · [原 RUA 设计与训练计划](RESEARCH.md)

![11 种递送物体](v2/run/objects.png)

## 先看结果

| 要看什么 | 已跑结果 | 证据 |
|---|---|---|
| 最小双臂环境 | 11 种物体 × 2 路线 × 正常和抓空。44 回合完成交付，另有 2 个持续故障对照 | [V1](v1/run/results.json) |
| 随机初始位置和偏航、加入过窗输送 | 462 回合中 429 次交付，363 个触发故障回合中 330 次恢复交付。其余 33 次卡滞按停 | [V2](v2/run/summary.json) |
| 同接口下的 RUA 在线模型与脚本 | 麦克风、种子 0，共 20 对。DeepSeek Flash 与脚本各交付 14 次。卡滞按停分别为 0/2 和 2/2 | [逐例对照](llm/comparison.csv) |
| 把模型的局部动作加入规则专家 | 麦克风提取 2 条重读记忆。相同缺样模式、另 10 种物体的 60 对测试，脚本 0/60，加入记忆 60/60 | [配对统计](counterfactual/run/summary.json) |
| 运动时相机持续失效 | 麦克风上搜索停带后的检查动作，另外 3 种物体上原规则与立即重查各 0/3，停稳后复查 3/3。持续失效 4 例均保持停带 | [三组对照](counterfactual/scan/summary.json) |

各行任务和计分口径不同。最后两行使用冻结的脚本加局部修复，均为离线实验。没有训练新权重。数据只支持指定工况下的结论。V2 的 6,864 条是逐步监督样本，按用户输入原文去重为 4,279 种，含大量相同前缀和正确中止。请先按回合及故障族隔离训练集和测试集。

## 从新电脑开始

仓库为私有，请使用有权限的 GitHub 账号。以下命令用于 Windows PowerShell。其他系统可在相同版本的 Python 虚拟环境中执行对应的 Python 命令。

```powershell
git clone https://github.com/terrense/aubo-rua-mujoco-bench.git
Set-Location aubo-rua-mujoco-bench
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools/check.py
.\.venv\Scripts\python.exe llm/recheck.py --jobs 2
```

依赖装好后，以上两项检查无需显卡、API 密钥、ROS 或网络。检查覆盖归档计数、动作回执、状态指纹和分支结论。重放按归档响应重建 20 个模型回合，在本次原环境中 20/20 逐项一致。不同硬件和求解器版本可能引入浮点差异。

克隆后直接用浏览器打开 `llm/index.html` 查看逐回合模型对照，打开 `v2/run/index.html` 查看三条路线，打开 `v1/run/index.html` 查看原型。请保留相邻目录。GitHub 页面展示 HTML 源码。

## 两个值得追踪的失败点

- [模型传送带失利回合](llm/probe/conveyor__read_gap/steps.json) 中，装载传感器没有给出结论。第 10 次模型调用提出重新读数。把它放回同一失败现场，其他决策交回原专家，25 步通过交付核验。原模型整回合仍计为失败。[查看分支](counterfactual/run/fork_conveyor.json)
- [相机失效的麦克风回合](counterfactual/scan/018_microphone__s0__moving.json) 中，输送带已经停稳，编码器确认进站，旧光学结果为阴性。在 5 个检查技能中搜索，只有重新查相机能满足后续抓取前提。相机仍无证据时不执行抓取。[查看反例](counterfactual/scan/018_microphone__s0__permanent.json)

## 资产与研究范围

机械臂采用 [AUBO 官方 H 型号描述](v1/aubo/SOURCES.md) 和自建双指夹爪，11 类物体取自 [RoboTwin-OD](v1/assets/provenance.json)，保留原始选中资产及简化碰撞模型。框架来自 [原 RUA 项目](https://github.com/terrense/ros2-multimodal-robot-collab) 的 [固定快照](llm/upstream/sources.json)。各上游资产权利与许可分别适用。转为公开仓库前请逐项核对再分发条件。

当前模型获取技能回执和结构化传感器，关节轨迹由技能执行器生成。图像感知 VLA、在线学习、跨机体验证、实机安全性均未验证。本仓库没有保存密钥、私人聊天原文、解释器及依赖缓存。
