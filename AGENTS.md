# 换机后从这里开始

## 第一条　执行[项目最高优先级隔离约定](PROJECT_CHARTER.md)

正式评测只接受经验证的传感器接口。策略和反事实世界模型必须在隔离边界内，只能使用公开工单、权限、自身动作与合法传感器历史。禁止真实环境分叉、读取私有文件、向策略回传分数、用特权信息更新经验或以旧接口替代失败的沙箱。先验证，后实测。旧版 2,400 条规则参考和两批 36 格均为历史开发诊断。传送带当前入口见[麦克风工位与分段验收](docs/pilot.md)，基础边界见[隔离协议](docs/sensor-isolation.md)。

D01 当前用 `benchmark.pairing.pilot_run`。先读公开规格、再独立检查 `guest.jsonl` 和模型请求。旧物理判分信封 `frames.jsonl` 不是发送给客体的消息。切勿把接管前的参考动作当作语言模型输出。协议、动作语义或代码变动后重新离线准入。逐步控制下三个完整工单全部通过才可扩跑，接管成绩不得替代。只把脱敏统计放进 Git。

## 2026-12-28　历史开发入口与实验归档

换机先读[工单范围](docs/benchmark-scope.md)、[配对协议与复判](docs/paired.md)、[恢复实验](docs/recovery.md)、[恢复记忆复现](docs/recovery-method.md)及最新 [日志](EXPERIMENT_LOG.md)。48 项真值参考、5 项公开交互与 D01 单起点的在线实测分开计分。调用模型须显式许可，默认离线。不要把本地运行目录、账本、API 请求或凭据提交到 Git。上游 RUA 和原始基线保持可追溯。旧版严格记忆的原始工单、只靠先前分叉的同帧选择与单步重放不能混算。



## 长期主线　RUA-FactoryBench

先读 [用户确认的项目约定](PROJECT_CHARTER.md)，再读 [1.0 第三阶段入口](benchmark_release/stage3/README.md) 与 [日志](EXPERIMENT_LOG.md)。研究工业环境下 RUA 和 VLA 的实时协作操作、故障恢复与决策评测。最多两台六轴机械臂，单臂可用，小车可选，允许传送带、按钮、抽屉、料架、夹具等设备。双龙门仅保留历史档案。当前用 MuJoCo 做 1.0，未来用 Isaac Sim 做 2.0，用户计划联合两版写一篇论文。以下旧版本号、旧范围和旧里程碑为历史说明。

当前开发代码在 `benchmark/stage3`，复用第二阶段和原有工位实现。在数据盘安装 requirements.txt，运行 `python -B -m benchmark.stage3.audit --require-replay` 检查 48 项任务、240 组任务布局、2,400 个初态的逐例证据与 240 个分层重放摘要。需全量重新积分可执行 `python -B -m benchmark.stage3.run --verify --jobs 3`。用 `--out runs/new` 在独立目录实验。不要把开发集可解性或证据变异当成在线策略跑分。

先查 [百件直抓清单](benchmark_release/stage3/objects.csv) 和 [工单规格](benchmark_release/stage3/tasks.json)。100 类各有两项不同直接举升见证，包含等比缩小和简化碰撞几何。保留双指、离台和工艺约束。按工艺使用料盘、专用机构，不能再把百件套在统一托盒里。H02 质量为称重工况设定。A01/H02、A06/H01 是两组互补覆盖，E06 是整盘操作，D06 是安全撤离。下一阶段优先独立留出未用于调参的初态和布局，再做故障、时间档、观测与动作接口的公平性验证。当前不调用线上模型。保留协议版本和失败历史。

## 历史样板　原传送车间

先读 [单车间协议与复现](benchmark_release/shopfloor/README.md)。限定 AUBO i10H、i5H、西门小车、正送过窗与空盘回程。沿用 MuJoCo 500 Hz、用户 RUA 快照与源尺寸自由物体。代码入口为 `benchmark.shopfloor`。当前五物体离线资格 20 次，麦克风对照 16 次、18 次反事实干预，3 次额外轮询诊断。默认不调用模型或扩场景。单初态开发记录，不能解释为论文测试集表现。只改初态或动作也要新建记录，保留实测失败，恢复接管不能记作模型成功。所有工作放在数据盘。

## 前序实验　双臂直接抓取试点

先看 [试点与复跑](benchmark_release/duopilot/README.md)。i10H 和 i5H 操作自由物体，主入口为 benchmark.duopilot.run。双龙门仅作独立工位。当前仅这五件开发样本，待用户查看对照视频并确认，再扩到 100 类。保留既有基准、分支数据与判分门槛。

## 历史旁线　Factory 1.2

阅读 [发布协议与复跑](benchmark_release/factory_v1/README.md)和[校验日志](EXPERIMENT_LOG.md)。在 D 盘实体仓库运行 `python -B -m benchmark.factory.release`，再用 `python -B -m benchmark.factory.suite --split test` 查看 960 个计划条件。单条入口是 `benchmark.factory.run`。模型只接收结构化快照。测试集按配置保留，禁止向策略转发 witness、浏览器或评估端文件。默认不调用外部模型。新增策略只在 train 和 dev 开发，评测按模型独立新目录留档。上游 RUA 快照不动。新工位共 30 个，独立于旧版 1.0 和 1.1。已完成参考资格审查和四档开发集抽测，未完成外部模型跑分。不要提前把参考成绩解释为 LLM 性能或实机成功率。

## 1.1 之后的独立研究

先读 [RUA × DeepSeek](docs/online_workshop.md)、[时间对照](docs/latency_study.md)、[新装配工位](docs/industrial.md)和[对标记录](docs/research_gap.md)。数据位于 `benchmark_release/research`。复验默认离线，不主动请求模型。避免将真值和回执日志作为完整输入传给策略。新运行请使用独立的输出目录，并将工作区、大文件、临时目录和依赖缓存放到用户指定的数据盘。本机已迁移至 D 盘，优先在该盘的实体仓库内操作，避免从旧的兼容入口创建大文件。

## 历史交接　维护 MuJoCo 1.1 和冻结的 1.0

先读 [1.1 数据与复核入口](benchmark_release/v1_1/README.md)、[覆盖范围](docs/coverage.md)、[车间回合](docs/workshop.md)、[策略与机体](docs/interfaces.md)、[导航与建图](docs/mobile.md)。当前交付仅含 MuJoCo。Isaac Sim 属于未来另行启动的 2.0。届时迁移任务描述、事件定义和负例，单独校准动力学与时间预算。

从仓库根运行 `python -m benchmark.audit11` 和 `python -m unittest discover -s tests`，再依照数据索引复判 1.1 各项实验。默认脚本和离线模式。勿启动实机或将 ROS 发布到外部网络。机体可更换，赛道须分别统计。不能把 RUA 脚本、专家控制带回放、模型在线调用和跨机体演示合并计分。

## 1.0 的保留与未来后端对照

1. 先读 [当前协议](docs/protocol.md)、[完整案例](docs/case_study.md)、[时序边界](docs/timing.md) 与 [Isaac Sim 工程交接](docs/ISAAC_SIM_2_HANDOFF.md)。本仓库的 `v1/`、`v2/` 都是旧的 MuJoCo 原型，目录 `v2/` 与 Isaac Sim 无关。标准化版本在 `benchmark/`，发布数据在 `benchmark_release/v1/`。
2. 从仓库根运行 `python -m benchmark.score --out benchmark_release/v1 --check`，无需 MuJoCo 或 GPU。安装依赖后再跑 `python -m unittest discover -s tests` 和 `python -m benchmark.demo runs/first_review`。原始批次只读，文件校验有差异时先定位证据。
3. 2.0 先单独建立 Isaac Sim 后端和统一事件输出，使用相同的工位定义、米制坐标、公开输入和独立裁判。以种子 0 麦克风的正常、复合、卡滞任务做校准，先比静态几何、接触与互锁，再比时序与结局。原平台严格小于 405 mm 的接取边界及控制行程上限会放大离散时间差。记录差异后再设计跨引擎容差，不要修改 1.0 的历史成绩。
4. 保留脚本策略、模型离线重放、全新在线调用和视觉探针的独立标签。尚未完成 Isaac Sim 实现、VLA 全任务评测、模型微调与实机验收。公开发布前核对资产许可。默认工作在纯模拟、离线模式。

## 旧版资料索引

这是双臂递送仿真研究工作区。研究目标是比较故障后的决策、验证、恢复和安全停机，以及 RUA 与 VLA 的共用评测。当前有技能和连续控制接口，以及两种仿真机体的过程裁判验证。训练后 VLA、同策略跨机体迁移、实机验证和模型微调还没做。默认用中文汇报，区分脚本、在线模型、离线重放和新实验。

## 第一次接手

1. 先读 [README](README.md)、[实验日志](EXPERIMENT_LOG.md)、[分支研究](counterfactual/README.md)、[原研究衔接](RESEARCH.md)。用 `git status --short` 确认现有修改。
2. 在仓库根目录使用 Python 3.11 虚拟环境，`python -m pip install -r requirements.txt`。路径尽量短，Windows 可用 D 盘下的英文目录。CPU 即可做物理和离线重放。
3. 执行 `python tools/check.py`，再执行 `python llm/recheck.py --jobs 2`。前者核实归档，后者重放 20 个模型回合，不联网。跨系统的数值差异按首个分歧排查，保留原判，不要降低校验精度来获得通过。
4. 复现实验用 `python counterfactual/study.py --out runs/cf01 --jobs 3` 和 `python counterfactual/search.py --out runs/scan01`。新目录名必须未被占用。只查反事实配对可用 `python tools/check.py --study-only --study runs/cf01`。原始统计断言针对随仓库归档的分布。新实验需注明口径。
5. 默认离线。在线请求有费用，入口为 `llm/flash.py`，使用交互式隐藏输入或进程环境变量 `DEEPSEEK_API_KEY`。不要把凭证写进代码、参数、提示、报告或提交。当前任务无需连接 ROS 或机械臂。

## 哪个文件决定了什么

- 物理与脚本基线分别在 `v1/`、`v2/`。V2 的 6,864 行是脚本决策步骤。动作和参数格式需先映射到 RUA 接口。导出中含物理证据的文件只供审计和评估。
- 当前闭环入口是 `llm/bridge.py`。它加载 `llm/sim/`，修改 `v2/` 不会改变当前闭环。优先在新实验脚本或适配层扩展，保留 `llm/upstream/` 的 Git 对象校验。来源为 [原项目](https://github.com/terrense/ros2-multimodal-robot-collab) 的 agent_harness 快照。
- `llm/base_adapter.py`、`llm/line_adapter.py` 负责可用技能与互锁，`llm/compare.py` 适配旧规则。任务声明须与独立终态核验一致。unknown 表示执行结果未决，不能自动重放抓取、松手或按钮切换。
- `counterfactual/study.py` 做同状态分支和基于公开条件的单步记忆检索。`counterfactual/search.py` 在停带后搜索检查动作，借用成功示范末段。二者均为本仓库的 MuJoCo 实验，不要改上游平台标签来冒充原项目验收。
- 历史证据在 `v1/run`、`v2/run`、`llm/{deepseek,probe,rules}` 和 `counterfactual/{run,scan}`。新增实验放入独立目录。正式归档时带上配置、代码版本、种子、逐步回执、失败例、裁决、统计和复现命令。报告不要只挑成功视频。

## 早期建议（历史）

先冻结故障族和留出集，再做对照。比较规则、有限重读、无验证记忆、验证记忆与在线模型。优先加入真实推理等待期间的连续输送、传感器冲突、窗口错过与持续遮挡，给不可恢复情况定义正确停机条件。记忆按公开条件召回，复查当前能力与互锁，写入前做同状态分支和独立复验。将命中但无增益、错误放行和拒绝也计入分母。冻结测试集后再做 SFT 与偏好训练，按物体、布局、种子和故障组合分组隔离。
