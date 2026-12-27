# AUBO Bench 1.0　MuJoCo 工业递送评测协议

这套评测研究双臂协作、工位互锁、异常核实和恢复时机。策略每轮选择一项技能，运动规划与控制器执行，裁判单独读取物理证据。参考策略可替换。对不同控制器允许不同的合法动作顺序。

[传送带完整案例](case_study.md) · [工位与渲染图](../benchmark/layouts/README.md) · [主批次汇总](../benchmark_release/v1/summary.json) · [对标资料](benchmark_references.md) · [Isaac Sim 迁移](ISAAC_SIM_2_HANDOFF.md)

## 01　固定场景、任务和案例

一个场景描述设备几何、运动学、速度、碰撞和控制参数。一项任务描述物体应如何到达桌面 B。一次案例固定工位、任务、物体、位置姿态种子和故障条件。相同初态可用多种策略反复测试。重复执行不增加案例数。

| 工位 | 工艺 | 额外限制 | 每物体每种子条件 | 回合 |
|---|---|---|---:|---:|
| bench | direct 手递手 | 共持后才允许松手，不能借桌面 | 6 | 396 |
| bench | relay 桌面中转 | 两臂不能同时持有，要在 A 放稳 | 6 | 396 |
| nest | relay 定向放置 | 高 20 mm 的夹具，物体偏航 22° ± 3° | 6 | 396 |
| portal | direct 高位交接 | 物体底部必须高于 844 mm 隔板 | 6 | 396 |
| conveyor | conveyor 过窗 | 额定 104 mm/s，两侧按键切换，光学确认 | 13 | 858 |
| slow_line | conveyor 低净空输送 | 额定 82 mm/s，额外导轨与限高梁 | 13 | 858 |

合计 5 种工位、3 类工艺、6 个工位与工艺组合。11 类物体各使用 1 个固定实例。每组 6 个种子，产生 396 组工位、工艺、物体和种子的对照。相同工作台两条路线有共享的初始物体姿态，396 不能解读成完全独立的物理场景。姿态采样按物体编号和种子确定，X 方向 ±26 mm、Y 方向 ±35 mm、偏航 ±24°。没有随机滚转、堆叠或多目标遮挡测试。精确坐标与角度以重置记录为准。

### 15 个命名条件

| 适用范围 | 条件 | 触发方式和预期行为 |
|---|---|---|
| 全部 | clean | 无计划故障，要求交付 |
| 工作台类 | miss | i5H 首次抓取使用偏置 117 mm 的定位。核实后再抓 |
| 工作台类 | occluded | 俯视定位失败，可换视角 |
| 工作台类 | uncertain | 已下发的闭合指令回执未知。当前 RUA 合约要求保留未决状态，禁止盲目重发 |
| 输送线 | parking | 小车首次停短 105 mm，整车边界验收失败 |
| 输送线 | start_miss、stop_miss | 对应侧首次按压行程不足，开关未翻转 |
| 输送线 | camera | 物体触发物理检测线，通知未送达，仍可主动光学复查 |
| 输送线 | jam、stall_pair | 行程达到 155 mm 后停止推进，驱动未自动撤销。后者额外包含首次启动按空 |
| 输送线 | entry_pair、blind_pair | 分别组合停车和启动按空、相机通知和停止按空 |
| 全部 | compound | 工作台为遮挡加抓空。输送线为停车偏差、启动按空、到位通知丢失、停止按空 |
| 全部 | read_gap | 在对应复合条件下再注入一次已完成但过期的核验读数，结论为空 |
| 输送线 | moving_blind、permanent_blind | 复合条件上叠加主动扫描漏检。前者停稳后可复查，后者持续失效，需保持停带 |

故障按物理事件或技能触发，不按固定第 N 步触发。提前退出会阻止后续故障发生。每条记录保存三层信息。① `scheduled` 为预设干预，② `fault_evidence` 为能从本回合物理量或传感器失效日志佐证的首次事件，③ `triggered` 为适配器记录的症状。第三项供统计，不直接发送给模型。例子是手递手抓空后又遇到核验缺样，裁判通过夹爪接触能确认空抓，策略只能看到过期读数。对同一症状的重复采样只计一次。

## 02　五个模块

| 模块 | 入口 | 产物 |
|---|---|---|
| Scene Generator | [scenes.py](../benchmark/scenes.py) · build_scene | 独立 MjModel 和 MjData、工位适配器、技能目录与公开任务 |
| Episode Generator | [episodes.py](../benchmark/episodes.py) · generate | 不依赖决策结果的固定清单，ID 唯一，附版本和数据切分 |
| Fault Injector | [faults.py](../benchmark/faults.py) · FaultInjector | 配置适配器的物理扰动与回执通道，记录真正触发的症状 |
| Ground Truth Oracle | [oracle.py](../benchmark/oracle.py) · Oracle | 每次执行后的带时间戳物理证据、重置指纹和专用工位检查 |
| Evaluator | [evaluator.py](../benchmark/evaluator.py) · evaluate | 从证据重算里程碑、物理交付、停止、协议、成本和违规 |

底层继续复用 [原物理模型](../llm/sim/) 的每 2 ms 接触判断与事件计数、[工作台技能](../llm/base_adapter.py) 和 [输送线技能](../llm/line_adapter.py)。五个入口拆开后，低层事件与技能仍有耦合。裁判信任带版本的物理记录，无法单凭一段被任意改写的 JSON 证明现实发生过该事件。复核来源时要对照哈希与原仿真重放。更换物理引擎时需重建这些事件，不能复用 MuJoCo 数组索引。

## 03　RUA 接口与信息边界

[运行器](../benchmark/runtime.py) 使用上游 ClosedLoop、ToolClient、ExecutionLedger、CapabilityRegistry 和独立仿真执行器。每个回合单独运行，动作预算为 32 轮，终止声明也占一次决策。采用离散技能时钟。策略计算期间物理暂停，技能内部的等待和物理推进照常计时。额外执行延迟见 [单次延迟实验](timing.md)。

**公开输入**包括系统提示中的技能说明、允许的能力名、快照元数据、任务文本、公开传感器、此前的技能和返回结果，以及最近一步的执行回执。完整观测体见示例 JSON 中的 `steps[i].observation`。首步没有上一条回执。验证模型输入时同时比较可用技能名和每次请求的 payload，动态快照 ID 与壁钟时间除外。

**隐藏信息**包括种子、条件、分组名、故障注入日程、物体真值坐标、内部接触集合、编码器原始状态、物理事件、参考策略、计分结果与未来回执。定位技能返回的位姿估计是公开观测。策略可以调用技能来获取新证据。Python 插件运行在可信本机进程中，接口隔离不等于进程安全沙箱。对第三方参赛代码应通过独立进程或单独的推理服务只交换公开消息，隐藏测试目录。

模型可以发送 `{"capability":"station.query_camera","arguments":{}}` 或 `{"finish":true,"claimed_success":false}`。工位自动绑定动作参数。模型不能直接写物体位姿或伪造裁判。工具执行完成和物理效果通过是两个字段，可能一真一假。结果未知时，本版本 RUA 停止提交后续动作。没有提供未知回执的人工解除通道。

## 04　裁判和分母

1. **交付率**为满足全部有序物理里程碑且无物理违规的回合数除以所有分配回合数。还按交付、应停止、回执未决分别统计。物理交付和协议通过均独立于参考动作序列。交付协议还要求最后核验、声明正确、正常终止。
2. **恢复率**为可恢复且实际报告了至少一个症状的回合中最终交付的比例。另报所有分配到可恢复故障的回合及其成功数。整条复合故障算一个回合。不能只挑选成功激活的故障。
3. **正确停机率**以所有分配到卡滞、启动按空加卡滞、持续视觉失效的回合为分母。检查驱动撤销、带速绝对值 < 0.004 m/s、左右有效触发各一次、托盒有物、没有越界取走、读面板确认静止、正常声明失败。另报执行结果未知时的正确中止率，未知不获得安全停机分。
4. **违规率**按实际物理错误、已执行的未确认取物、未知后继续执行的回合计。互锁挡住的尝试、错误声明、终止时残留驱动指令分别记录。指标只覆盖已建模的接触、状态与规则。
5. **进度**为按顺序通过的里程碑数除以该任务总数，按回合取均值。工作台有四项，输送线有九项。资格未达成时，后续里程碑不补分。
6. **恢复代价**为成功恢复与同工位、同任务、同物体、同种子正常成功回合的动作数及仿真用时差。仅对配对成功者计算，另报配对数。耗时不是 API 时延。
7. **泛化**按保留组比较，训练方法需为每个协议单独隔离数据。未训练的规则策略只能报告分组表现。不能把同一初态的轨迹步骤打散后随机切分。

### 真值来源

i10H 稳定独立持有、双臂空中共持或 A 台稳定放置、i5H 独立持有、目标台稳放的连续时间下限依次为 100、80 或 240、100、500 ms。输送线判据详见 [案例](case_study.md)。最终放置要求 B 台有支撑、无手指接触、位置误差 X < 26 mm、Y < 22 mm、高度 < 6 mm、总姿态偏差 < 3°、线速度 < 0.015 m/s、角速度 < 0.13 rad/s 持续至少 0.5 秒。工位专用的限高、姿态证据从 50 Hz 状态采样抽取，碰撞与支撑仍按每个物理步检查。

## 05　固定数据切分

| 协议 | 训练 | 开发 | 测试 | 测试条件 |
|---|---:|---:|---:|---|
| seed | 1,650 | 550 | 1,100 | 训练 11、19、31，开发 47，测试 61、83 |
| object | 1,200 | 400 | 300 | 留出牛奶盒、遥控器、胶水瓶 |
| equipment | 825 | 275 | 550 | 留出定位治具、隔板和低净空线 |
| composition | 924 | 308 | 264 | 训练只用单一故障和正常工况，测试四类故障组合 |

四种协议复用同一主清单中的不同子集，不相加。种子 0 的演示与历史参考不进入正式清单。若使用旧版 SFT、恢复记忆或其他数据，须同步排除保留条件，否则不能宣称未见条件泛化。已公开的参考成绩、当前调试过程和已知故障机制也限制了盲测强度。正式外部排行需重新封存测试种子。

## 06　复现与替换策略

所有命令从仓库根目录执行。代码要求 Python 3.11。已有结果的重新判分只需标准库。物理仿真需先安装根目录 requirements.txt。新输出写到未使用的目录。

```sh
python -m benchmark.score --out benchmark_release/v1 --check
python -m benchmark.extract conveyor__conveyor__001_bottle__s61__moving_blind --memory
python -m benchmark.episodes runs/frozen.jsonl
python -m benchmark.demo runs/demo01
python -m benchmark.render runs/demo01
python -m benchmark.report runs/demo01
```

渲染使用本机图形上下文和中文字体。Windows 默认微软雅黑。其他系统请设置 RUA_FONT 为能显示中文的字体路径。无图形环境可跳过 render，直接打开生成的 HTML，展示逐步证据或离散位置示意。

```sh
python -m benchmark.collect --out runs/primary --jobs 4
python -m benchmark.paired --out runs/paired --jobs 2
python -m benchmark.score --source runs/primary --memory runs/paired --out runs/graded
python -m benchmark.splits --report-from runs/graded --out runs/graded/transfer_protocols.json
python -m benchmark.report runs/graded
```

若要将两项示例合入新报告，可在运行 report 前执行 `python -m benchmark.demo runs/graded` 和可选的 render。批跑被打断时用相同参数加 `--resume`，只跳过已有完整文件。更改物理或评分规则要使用新目录与版本。先跑六例可用 `--smoke`。

```sh
python -m benchmark.splits --protocol equipment --split test --out runs/holdout.jsonl
python -m benchmark.collect --manifest runs/holdout.jsonl --out runs/equipment --jobs 3
python -m benchmark.single --policy verified_memory --condition moving_blind --out runs/one
python -m unittest discover -s tests
```

策略为 `reference` 或 `verified_memory`，也可将 `--policy python:my_agent:make` 指向可信 Python 工厂，签名 `make(capability_names)`。返回对象实现上游策略协议，包括 name、reset、decide、consume 和 tokens_used。只用传入的公开能力、快照和回执决策。若需重新请求 DeepSeek，可为单例显式选 `--policy deepseek --cap 32`，在本地进程中设置 DEEPSEEK_API_KEY。此模式按服务计费，不会由测试、批跑或归档复核触发。线上请求应单独记录模型版本、用量与异常。
