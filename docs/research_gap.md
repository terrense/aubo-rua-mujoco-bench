# 从脚本验收到可比较的实时评测

[回到主页](../README.md) · [主清单](../benchmark_release/v1/README.md) · [车间](workshop.md) · [能力清单](coverage.md) · [早期调研](benchmark_references.md)

本文以标签 `mujoco-v1.0.0` 和 `mujoco-v1.1.0` 的已发布数据为审计边界。新增对比实验应单列。**最值得检验的问题是，两个策略面对同一故障时，有没有在物理窗口关闭之前取得足够证据、完成处置并撤销驱动。** 只测正确动作的比例会漏掉时机，只测交付率又会误罚必要停机。

## 满分、参考轨迹与真值

- **判分依据**来自任务规范与受信仿真端。工单规定目的地、交接方式、顺序、姿态和时间约束。裁判从接触、支撑、速度、驱动、时序和真实事件独立判断。按键调用成功、模型声称成功、与脚本选了相同动作，均不足以证明交付。
- **参考轨迹**提供案例可解性的证据。每个主榜实例应有至少一次从冻结初态、在规定信息和动作权限内可复验的合规完成记录。目标为持续卡滞处置时，成功记录应是撤销驱动、确认静止并报告未交付。允许不同解法。仅有全知脚本可解时，另标物理可达，继续验证公开信息是否足够。未找到解的实例留在待核验集，保留淘汰原因与数量，避免按照某一参评模型的能力过滤题目。
- **规则基线**用于比较策略。车间 1.1 的 132 个脚本回合，99 次完整往返、33 次按要求停机。正常、四重故障、回程按空、持续卡滞分别只有 33 个配对初态。[首批 44 例](../benchmark_release/v1_1/workshop/summary.json)和[另两组种子 88 例](../benchmark_release/v1_1/workshop/holdout/summary.json)验证了指定初态下的逻辑。不能由此推断未见工况或在线模型的恢复率。

### 一个能回答“规则专家必须全对吗”的实际反例

对 [1.0 主批次逐例结果](../benchmark_release/v1/results.jsonl) 提取 `split=test`，再用案例 ID 和初态指纹 `reset_sha256` 对齐 [冻结恢复记忆结果](../benchmark_release/v1/memory_results.jsonl)。原规则按协议通过 924 / 1,100。剩余 176 例均找到了同初态的成功对照，包含核验缺样 132 例和运动时漏检 44 例。**这只能说明该测试切分每题都有至少一条按协议通过的记录。** 没有单一参评策略在这 1,100 例上拿到由两者择优拼合的分数。重读、停带再查等决策依据见[反事实对照](../counterfactual/README.md)。

可在仓库根用 Python 3.11 标准库复核这组交集。

```python
import json
from collections import Counter
from pathlib import Path

base = Path("benchmark_release/v1")
def rows(file):
    return [json.loads(line) for line in (base / file).read_bytes().splitlines()]

test = [r for r in rows("results.jsonl") if r["split"] == "test"]
failed = {(r["id"], r["reset_sha256"]): r for r in test if not r["protocol_ok"]}
ok = {(r["id"], r["reset_sha256"]) for r in rows("memory_results.jsonl") if r["protocol_ok"]}
print(len(test), sum(r["protocol_ok"] for r in test))
print(Counter(failed[k]["condition"] for k in failed.keys() & ok))
assert set(failed) <= ok
```

[RUABench 论文附录 A.3–A.4](https://ruabench.github.io/paper/RUABench.pdf#page=29)先让物体静置并冻结初态，再用参考专家检查实例可解性。评测实例对应的参考轨迹不进入训练集。能离线完成不意味着相同脚本、模型或相同粒度的工具能在严格实时档完成。正式比较应在运行前锁定实例，不能在看到某个模型的结果后删掉它没有做对的案例。

## 35 毫秒的正确含义

[车间麦克风四重故障](../benchmark_release/v1_1/workshop/compound/case.json)在 28.400 s 主动复查时，盘心位置约 287.251 mm，带速 104 mm/s。直达接取窗口上界 405 mm 约有 1.132 s。原控制器仍要执行第一次停止按空、面板核验、第二次按停和制动。最终盘心为 401.344 mm，**剩余位移 3.656 mm，对应约 35.15 ms 额外恒速前进**。这是保留原动作时序下的局部估算，不能当成每次调用都有 35 ms，也不能当成所有策略共有的硬限。

前一版[单次延迟实验](timing.md)在旧输送工位主动复核后只插入一次等待，34 ms 通过、36 ms 未完成。本次在[新车间的 35 组独立控制试验](latency_study.md)中也复现了这个单次边界。另有[模型实际计时与同状态分叉](online_workshop.md)和[双龙门插接](industrial.md)，均单独归档。新车间的[位置伺服行程](../benchmark/workshop/cell.py)也有上限，初始 −242 mm 加最大行程 647 mm 恰好是 405 mm，恰在[严格接取区间](../benchmark/workshop/runtime.py)之外。到行程端点时可能出现零速但绿灯仍亮。迟停、真正卡滞、已经撤销驱动要分别记录。

### 如何借鉴 RUABench

[原论文第 4 节](https://ruabench.github.io/paper/RUABench.pdf#page=12)区分计时暂停、返回后补跑延迟和实时并行推进。只有最后一种可以检验策略在推理过程中能否收到新观测、撤销旧动作或让已提交的控制继续执行。先静置、初始化及预热，再启动统一时钟。各档保持仿真带速、机器人限速、工艺窗口和仿真时限恒定，改变的是每秒实际时间推进的仿真秒数 ρ。

| 档位 | ρ | 假设一次调用耗时 400 ms，物理前进多久 | 若此时全程保持 104 mm/s，理论前进距离 |
|---|---:|---:|---:|
| 离线 | 推理暂停 | 0 ms | 0 mm |
| 慢速在线 | 1/8 | 50 ms | 5.2 mm |
| 中速在线 | 1/4 | 100 ms | 10.4 mm |
| 实时在线 | 1 | 400 ms | 41.6 mm |

表中是换算示例，未计饱和、制动和卡滞，400 ms 不是实测模型延迟。即使慢速在线档，若这一调用完全插在上述未改变的末段动作之间，理论增量也已超过 3.656 mm。耗时发生在全局监测前、能与执行重叠或可提前武装本地控制时，不能直接相加。

- [原论文附录 B.1，表 6](https://ruabench.github.io/paper/RUABench.pdf#page=30)采用 200 Hz 物理、20 Hz 控制与相机。每个控制周期检查时钟落后量 `L = 实际流逝时间 − 仿真流逝时间 / ρ` 和从采集到送达的帧龄。按慢、中、实时三档，论文峰值上限分别为 2,250、1,250、500 ms，另在 250 ms 窗口检查持续落后量，限值为 250/ρ ms。阈值针对**平台跟时能力**，不代表动作可额外晚这么久。
- [官方评测说明](https://ruabench.github.io/docs/evaluation-protocol.html)区分平台失时和策略失败。前者标记无效，保留数量与原因，按同一冻结实例重试。策略超时、非法动作或错过窗口按失败计。在线进度分是累计里程碑分数在全时限上的平均值，提前结束时以最终值补足剩余时间。卡滞处置需独立的停机里程碑，不能沿用交付分母。
- 本项目可以保留 500 Hz 物理，给结构化观测加采集、送达、请求发出、完整动作返回、动作提交、接触生效的时间戳。既查全局跟时误差，也查关键 35 ms 附近的局部漂移。若在该窗口有明显平台停顿，应列为证据不足。无图像策略不能据此宣称做过图像帧龄验证。一次性补跑适合定位阈值，不能替代在线控制。

建议并列评两套明确分开的工具权限。第一套逐动作调用，用于暴露推理与串行回执的成本。第二套允许模型提前声明触发条件、超时和停止策略，交给本地高频控制器执行。后者也要保留真实按键接触与独立复核，所有模型获得同样工具。应单独报告模型选择的分支和本地控制器执行的分支，不能把控制器替策略作出的决定记给模型。

## 还差哪些论文证据

| 外部纯仿真或仿真赛道 | 已公开的比较口径 | 本项目最直接的差距 |
|---|---|---|
| [RUABench 论文第 3.1 节](https://ruabench.github.io/paper/RUABench.pdf#page=6)与[官方协议](https://ruabench.github.io/docs/evaluation-protocol.html) | 57 个不同流程、73 个配置、4 种机体。每配置 15 个固定布局，共 1,095 个布局。并列目标运动、过程演化、任务目标更新 | 1.0 的 3,300 例含训练、开发、测试，只有 5 工位、3 工艺、6 个工位工艺组合。1.1 的 [14 类能力](coverage.md)有复用和单例，尚缺全套冻结布局、多档实时结果和共同观测权限 |
| [RoboTwin 2.0 榜单](https://robotwin-platform.github.io/leaderboard.html)与[物体库](https://robotwin-platform.github.io/doc/objects/index.html) | 50 项任务，标准训练每项 50 条示范，干净和随机条件各测 100 次。资产库 147 类 731 实例，包含非目标资产 | 主要目标物 11 类各一件，难分辨记住某种几何和泛化到同类新实例。将正常与随机场景配对，固定训练量 |
| [LIBERO 原始套件](https://github.com/Lifelong-Robot-Learning/LIBERO)与[LIBERO-Recover 预印本](https://arxiv.org/abs/2609.05178) | 前者 130 个任务，拆分空间、物体、目标等变化。后者从策略执行失败构造逾千个恢复情境 | 当前有[种子、物体、工位、组合留出定义](../benchmark/splits.py)，还缺按切分独立训练或冻结记忆后，多策略在各类自然失败上的配对复验 |
| [ManiSkill2 论文](https://arxiv.org/abs/2302.04659)与[BEHAVIOR 2025 仿真赛](https://behavior.stanford.edu/challenge/archive/2025/submission.html) | 前者 20 任务族、两千余模型、四百余万示范帧。后者完整评测 500 次，漏交实例计零 | 不能以帧数、物理步数或提示词行数替代任务数。日程、无效、失败、漏跑、重试须可追踪。应对每一正式赛道公布固定分母 |

### 之前借鉴 NVIDIA 做了多少

[原设计笔记](benchmark_references.md)列了 NVIDIA 案例与候选工位。已发布的实现采用 MuJoCo 自建几何和控制器。下表只表示设计主题的对应关系，未导入 NVIDIA 的场景库或直接运行其训练环境。

| 官方参考 | 截至 1.1 已有 | 真正增加决策难度的扩展 |
|---|---|---|
| [仓储与 ROS 架构](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/ros2_tutorials/ros2_reference_architecture.html) | [门口调度、绕柜、整车停稳、重泊](mobile.md)。独立验证分阶段 Nav2 和局部建图 | 停车区临时被占、动态障碍阻断、重规划与任务取消 |
| [传送带系统生成器](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/digital_twin/warehouse_logistics/ext_isaacsim_asset_gen_conveyor.html) | [单线过窗、低净空、空盘逆向](workshop.md) | T/Y 分流、工单中途改道和出口满载。观察分岔前实际选路和错误货道 |
| [UR10 码垛随机化](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/replicator_tutorials/tutorial_replicator_ur10_palletizing.html) | [双龙门三物体平面分区与错序反例](interfaces.md) | 堆叠承载、底层占用、相邻箱倾覆和遮挡恢复。需测支撑图与邻箱位移 |
| [Isaac Lab Factory / FORGE](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/overview/environments.html) | [22° 治具与高位隔板](../benchmark/layouts/README.md)、质量与摩擦扰动 | 力反馈、插入深度、半插卡死、撤回重定位。需先验证接触模型与公差 |

## 多模型比较的实施优先级

1. **先把对照做公平。** 两个麦克风案例作为排障演示。正式比较前固定端点、服务商返回的模型 ID、推理档、温度、输出上限、提示模板、可见字段、工具、重试、时限与终止逻辑。模型回答仅记录公开决策和可核查的简短依据。区分首次响应、完整动作返回和执行生效，记录费用、错误及超时。无法实际调用的型号列为未测，不用其他模型署名替代。
2. **给每种故障加入可混淆的对照。** 例如自动通知消失时，分别让托盘正常移动、停稳前无法复查、持续失效和带速为零但仍有驱动。给正常回合也保留相同读数通道，检查模型是否无条件重试。用同一故障前快照分叉执行原策略、候选修复和错误替代动作，保留失败分支。
3. **先跑小规模预实验，再冻结未见集。** 一个可预算的先导设计是 3 种物体 × 4 工况 × 3 初态 × 2 档时间，共 72 回合每策略。若方案固定，再扩到现有 11 物体 × 4 工况 × 3 初态 × 4 时间档，共 528 回合每策略。每个物体与种子的各工况配对。重复调用用于观察采样波动，不能当作新增初态。已看过的开发案例与未来盲测新布局要分开。
4. **给出可解释的总表。** 并报完整往返率、按预分配可恢复故障统计的恢复率、故障触发率、正确停机率、残留驱动率、错过窗口率、时序无效率、平均进度、延迟分位数及每成功回合成本。按任务宏平均，再以初态为单位做配对区间估计，公开所有分子分母。少数案例只给逐案结论，不给模型排位。
