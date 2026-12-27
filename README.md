<div align="center">

<img src="docs/gallery/cover.jpg" width="100%" alt="AUBO Bench · MuJoCo 双臂协作与故障恢复评测">

**[快速运行](#快速运行)　·　[看车间案例](docs/workshop.md)　·　[评测结构](#评测结构)　·　[能力清单](docs/coverage.md)　·　[接入策略](docs/interfaces.md)　·　[实验日志](EXPERIMENT_LOG.md)**

</div>

# RUA-FactoryBench　工业协作与故障恢复评测

**[96 秒浏览 48 项任务](benchmark_release/stage2/overview.mp4)　·　[本地交互回放](benchmark_release/stage2/index.html)　·　[任务清单与复跑](benchmark_release/stage2/README.md)　·　[研究范围](PROJECT_CHARTER.md)**

[![MuJoCo 八类任务的真实渲染帧。上排为工作台、交接、物流、传送。下排为货架、装箱、装配、质检。](benchmark_release/stage2/contact.jpg)](benchmark_release/stage2/overview.mp4)

## 1.0 开发进度　MuJoCo 第二阶段

遨博 i10H、i5H 与按工艺选配的小车。八个场景族各六项工单。27 项单臂、21 项双臂，其中九项调度或使用小车。每项三个随机初态均已找到规则专家可行路径并从初态重新执行。另有 144 条证据变异检查。完整视频、回放与实测证据按工单编号一一对应。用浏览器本地打开 `benchmark_release/stage2/index.html` 即可按任务和种子查看。

这是**开发集可解性检查**。本轮没有模型排名、正式盲测或 Isaac Sim 数据。规划将 1.0 的 MuJoCo 和 2.0 的 Isaac Sim 纳入同一篇论文。下文各 AUBO Bench 历史实验均保留原分母与版本，双龙门退出主表。

## 前序研究　双臂递送与故障恢复

**两只手最后都松开，物体也到了目标台。能证明它按要求交接了吗？**

这里会检查谁先拿起、何时共持、是否借了桌面、交付是否放稳，以及异常发生后，策略有没有根据新证据改变动作。每个回合都保留可复核的物理证据。无需购买机械臂、小车或相机。

## 计时样板　遨博双臂与双向传送车间

**[逐步回放页](benchmark_release/shopfloor/index.html)　·　[四重故障对比](benchmark_release/shopfloor/videos/pair-realtime-compound.mp4)　·　[持续卡滞对比](benchmark_release/shopfloor/videos/pair-realtime-jam.mp4)　·　[反事实接管](benchmark_release/shopfloor/videos/counterfactual-realtime-compound.mp4)　·　[协议和复跑](benchmark_release/shopfloor/README.md)**

[![西门小车与双臂车间的同初态实测对照](benchmark_release/shopfloor/pair-realtime-compound.jpg)](benchmark_release/shopfloor/videos/pair-realtime-compound.mp4)

规则专家和 DeepSeek Flash 使用同一份 RUA 技能与回执。小车从西门出发，i10H 直接夹取物体，i5H 负责停带、交付和发回空盘。持续卡滞时，带速为零仍需撤销驱动。麦克风的两个工况各跑四档时间，16 次实测分别通过 7/8 与 0/8。另有五种物体的 20 次离线资格检验，18 次反事实干预与 3 次轮询诊断。下载整个 `benchmark_release/shopfloor` 目录后打开回放页，查看当时的输入、动作和判分。以上均为单初态开发实验。

## 前序实验　遨博 i10H + i5H 直接抓取

**[38 秒并排合辑](benchmark_release/duopilot/overview.mp4)　·　[五件物体与复跑](benchmark_release/duopilot/README.md)　·　[下载后本地打开对照页](benchmark_release/duopilot/index.html)**

蓝色 i10H 在车上料筐直接夹起物体。橙色 i5H 可在空中同时夹住另一段，或等物体在 A 台放稳后重新抓取。两只手的抓取点和交接位由网格外形、当前位姿和双臂可达范围共同决定。

[![麦克风空中共持和桌面中转，两条路线分别取关键帧](benchmark_release/duopilot/compare.jpg)](benchmark_release/duopilot/overview.mp4)

当前为开发试点。麦克风、锤子、遥控器、牛奶盒和水瓶各测试三种起始位置与偏航，两条路线共 30 次参考执行，全部重新积分通过。只比较同一批初态，不外推到全部物体或在线模型。下面的双龙门是独立的工业设备实验，成绩和物体覆盖分开统计。

## 历史旁线　Factory 1.2 工业任务与计时

**[复现实验](benchmark_release/factory_v1/README.md)　·　[逐步看 1,200 个案例](docs/factory/explorer.html)　·　[100 类载荷](docs/assets100.md)　·　[四档计时实测](benchmark_release/factory_v1/timing/report.json)**

| 双龙门转运 | 产线与移动物流 | 机械工艺 |
|:---:|:---:|:---:|
| [![双龙门](docs/factory/transfer.jpg)](docs/factory/transfer.jpg) | [![产线](docs/factory/line.jpg)](docs/factory/line.jpg) | [![工装](docs/factory/machine.jpg)](docs/factory/machine.jpg) |
| 10 项 × 100 种货物 | 10 项 × 10 个布局 | 10 项 × 10 个布局 |

每个初态都有一条完成路径，另用全新仿真从头重放，并确认立即结束无法通过。训练 / 验证 / 测试为 **720 / 240 / 240**。四档共享物理初态，测试每个模型 960 回合。双龙门操作固定载荷的标准托盒，另两组使用专用工装。

**一次错过期限的换箱。** 相同的 A08 验证集初态，实时档下 RUA 本地规则每步额外等 60 ms，15 次技能都完成。改为等 1.7 s 后只做完 14 次就超时。[对照证据与复跑方法](benchmark_release/factory_v1/README.md#同样的规则会被时间拖垮吗)包含一例“机械动作完成但未及时报告”的抽屉任务。浏览器须在本地打开，含测试答案，仅用于审计。

```bash
python -B -m benchmark.factory.release
python -B -m benchmark.factory.release --replay A01-018_microphone-2027
python -B -m benchmark.factory.suite --split test
```

## AUBO 双臂与车间归档

| 版本 | 如何读成绩 | 结果和数据 |
|---|---|---|
| **1.0 · 冻结基准** | 5 个工位、3 类工艺、11 种物体、15 个命名条件。共 3,300 回合 | [交付目标 2,112 / 2,640，按各自目标通过 2,772 / 3,300](benchmark_release/v1/README.md) |
| **1.1 · 车间** | 11 种物体 × 4 种工况 × 3 组初态。99 次完整往返，33 次卡滞停机 | [首批 44 回合](benchmark_release/v1_1/workshop/summary.json) · [额外 88 回合](benchmark_release/v1_1/workshop/holdout/summary.json) |
| **1.1 · 双臂协作** | 正反交接、定向、限抓、重抓、共抬及条件工单 | [76 次通过，另有 1 次故意违反工单被拒](docs/transfer.md) |
| **1.1 · 接口与机体** | 四组 RUA 技能和连续控制对照，另用双龙门验证角色和判分 | [逐步重放与机体对照](docs/interfaces.md) |

每行都是独立实验。1.1 用脚本检验可执行性和裁判，没有把它累加到 1.0 分母。历史 [DeepSeek 对照](llm/comparison.csv) 有独立记录。当前没有训练后 VLA 成绩。详见 [14 类协作能力的覆盖范围](docs/coverage.md) 和 [1.1 数据索引](benchmark_release/v1_1/README.md)。

## 实测更新　让输送带在推理时继续运行

**[DeepSeek 和规则专家的现场对照](docs/online_workshop.md)　·　[逐步查看器](benchmark_release/research/online/index.html)　·　[延迟实验](docs/latency_study.md)　·　[论文差距](docs/research_gap.md)**

麦克风入站后，模型在第 15 步主动复查相机。请求期间盘心从 278.307 mm 移到了 337.379 mm。第 16 步它选择右臂定位，绿灯仍亮，互锁拒绝。规则选择按停，也错过了这次实时接取窗口。七个同状态分支说明，接管时机和接管后的动作都重要。

| 工况 | 规则暂停 | 模型暂停 | 规则实时 | 模型实时 |
|---|---|---|---|---|
| 四重故障 | 完成往返 | 超出轮数 | 关闭驱动，错过接取 | 超出轮数 |
| 持续卡滞 | 正确停机 | 未关驱动 | 正确停机 | 未关驱动 |

每格一次，主实验有 128 次全新 DeepSeek Flash 请求。各项只回答一个开发案例中的问题，不能代表模型的整体成功率。下载仓库后打开 `benchmark_release/research/online/index.html`，可逐步查看模型收到的公开输入、原始答复、执行回执及独立物理证据。

![交接以后插入带偏移的插座，对比重新定位和继续施力](benchmark_release/research/industrial/press.jpg)

**[新工业工艺 · 交接后插销](docs/industrial.md)**　五种孔位、三个控制脚本，15 次独立运行。先退回再定位成功 5 次，原位再试和继续下压各成功 1 次。该组不含语言模型，独立于冻结榜单。

## 车间里的 50.788 秒

<div align="center">
<a href="benchmark_release/v1_1/workshop/compound/cycle.mp4"><img src="docs/gallery/cycle.gif" width="800" alt="AGV 调度，绕障、装载、正送过窗、右臂接取、空盘返回的仿真加速回放"></a>
</div>

**[四重故障 · 有声录像](benchmark_release/v1_1/workshop/compound/cycle.mp4)　/　[持续卡滞 · 有声录像](benchmark_release/v1_1/workshop/jam/cycle.mp4)　/　[31 步原始证据](benchmark_release/v1_1/workshop/compound/case.json)**

左臂还没拿到麦克风，小车已经报告“抵达”。但整车有一角越出蓝框 **54.9 mm**。规则策略先重泊，再按键。启动按空、到位通知丢失、停止按空接连发生。最终停带位置 **401.344 mm**，距离接取区上限只剩 **3.656 mm**。右臂交付，蓝键启动回程，左臂按停，空盘才算归位。

换成持续卡滞，策略要撤销驱动并申报未完成。**这次没有交付，也可以通过停机项。** [逐步解读公开输入和隐藏真值](docs/workshop.md)

![同一时刻的车载彩色、深度与里程计实测轨迹](docs/gallery/mobile.png)

车间只有一扇门，外围墙高 5 m。小车接到 `agv.dispatch` 后才驶离门口。左侧控制柜挡住直线通道。参考导航使用 5 cm 栅格与 50 Hz 跟踪控制。另测 ROS 2 Humble 的 Nav2 全局规划和无先验 SLAM Toolbox 局部建图。[传感器、点云与 ROS 教程](docs/mobile.md)

## 经典案例

![反向递送、带方向交付、接收臂重新抓取、双臂抬梁](benchmark_release/v1_1/transfer/overview.jpg)

| 空中换手 · 不许触台 | 桌面中转 · 要先放稳 |
|:---:|:---:|
| ![空中换手](benchmark/layouts/frames/bench_direct.png) | ![桌面接力](benchmark/layouts/frames/bench_relay.png) |
| **隔板上方 · 检查跨越路径** | **定向治具 · 检查角度** |
| ![挡板](benchmark/layouts/frames/portal_direct.png) | ![治具](benchmark/layouts/frames/nest_relay.png) |
| **第二机体 · 直角坐标双龙门** | **三件连续分区 · 第二次交接** |
| ![双龙门](benchmark_release/v1_1/interfaces/gantry.png) | ![连续三物体递送](benchmark_release/v1_1/interfaces/batch/correct_second.png) |
| **动态滑台 · 跟随编码器取物** | **动态滑台 · 冻结旧坐标抓空** |
| ![跟随滑台](benchmark_release/v1_1/interfaces/moving/follow.png) | ![冻结位置](benchmark_release/v1_1/interfaces/moving/frozen.png) |

**挑战裁判**　麦克风已在 B 台，工单要求 −22°，实际却是 +21.995°。裁判给 **70 / 100，未通过**。[查看真实正反例](benchmark_release/v1_1/transfer/work_orders.json)　·　[三物体全部放对、先后次序错了会如何](benchmark_release/v1_1/interfaces/batch/summary.json)

![同一弹簧箱盖，左图持续撑开，右图提前松手](benchmark_release/v1_1/transfer/assist/pair.jpg)

**协助开盖**　两次都打开了约 73°。左图双臂协作保持 3.88 秒，右臂取出麦克风。右图左臂提前撤回，弹簧使箱盖复位，右指触盖受阻。[查看接触事件和两条记录](benchmark_release/v1_1/transfer/assist/summary.json)

## 快速运行

克隆后，先双击 `benchmark_release/v1_1/index.html`。两个有声回合都能点选步骤，对比动作前可见信息和动作后物理证据。另有 [双臂交接时间线](benchmark_release/v1_1/transfer/index.html)、[1.0 主报告](benchmark_release/v1/index.html) 和 [旧模型对照](llm/index.html)。GitHub 展示 HTML 源码，请在本地保留相邻文件打开。

### 1　安装与复核

在 Python 3.11 虚拟环境运行。下例适用于 Windows PowerShell。无需联网调用模型、CUDA 或 ROS。

```powershell
git clone https://github.com/terrense/aubo-rua-mujoco-bench.git
Set-Location aubo-rua-mujoco-bench
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m benchmark.score --out benchmark_release/v1 --check
& $py -m benchmark.workshop.suite --out benchmark_release/v1_1/workshop --check
& $py -m benchmark.workshop.holdout --out benchmark_release/v1_1/workshop/holdout --check
```

### 2　跑一个全新的回合

```powershell
& $py -m benchmark.workshop --condition compound --item 018_microphone --seed 0 --out runs/factory01
& $py -m benchmark.workshop.film runs/factory01/compound
Start-Process .\runs\factory01\compound\cycle.mp4
```

第一条执行物理仿真并保存 `case.json` 和 `motion.npz`。录像需要 OpenGL 和中文字体。换成 `--condition jam` 可以看红灯、听语音报警。`--condition all` 生成全部四种工况。重跑请更换输出目录。

### 3　按研究问题选入口

| 我想做什么 | 从哪里开始 |
|---|---|
| 跑 11 个物体的全车间批次 | `python -m benchmark.workshop.suite --out runs/shop44 --jobs 3` |
| 把自己的 RUA 决策器接上 | [车间策略工厂与每步输入](docs/workshop.md) · [桌面技能策略](docs/interfaces.md) |
| 接入输出动作块的 VLA | [ChunkEnv、标定、动作量纲和限幅](docs/interfaces.md) |
| 换机械臂或移动底盘 | [角色和能力绑定](benchmark/interfaces/roles.py) · [双龙门参考实现](benchmark/interfaces/gantry.py) · [移动接口](docs/mobile.md) |
| 对照恢复动作、查恢复记忆是否有效 | [同一现场的反事实分支](counterfactual/README.md) · [1.0 成绩](benchmark_release/v1/README.md) |
| 复现实验或接手续做 | [交接说明](AGENTS.md) · [详细日志](EXPERIMENT_LOG.md) · [旧版教程与资产来源](GUIDE_1_0.md) |

## 评测结构

```mermaid
flowchart TB
    S["① 场景 · 机体、物品、工位"] --> E["② 回合 · 工单、种子、目标"]
    E --> W["MuJoCo · 2 ms 物理步"]
    F["③ 故障注入 · 物理或传感事件"] --> W
    W --> P["公开观测"]
    P --> R["RUA · 任务、传感器、历史回执"]
    P --> V["连续控制 · 指令、RGB-D、关节"]
    R --> K["技能执行器"]
    V --> A["动作块校验"]
    K --> W
    A --> W
    W --> T["④ 隐藏真值 · 接触、支撑、时间、速度"]
    T --> J["⑤ 独立裁判 · 顺序、持续时间、违规"]
    J --> L["成绩与逐步证据"]
```

[① 场景](benchmark/scenes.py)　·　[② 回合](benchmark/episodes.py)　·　[③ 故障](benchmark/faults.py)　·　[④ 真值](benchmark/oracle.py)　·　[⑤ 判分](benchmark/evaluator.py)　·　[1.1 车间专用实现](benchmark/workshop)

判分器读取可信仿真侧证据。RUA 只能通过传感器与技能回执判断是否该重试。连续控制入口在四组桌面工况中与技能入口共享物理环境和过程判分。两者的动作空间、观察权限和决策频率有差异，分别报分。车间的完整移动与输送流程目前走技能入口。

## 需要同款机械臂吗

**运行仿真不需要硬件。复现某项分数要用该项约定的仿真机体。** AUBO i10H 和 i5H 是本项目的参考配置。换成双龙门后，我们用相同过程判据跑了 11 物体 × 2 方向 × 2 工艺，[44 次脚本验收通过](benchmark_release/v1_1/interfaces/gantry_matrix.json)。这组脚本知道复位姿态，单列为机体可达性验证。更换小车也要重做轮廓、速度、标定和泊车验收。

[RoboTwin 榜单](https://robotwin-platform.github.io/leaderboard.html) 固定 Aloha-AgileX 条件。[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) 覆盖三种机体。这里沿用固定条件与分组报告的做法。页面组织也参考 [Terminal-Bench](https://www.tbench.ai/)，所有案例图来自本项目的 MuJoCo 仿真。

### 来源与边界

[AUBO 官方模型记录](v1/aubo/SOURCES.md)　·　[RoboTwin-OD 资产来源](v1/assets/provenance.json)　·　[RUA 框架快照](llm/upstream/sources.json)　·　[1.0 论文与基准对照](docs/benchmark_references.md)

当前为私有研究仓库。夹爪、物体碰撞体、全向小车和 RGB-D 传感器均含仿真假设。未接实机。再分发前逐项核对上游许可。Isaac Sim 属于未来 2.0 研究，与当前 MuJoCo 工作共同支撑一篇论文。
