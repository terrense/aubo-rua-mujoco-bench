# RUA-FactoryBench 双引擎开发版

[开发状态](docs/DEVELOPMENT_STATE.md) · [实测记录](MIGRATION_STATUS.json) · [迁移审计](docs/MIGRATION_AUDIT.md) · [旧文件映射](docs/CONSOLIDATION_MAP.md) · [Core 锁](RUA_CORE_LOCK.json)

统一入口为 `python -B -m benchmark`。本地离线运行，默认输出到全新的 `runs/` 子目录。任务目录可核对 48 个工单和 2400 个初态。当前双引擎实测范围是 B01 动作与拒绝、A01 抓放。所有这些结果只用于工程诊断，正式榜单没有新条目。

## 快速复跑

已有本地交付目录时，进入 FactoryBench 后直接运行第三段命令。重新恢复可在空目录中将 Recovery 放在当前目录下，再执行前两段。不要覆盖原检出。

```powershell
git clone -c core.autocrlf=false -c core.longpaths=true -b migration/unified-factorybench .\Recovery\FactoryBench-final.bundle FactoryBench
git clone -c core.autocrlf=false -c core.longpaths=true -b integration/factorybench-system1 .\Recovery\RUA-Core-final.bundle RUA-Core
Set-Location FactoryBench
```

```powershell
uv venv --python 3.11 .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
uv venv --python 3.11 ..\RUA-Core\.venv
uv pip install --python ..\RUA-Core\.venv\Scripts\python.exe -r ..\RUA-Core\requirements-core.txt
```

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_unified*.py' -v
.\.venv\Scripts\python.exe -B -m benchmark catalog
.\.venv\Scripts\python.exe -B -m benchmark smoke --backend mujoco
.\.venv\Scripts\python.exe -B -m benchmark oracle --backend mujoco --series dev
.\.venv\Scripts\python.exe -B -m benchmark sensor --backend mujoco --seed 1000
```

- Core 用相邻 RUA-Core 检出，路径可通过 `RUA_CORE_ROOT` 指定。入口校验已提交的 lock、Core 源码哈希和导入路径。请保持两个检出干净。视觉进程用 Core 下的独立环境，亦可用 `RFB_VISION_PYTHON` 指定。
- Isaac 在独立 Python 3.11、PyTorch cu128、Isaac Sim 5.1、Isaac Lab 2.3 的 Kit 环境运行。版本和依赖见锁及 `legacy/isaac-import/requirements-gpu.txt`。完成本机许可确认后，仅在当前会话把 `RFB_ISAAC_PYTHON` 指向 Kit 的 python.exe。主命令仍从 CPU 环境启动，将后端改为 `--backend isaac`。按序执行，禁止多进程争用同一 GPU。不分发 Kit 或模型。
- `oracle --series diagnostic` 固定 1010–1039 抓放初态。每个后端给一个全新的 `--out` 目录。若有任一局失败，进程会返回 1，保留所有结果，工程门槛按每端独立 27/30 判定。下例用同一代码和锁复判两端实测轨迹。旧批次的版本见开发状态。
- `sensor` 使用标定俯视 RGB、桌面高度与关节读数。固定的视觉与运动程序只接收各自的白名单输入。没有开放不受信策略、外部模型或实机。表中视频为实测关节和物体状态重建，不充当原生相机录像。

```powershell
$episodes = Get-ChildItem .\runs\mj30, .\runs\ix30 -Directory | Select-Object -ExpandProperty FullName
.\.venv\Scripts\python.exe -B -m benchmark.verifiers.diagnostics --split diagnostic @episodes
.\.venv\Scripts\python.exe -B -m benchmark.verifiers.a01_tracking @episodes
```

## 受限的本地模型基线

仅当两个后端的 M4 已通过，并且本机有匹配的 WSL Ubuntu-22.04、`~/vllm-env/bin/python` 与 `~/models/Qwen2.5-3B-Instruct` 时才运行。模型文件、解释器、模板和依赖必须与 [本机型号及版本锁](benchmark/runner/local_cpu/qwen.lock.json) 一致。没有下载、托管模型或付费回退。Kit 仍单独确认许可。

```powershell
.\.venv\Scripts\python.exe -I -B benchmark/runner/local_cpu/test_cpu_broker.py
.\.venv\Scripts\python.exe -B -m benchmark baseline --backend mujoco --seed 1000
.\.venv\Scripts\python.exe -B -m benchmark baseline --backend isaac --seed 1000
```

同一工具表只允许一次 pick_place 或拒绝。Core 的 ClosedLoop 用公开测量生成提示词，校验选择和回执。模型仅返回 JSON，动作由校验过的本机控制器生成。每局限 360 秒模型进程时间，64 个输出 token，固定贪心解码，原生步数不变。独立判定使用控制轨迹和接触记录。只运行固定受信程序，不接受第三方代码。1000 是首局，开发集另含 1001、1002。每端三局的目录可一起传给 `python -B -m benchmark.verifiers.rgb_audit`。不同模式、提交或预算的结果不能混合。

在本地交付目录可以独立检查模型首局及六种异常证据。第二条命令只修改临时副本。

```powershell
.\.venv\Scripts\python.exe -B -m benchmark.verifiers.rgb_audit --smoke ..\Evidence\baseline-mujoco-1000-m2 ..\Evidence\baseline-isaac-1000-m2
.\.venv\Scripts\python.exe -B -m benchmark.verifiers.guard_tests ..\Evidence\baseline-mujoco-1000-m2
```

## 历史复现

`python -B tools/replay_isaac.py` 复核历史发布和原始视频。MuJoCo 原始复跑用 `python -B -m benchmark.stage3.run --verify --codes B01 D01 --seeds 1000 --jobs 2`。严格哈希差异见审计。以下是原 MuJoCo 发布页，旧双机 ACK、vendor 和独立入口仅用于历史复现。新实验请使用上面的入口。

---

<div align="center">

[![RUA-FactoryBench · MuJoCo 工业协作操作、故障恢复与实时决策评测 · 麦克风交接与六件直接抓取样例](benchmark_release/stage3/rua-factorybench.jpg)](benchmark_release/stage3/README.md)

**[50 秒看百件抓取](benchmark_release/stage3/grasps.mp4)　·　[浏览 2,400 个初态](benchmark_release/stage3/index.html)　·　[验证协议](benchmark_release/stage3/README.md)　·　[快速运行](#快速运行)　·　[实验日志](EXPERIMENT_LOG.md)**

</div>

# RUA-FactoryBench

面向 RUA 和 VLA 的工业协作、故障恢复与实时决策评测。**MuJoCo 1.0 开发集**。可按工艺抽题运行，也可全量验证规则参考。最多使用两台六轴机械臂，参考机体为遨博 i10H 和 i5H。可选小车、传送带、料架、开关与装配机构。无需实物设备。研究范围见[项目约定](PROJECT_CHARTER.md)。

> **评测准入**　正式成绩必须遵守[传感器隔离约定](PROJECT_CHARTER.md)。目前只有 D01 传送带完成了这条路线的开发验证。其余入口用于研究和工艺验收，旧成绩不能并入新赛道。

### 先选要测的能力

| 入口 | 已经能回答的问题 | 范围 |
|---|---|---|
| [D01 麦克风完整工单与接管](docs/pilot.md) | 启动没生效和持续堵转能否自主处置？实际计入推理时间后还能及时按停吗？ | 3 个完整样例、独立接管诊断、[新 36 格](docs/paired-results/pilot-matrix-cells.csv) |
| [第一版传感器隔离的 D01](docs/sensor-isolation.md) | 只凭本地仪表和本局经验，策略能走到哪一步？ | 3 种工况 × 3 种权限 × 4 档时钟，[逐格结果](docs/paired-results/sensor-cells.csv) |
| [选择业务子集或跑全套](docs/benchmark-scope.md) | 这台仿真设备上，工艺有没有可行路径？ | 48 项规则参考，8 个场景族 |
| [历史公开接口与过程判分](docs/paired.md) | 隐去答案后，策略能否通过测量、反馈和物理操作完成工单？ | 5 项交互任务，另有配重和传送带配对 |
| [历史 RUA × DeepSeek 恢复实验](docs/recovery.md) | 同样的工单下，谁发现故障、谁按停、过去的经验何时有用？ | D01 单起点，两个批次各 36 格 |
| [与四个公开项目对照](docs/industry-gap.md) | 怎样区分业务抽查、全量开发与独立策略盲测？ | 测试边界与待补证据 |

下表只统计工艺可解性。它不能作为语言模型、视觉策略或实机的通过率。

| 场景族 | 工单 | 工位布局 | 随机初态 | 直接抓取物体 | 规则专家通过 |
|---:|---:|---:|---:|---:|---:|
| 8 | 48 | 每项 5 种 | 每布局 10 个 | 100 类 | 2,400 / 2,400 |

[![八个场景族的实测仿真帧，含邻件保护、空中交接、称重、过窗传送、货架、撑盖、套环和拉伸](benchmark_release/stage3/scenes.jpg)](benchmark_release/stage3/tasks.json)

27 项单臂、21 项双臂，9 项涉及移动小车。点击上图查看工单目标和布局参数。每个初态都保存[输入、事件和物理证据](benchmark_release/stage3/records)，再由判分器重判。另抽每项每布局的第一个种子，从头重新积分 [240 次](benchmark_release/stage3/replay)。全量记录和摘要见[案例清单](benchmark_release/stage3/cases.csv)与[汇总](benchmark_release/stage3/summary.json)。

## 夹爪实际抓到了什么

[![麦克风由 i10H 与 i5H 在空中共同持有。左图为全景，右图是同一时刻的夹爪特写。](benchmark_release/stage3/handover.jpg)](benchmark_release/stage3/handover.jpg)

**B01 · 麦克风交接**　种子 1000，8.84 秒。裁判核验递出臂独持、两臂空中共持、接收臂独持和目标台稳定释放。只看终点会漏掉借桌面中转等违规行为。

**100 类物体各有两项直接抓取验证。** 第一轮是邻件拣选或称台剔料，第二轮是滑盖取料或夹爪测宽。物体作为独立自由体，由夹爪接触带动。下图每格取自一次实测举升，点击放大。按物体编号可查[缩放、接触截面、举升量、两项任务与种子](benchmark_release/stage3/objects.csv)。

[![100 个不同 RoboTwin-OD 类别的双指持物帧](benchmark_release/stage3/objects.jpg)](benchmark_release/stage3/objects.jpg)

百件验证中 16 件沿用源尺寸，84 件按比例缩小。碰撞计算使用近似几何，细孔和曲面有误差。34 项工单使用目录资产，另 14 项专用作业保留真实任务所需的几何约束。E06 需要端起料盘，D06 要求堵转隔离，单独出现或随盘移动不算直接抓取。

## 快速运行

下载后直接打开 [index.html](benchmark_release/stage3/index.html)，在本地按任务、物体或种子查看。GitHub 只展示 HTML 源码。使用 Python 3.11 和 PowerShell，可在数据盘目录执行以下命令。物理验收无需 CUDA、ROS 或模型密钥。

```powershell
git clone --branch codex/aubo-stage3-2400 https://github.com/terrense/aubo-rua-mujoco-bench.git
Set-Location aubo-rua-mujoco-bench
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -B -m benchmark.stage3.run --codes B01 --seeds 1000 --jobs 1 --verify
& $py -B -m benchmark.stage3.audit --require-replay
```

第一条复验命令重跑麦克风交接。第二条重判所有已存证据，检查负例、布局、初态、物体覆盖和抽验摘要。[从零生成全部初态、导出轨迹与重绘图片](benchmark_release/stage3/README.md)。

## 评测结构

### D01 传送带的传感器隔离评测

```mermaid
flowchart LR
    H["隐藏初态与故障计划"] --> P["MuJoCo 工位"]
    P --> S["18 通道仪表 · 100 Hz · 延迟 10 ms"]
    S --> W["白名单消息网关"]
    W --> A["单回合沙箱 · RUA"]
    A <--> M["仅本局经验的世界模型"]
    A <-->|公开请求与回答| G["托管模型网关"]
    A -->|技能请求| C["动作校验与执行"]
    S --> F["可选快控"]
    F --> C
    C --> P
    P --> J["私有证据"]
    J --> T["策略退出后判分与重放"]
```

规则参考也通过同一仪表决策。模型网关逐条复核请求，只接受可从公开记录重建的内容。策略看不到隐藏工况、执行成败、仿真快照或分数。[当前工位说明和复跑命令](docs/pilot.md) · [隔离边界与防作弊](docs/sensor-isolation.md) · [最新审计摘要](docs/paired-results/pilot-matrix-summary.json)

### 原 2,400 例工艺可解性验证

```mermaid
flowchart LR
    A["工单 × 布局 × 初态"] --> B["MuJoCo 物理工位"]
    B --> C["规则专家读取状态"]
    C --> D["机械臂与设备控制"]
    D --> B
    B --> E["接触、支撑、位姿与时序"]
    E --> F["工单专属判据"]
    F --> G["逐例证据与判分"]
    G --> H["重判、证据变异与重放"]
```

[工单和执行器](benchmark/stage3)　·　[网格适配](benchmark/stage3/parts.py)　·　[案例生成](benchmark/stage3/run.py)　·　[审计](benchmark/stage3/audit.py)　·　[跨机器交接](AGENTS.md)

这批工艺参考可以读仿真状态。开发集验证中允许调试，历史失败和被替换的成功记录[另行归档](benchmark_release/stage3/history.csv)。这些结果不能用作模型盲测成绩。四档时钟和反事实恢复已有单车间样板，全量策略评测尚待开展。Isaac Sim 2.0 留在后续阶段，两版计划合写一篇论文。

## 历史演示与对照

**第二阶段 · [96 秒看 48 项工单](benchmark_release/stage2/overview.mp4)　·　[原始 48 条完整视频](benchmark_release/stage2/index.html)　·　[144 个初态与当时的配置](benchmark_release/stage2/README.md)**

以下实验保留各自的版本和分母。旧车间的模型试验与工业双龙门归档均不计入第三阶段。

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

<details>
<summary>展开历史版本、双龙门旁线与旧接口教程</summary>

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

## 历史版本运行方式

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

## 旧车间的策略与裁判结构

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

</details>

## 需要同款机械臂吗

**运行仿真不需要硬件。复现某项分数要用该项约定的仿真机体。** AUBO i10H 和 i5H 是本项目的参考配置。换成双龙门后，我们用相同过程判据跑了 11 物体 × 2 方向 × 2 工艺，[44 次脚本验收通过](benchmark_release/v1_1/interfaces/gantry_matrix.json)。这组脚本知道复位姿态，单列为机体可达性验证。更换小车也要重做轮廓、速度、标定和泊车验收。

[RoboTwin 榜单](https://robotwin-platform.github.io/leaderboard.html) 固定 Aloha-AgileX 条件。[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) 覆盖三种机体。这里沿用固定条件与分组报告的做法。页面组织也参考 [Terminal-Bench](https://www.tbench.ai/)，所有案例图来自本项目的 MuJoCo 仿真。

### 来源与边界

[AUBO 官方模型记录](v1/aubo/SOURCES.md)　·　[RoboTwin-OD 资产来源](v1/assets/provenance.json)　·　[RUA 框架快照](llm/upstream/sources.json)　·　[1.0 论文与基准对照](docs/benchmark_references.md)

当前为研究开发版本。夹爪、物体碰撞体、全向小车和 RGB-D 传感器均含仿真假设。未接实机。再分发前逐项核对上游许可。Isaac Sim 属于未来 2.0 研究，与当前 MuJoCo 工作共同支撑一篇论文。
