# 双向传送车间 · 历史回归

本目录复现历史 AUBO 1.1 的 `benchmark.workshop`。西门 AGV 绕障入框，i10H 从车筐取出麦克风，装盘后按键正送。i5H 核实过窗与停带后将麦克风放到 B 台，再按键送回空盘，由 i10H 停回程。

**仅用于跨引擎工程校准。** 一件麦克风、一个开发初态、三种工况，每种工况各有一条原仓 MuJoCo 与一条迁移前 PhysX GPU 的规则记录。未计入 FactoryBench Stage 3 的 D01–D06、模型成绩或盲测。工件为自由刚体，车间使用托盘转运，空中交接另测。

| 工况 | MuJoCo 仿真秒 | PhysX 仿真秒 | 技能次数 | 原裁判结果 |
| --- | ---: | ---: | ---: | --- |
| clean | 45.726 | 45.812 | 24 | 双方 19/19，完整往返 |
| compound | 50.788 | 50.802 | 31 | 双方 19/19，四项故障均触发 |
| jam | 23.172 | 23.248 | 12 | 双方 5/19，正确停机，未交付 |

复合故障依次为少停 105 mm、左键首次按空、光学通知丢失、右键首次按空。GPU 停在 401.340 mm，离严格上界仅 3.660 mm。按 104 mm/s 折算约 35 ms。决策计算期间仿真暂停，真实推理延迟尚未计入。

## 先验收随仓证据

以下命令在新仓根目录运行。第一项只需 Python 3.11 标准库，离线复判六条原始技能证据，并检查时钟、缺步、光学缺失、按键行程、停车边界、残余驱动、卡滞误报及终态漂移。

```powershell
python -B -S workshop/test_examples.py
```

[examples/](examples/) 只保存逐技能裁判快照、终局、复位摘要和原始文件摘要，省略 500 Hz 全量接触、原录像与模型输出。摘要可检查同一份原件，无法重建缺失数据。重做完整物理与录像请用下方命令。

## 环境与启动

沿用已配置的 Isaac Sim 5.1.0、Isaac Lab 2.3.0、CUDA GPU 环境。参考主机使用 RTX 5070、驱动 591.74、PyTorch 2.7.0+cu128。以下 PowerShell 示例从已激活的 Isaac Lab 环境开始。将独立 CPU 解释器传给运行器，避免 Kit 与 MuJoCo 装载到同一进程。

```powershell
$Kit = python -c "import sys; print(sys.executable)"
py -3.11 -m venv .venv-workshop
$Cpu = (Resolve-Path .venv-workshop/Scripts/python.exe).Path
& $Cpu -m pip install -r workshop/requirements.txt
& $Kit -B workshop/run.py --cpu-python $Cpu --out runs/ws-smoke --render --preflight
```

已有根目录 CPU 依赖环境时，直接将 `$Cpu` 指向其 Python 即可。预检只编译几何、验证文件摘要和编码器，不启动 Kit。按本机 Isaac Sim 的许可流程完成确认后再运行。每次实验使用新目录，旧记录保留。

```powershell
& $Kit -B workshop/run.py --cpu-python $Cpu --out runs/ws-smoke --condition clean --quick --render
& $Cpu -B workshop/verify.py --quick runs/ws-smoke
```

`--quick` 只完成 80 步沉降与进程握手，不计成绩。去掉 `--render` 可做无录像回归。

## 复跑三组并生成离线报告

```powershell
& $Cpu -B workshop/reference.py --out runs/ws-mj
foreach ($case in @('clean','compound','jam')) {
    & $Kit -B workshop/run.py --cpu-python $Cpu --out "runs/ws-gpu/$case" --condition $case --render
    if ($LASTEXITCODE -ne 0) { throw "Kit failed for $case" }
    & $Cpu -B workshop/verify.py "runs/ws-gpu/$case"
    if ($LASTEXITCODE -ne 0) { throw "Evidence failed for $case" }
}
& $Cpu -B workshop/test_evidence.py runs/ws-gpu/clean
& $Cpu -B workshop/report.py --source runs/ws-gpu --base runs/ws-mj --out runs/ws-review
```

打开 `runs/ws-review/index.html`，可跳转至各物理事件并核对两套引擎的秒数、制动余量、夹持接触和复位差。报告会复制三次原始数据，需预留空间。另支持单独运行 `return_miss`，该工况未纳入此三组报告。

- [run.py](run.py) 和 [plant.py](plant.py) 在 CUDA PhysX 上推进双臂、平面三轴 AGV、单轴托盘、四个弹簧键与自由工件。每步 2 ms。原仓对照由 [reference.py](reference.py) 独立积分。
- [controller.py](controller.py) 直接调用原仓 CyclePolicy 与 CycleAdapter。策略收到公开传感器和历史回执，技能内部读取仿真状态。MuJoCo 在 GPU 流程中只提供几何、运动学和光学射线。未连接模型、网络服务、ROS 或实机。
- [verify.py](verify.py) 与 [witness.py](witness.py) 从 500 Hz 的关节、工件和接触点记录重算指垫、支撑、按键与时序，核对全部控制命令和原裁判输出。验证器接受完整且如实记录的失败，须另读 `cycle`、`delivery` 和 `safe_stop`。卡滞按安全停机独立判定。
- 录像 `wide.mp4` 为 RTX 1280 × 720、10 Hz，无插帧。第 k 帧对应 `frame_ticks.txt` 中的物理步乘以 2 ms。100 Hz 的盘沿检测使用针孔射线。500 Hz 数据在 `physics.npz` 和 `contacts.npy`，传感器映射见 `ids.json`，控制与裁判日志见 `case.json`。GPU 时钟与运行时摘要见 `backend.json`。

## 来源和限制

[上游历史提交](https://github.com/terrense/aubo-rua-mujoco-bench/tree/3a0ea6003c8d2487e0b31c519880aedf611036a4) 的最小运行依赖放在 [vendor/](vendor/)，按 [VENDOR.json](VENDOR.json) 校验 Git 对象与 SHA-256。保留原始 [19 阶段裁判](vendor/benchmark/workshop/judge.py)、[RUA 依赖许可](vendor/llm/upstream/LICENSE)、[AUBO 来源](vendor/llm/sim/aubo/SOURCES.md) 与 [RoboTwin-OD 资产出处](vendor/llm/sim/assets/provenance.json)。[rig_data/](rig_data/) 是由 AUBO 连杆网格生成的紧凑碰撞与渲染数据。私有研究副本，公开前需按源文件逐项核对再分发许可。

麦克风沿用历史 88 g、五段盒形碰撞体。外观、摩擦和阻尼未经实测，刚性指垫可能低估打滑，平底代理无法验证圆麦克风滚动。托盘由滑轨驱动，卡滞通过冻结轨道设定注入，未建模带面弹性、轮胎打滑和实体堵转冲击。
