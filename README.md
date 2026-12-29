# RUA-FactoryBench · MuJoCo × Isaac Sim

在两个物理引擎里，让同一套 RUA 控制器完成工业双臂操作。每局保存观测、动作、关节回读与接触轨迹，独立判定抓取、抬升、搬运和放置是否成功。

**[复现实验](docs/REPRODUCE.md) · [开发进度](docs/DEVELOPMENT_STATE.md) · [实测记录](MIGRATION_STATUS.json) · [RUA Core 版本](RUA_CORE_LOCK.json) · [迁移审计](docs/MIGRATION_AUDIT.md)**

[![MuJoCo 历史样例，麦克风交接与不同物体的抓取](benchmark_release/stage3/rua-factorybench.jpg)](benchmark_release/stage3/README.md)

[50 秒看百件抓取](benchmark_release/stage3/grasps.mp4) · [MuJoCo 历史发布页](README-MuJoCo.md) · [Isaac 历史资料](legacy/isaac-import/README.md)

## 一个仓库，两套原生仿真

本仓是 FactoryBench 的开发主仓。任务、预算、运行入口和裁判放在 [benchmark](benchmark/)，后端分别调用 MuJoCo 3.3.7 和 Isaac Sim 5.1。通用感知、跟踪和调度由独立的 [RUA Core](https://github.com/terrense/ros2-multimodal-robot-collab/tree/2bdfbccb05cbcedf91c0013d73ef342a074c37f8) 提供。两端共用一份 Core 版本锁。

目录覆盖 **8 个任务族、48 个工单、240 个布局、2,400 个初态**。当前双端原生验证覆盖 B01 有界动作与拒绝、A01 抓放。Isaac 的完整提交历史已合入，原文件保留在 [legacy/isaac-import](legacy/isaac-import/)，无需另克隆旧 Isaac 仓。详见[文件映射](docs/CONSOLIDATION_MAP.md)。

## A01 双端实测

| 输入与实验 | MuJoCo | Isaac Sim | 结论与限制 |
| --- | ---: | ---: | --- |
| 仿真真值辅助，首次诊断 | 25/30 | 24/30 | 固定初态 1010–1039 |
| 同组初态，修复后回归 | 30/30 | 28/30 | Isaac 仍有两次抬起后回触 |
| 标定俯视 RGB 与关节读数 | 3/3 | 3/3 | 开发集 1000–1002 |
| RGB 与本地 Qwen2.5-3B 单次动作选择 | 3/3 | 3/3 | 同一开发集，模型可拒绝执行 |

这些是**离线工程结果**。每行单独计分，两端共用初态。已看过的回归样本和三个开发初态不能用于估计全任务成功率。尚无外部榜单分数。历史严格复现仍有浮点差异，详见[核验记录](docs/MIGRATION_AUDIT.md)。

## 从 GitHub 开始

以下命令使用 Windows PowerShell、Git 和 uv。CPU 复跑无需安装 Isaac Sim。保留源码原始换行，使用完整的 Core 克隆以取得锁定提交。

```powershell
git clone -c core.autocrlf=false -c core.longpaths=true https://github.com/terrense/aubo-rua-mujoco-bench.git FactoryBench
git clone -c core.autocrlf=false -c core.longpaths=true https://github.com/terrense/ros2-multimodal-robot-collab.git RUA-Core
$pin = (Get-Content -Raw .\FactoryBench\RUA_CORE_LOCK.json | ConvertFrom-Json).commit
git -C .\RUA-Core switch --detach $pin
Set-Location .\FactoryBench

uv venv --python 3.11 .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
uv venv --python 3.11 ..\RUA-Core\.venv
uv pip install --python ..\RUA-Core\.venv\Scripts\python.exe -r ..\RUA-Core\requirements-core.txt
.\.venv\Scripts\python.exe -B -m benchmark catalog
.\.venv\Scripts\python.exe -B -m benchmark smoke --backend mujoco
```

`catalog` 检查任务和初态。`smoke` 运行一次受限动作和一次拒绝，并在 `runs/` 保存证据。继续运行 [双端诊断、RGB 与本地模型基线](docs/REPRODUCE.md)。Kit 需要独立环境和许可确认，两后端按顺序执行。

## 结果与资产边界

新实验请使用 `python -B -m benchmark`。历史发布保留原协议、分母和证据。仓库不提供实机入口、模型权重或 NVIDIA Kit。各项资产沿用原有许可与来源说明，见 [NOTICE](legacy/isaac-import/NOTICE.md) 和[迁移审计](docs/MIGRATION_AUDIT.md)。
