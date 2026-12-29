# 复跑双引擎实验

## 获取主仓和固定版本的 RUA Core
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

`catalog` 检查任务和初态。`smoke` 运行一次受限动作和一次拒绝，并在 `runs/` 保存证据。

## CPU 与原生后端

以下命令都在 FactoryBench 根目录执行。首次实验应先运行测试，再运行 MuJoCo，最后进入独立 Kit 环境做双端对照。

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
- `sensor` 使用标定俯视 RGB、桌面高度与关节读数。固定的视觉与运动程序只接收各自的白名单输入。没有开放不受信策略、外部模型或实机。诊断视频根据实测关节和物体状态重建。

```powershell
$episodes = Get-ChildItem .\runs\mj30, .\runs\ix30 -Directory | Select-Object -ExpandProperty FullName
.\.venv\Scripts\python.exe -B -m benchmark.verifiers.diagnostics --split diagnostic @episodes
.\.venv\Scripts\python.exe -B -m benchmark.verifiers.a01_tracking @episodes
```

## 受限的本地模型基线

仅当两个后端的 M4 已通过，并且本机有匹配的 WSL Ubuntu-22.04、`~/vllm-env/bin/python` 与 `~/models/Qwen2.5-3B-Instruct` 时才运行。模型文件、解释器、模板和依赖必须与 [本机型号及版本锁](../benchmark/runner/local_cpu/qwen.lock.json) 一致。没有下载、托管模型或付费回退。Kit 仍单独确认许可。

```powershell
.\.venv\Scripts\python.exe -I -B benchmark/runner/local_cpu/test_cpu_broker.py
.\.venv\Scripts\python.exe -B -m benchmark baseline --backend mujoco --seed 1000
.\.venv\Scripts\python.exe -B -m benchmark baseline --backend isaac --seed 1000
```

同一工具表只允许一次 pick_place 或拒绝。Core 的 ClosedLoop 用公开测量生成提示词，校验选择和回执。模型仅返回 JSON，动作由校验过的本机控制器生成。每局限 360 秒模型进程时间，64 个输出 token，固定贪心解码，原生步数不变。独立判定使用控制轨迹和接触记录。只运行固定受信程序，不接受第三方代码。1000 是首局，开发集另含 1001、1002。每端三局的目录可一起传给 `python -B -m benchmark.verifiers.rgb_audit`。不同模式、提交或预算的结果不能混合。


新建目录运行模型首局。预先配置好本地模型和 Kit，运行前确认以下输出目录尚不存在。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m benchmark baseline --backend mujoco --seed 1000 --out runs/mj-first
& $py -B -m benchmark baseline --backend isaac --seed 1000 --out runs/ix-first
& $py -B -m benchmark.verifiers.rgb_audit --smoke runs/mj-first runs/ix-first
& $py -B -m benchmark.verifiers.guard_tests runs/mj-first
```

## 历史复现

`python -B tools/replay_isaac.py` 复核历史发布和原始视频。MuJoCo 原始复跑用 `python -B -m benchmark.stage3.run --verify --codes B01 D01 --seeds 1000 --jobs 2`。严格哈希差异见[审计](MIGRATION_AUDIT.md)。旧双机入口仅供追溯。开发状态中的 Evidence 和 Recovery 是本地留档目录，公开仓不包含这些原始运行目录。
