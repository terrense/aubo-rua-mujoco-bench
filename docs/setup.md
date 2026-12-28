# 复现与环境

下文为 Windows PowerShell，从本仓根目录运行。使用短路径和两个 Python 3.11 环境。已在 Windows、RTX 5070 12 GB 的现有环境跑通。不同 GPU、驱动和求解器可能改变接触，旧机器和其他操作系统尚未复测。

## CPU 验证

只查工单和重建本地浏览器使用标准库。完整审计使用 MuJoCo 3.3.7 编译几何与运行独立静置对照，不在 Kit 内加载它。

```powershell
py -3.11 -m venv .venv-cpu
$cpu = (Resolve-Path .venv-cpu/Scripts/python.exe).Path
& $cpu -m pip install -r requirements.txt
& $cpu -B -X utf8 -m catalog audit
& $cpu -B -X utf8 -m viewer
& $cpu -B -X utf8 tools/check.py
& $cpu -B -X utf8 tools/check.py --full --jobs 4
```

普通检查包括目录、裁判、变异、归档摘要、传感与联锁测试。完整检查还会重新编译 2,400 个初态，复跑 240 个 MuJoCo 保持对照，复判两套 GPU 样板，检查原始物理证据变异。编译摘要针对固定版本，平台浮点差异也可能造成不一致。不要自动刷新摘要。仅需复判一个样板时可用下列命令，去掉 `--out` 可使用临时目录。

```powershell
& $cpu -B -m factorybench.example handoff --out runs/replay-handoff
& $cpu -B -m factorybench.example workshop --out runs/replay-workshop
```

## GPU 启动

已有可用的 Isaac Lab 环境时，先在激活该环境的终端保存其 Python 路径。`doctor` 核对版本和显卡，不启动仿真。已核对的 Isaac Lab 源码为 [2.3.0，提交 3c6e67b](https://github.com/isaac-sim/IsaacLab/tree/3c6e67bb5c7ada942a6d1884ab69338f57596f77)，Isaac Sim 为 5.1.0.0。

```powershell
$gpu = python -c "import sys; print(sys.executable)"
& $gpu -B tools/doctor.py
```

新机器才需要创建 GPU 环境。下面按本机包版本提供重建步骤，未在空白主机重装验证。下载和缓存可能较大。优先使用与上述版本对应的 [Isaac Lab 安装说明](https://github.com/isaac-sim/IsaacLab/tree/3c6e67bb5c7ada942a6d1884ab69338f57596f77/docs/source/setup)，旧环境保留。

```powershell
py -3.11 -m venv .venv-gpu
$gpu = (Resolve-Path .venv-gpu/Scripts/python.exe).Path
& $gpu -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
& $gpu -m pip install "isaacsim[all,extscache]==5.1.0.0" --extra-index-url https://pypi.nvidia.com
git clone --branch v2.3.0 https://github.com/isaac-sim/IsaacLab.git .cache/IsaacLab
git -C .cache/IsaacLab checkout --detach 3c6e67bb5c7ada942a6d1884ab69338f57596f77
& $gpu -m pip install -r requirements-gpu.txt -e .cache/IsaacLab/source/isaaclab
& $gpu -B tools/doctor.py
```

使用者须先审阅并接受 [NVIDIA Omniverse 许可协议](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html)。仅在已接受后，为本次会话设置 `$env:OMNI_KIT_ACCEPT_EULA="YES"`。首次 Kit 启动可能预热着色器和加载扩展。不要同时启动多个 Kit 进程争抢显存。

## 复现一组配对工位

```powershell
& $cpu -B -m factorybench.compile --tasks B01 D01 H05 --layout 0 --seed 1000 --out runs/pack3
& $gpu -B -u -m factorybench.reset --pack runs/pack3 --out runs/start3 --usd
& $cpu -B -m factorybench.review runs/start3
& $cpu -B -m factorybench.pair --out runs/pair3.json runs/start3
```

`stations.usdc` 是进入物理世界前的几何、材质与驱动。用 Isaac Sim 打开可检查设备，外部被动滚阻由 Python 每步施加，单独打开 USD 不包含该项。`trace.npz` 是物理计算后的张量记录。`backend.json` 给出 GPU 设备、步长和配对摘要，`summary.json` 给出每个被跟踪刚体的位移、姿态变化和末速度。复现实验时确认终端输出 `RESET_DONE` 和完整摘要。遇到半成品目录，请保留现场并换新目录。

完整分层抽验会启动五次 Kit。每次 48 个工位，布置在同一个 GPU 场景的不同网格位置。不同选取和排列会改变世界坐标精度及接触次序。逐项检查可只选一个工单。

```powershell
foreach ($k in 0..4) {
  & $cpu -B -m factorybench.compile --layout $k --jobs 2 --out "runs/L$k"
  if ($LASTEXITCODE) { throw "compile L$k" }
  & $gpu -B -u -m factorybench.reset --pack "runs/L$k" --out "runs/gpu$k" --shape source
  if ($LASTEXITCODE) { throw "reset L$k" }
  & $cpu -B -m factorybench.review "runs/gpu$k"
  if ($LASTEXITCODE) { throw "review L$k" }
}
& $gpu -B -u -m factorybench.reset --pack runs/L0 --out runs/raw --contact raw --shape source
```

默认 `--sample one` 在每个选定工单中取一个初态。`--sample layouts` 在每个布局取一个，`--sample all` 编译所有匹配项。一次 Kit 最多接收 48 个初态。`--audit-only` 仅生成清单。每个布局的种子范围为 1000 + 10 × 布局号至该值加 9。

## 完整工艺回归

在同一会话设置好 `$cpu` 与 `$gpu`。默认运行规则参考控制，不联网请求策略。

```powershell
& $gpu -B -u handoff/run.py --out runs/mic --fault nominal
& $cpu -B handoff/replay.py --dir runs/mic --require-success
& $gpu -B -u workshop/run.py --cpu-python $cpu --out runs/belt --condition clean --render
& $cpu -B workshop/verify.py runs/belt
```

各自目录中的 `wide.mp4` 为实录。交接还提供 `miss`、`retry` 和 `slip`，车间另有 `compound`、`jam`。故障变体保持独立记录。详见[交接](../handoff/README.md)和[传送](../workshop/README.md)。

## 验证自动化

本版默认通过 `python -B -X utf8 tools/check.py --full` 在本地运行完整检查。仓库附带 [Windows 工作流示例](cpu.yml.example)，未启用 GitHub Actions。

## 第三阶段在线执行

[当前工单与录像命令](qualification.md)需要同时保留两个解释器。静置脚本中，新版默认采用圆弧麦克风碰撞面。重建 0.2.0 的历史静置数据时显式传入 `--shape source`。

### 本地验收页

在浏览器中打开 [工单验收台](../qualification/index.html)。例如地址末尾加 `#B01` 可查看交接复核，加 `#F02/2` 可查看撑盖时的第二次尝试。GitHub 页面请用[逐项链接表](../qualification/README.md)。

如果全新检出的 HTML 被本机文档工具转换，校验会报告 `Stale release file index.html`。先保留任何本地编辑，在独立副本中从已有轨迹、回执与录像摘要重新生成索引，并核对原始哈希。此命令只重建 `qualification/` 下的 README、HTML 和 JSON 汇总，不更改物理数据或固定清单。

```powershell
& $cpu -B -X utf8 -m factorybench.qualify --write
& $cpu -B -X utf8 tools/check.py
```

若仍存在摘要差异，请保留失败信息并检查检出内容。不要重新生成固定清单来消除差异。
