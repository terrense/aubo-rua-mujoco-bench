# 在 Isaac Sim 中运行一张工单

### 1 · 查询工单，无需显卡

[返回项目主页](../README.md)

从仓库根目录运行，查询只需要 Python 3.11 标准库。下载仓库后也可以在浏览器中打开 [离线工单浏览器](../viewer/index.html) 查看布局、物体分配与静置记录。

```powershell
py -3.11 -B -X utf8 -m catalog resolve B01 0 1000
py -3.11 -B -X utf8 -m catalog list --task D01 --layout 0
```

### 2 · 用 CPU 复核一段交接

以下命令在 Windows 的 PowerShell 中创建独立环境，按归档状态和接触逐步重放原控制器，再从物理信号独立检查交接。全程无需启动 Isaac Sim。

```powershell
py -3.11 -m venv .venv-cpu
$cpu = (Resolve-Path .venv-cpu/Scripts/python.exe).Path
& $cpu -m pip install -r requirements.txt
& $cpu -B -X utf8 -m factorybench.expert --replay qualification/live08/B01
& $cpu -B -X utf8 -c "from paired_isaac.signals import check; print(check('qualification/live08/B01')['metrics'])"
```

### 3 · 在 GPU 上运行并生成诊断页

按 [双环境指南](setup.md) 设置 Isaac Lab 解释器 `$gpu`，确认当前会话已接受 NVIDIA 许可。下面的 `proof` 套件执行 23 个开发回合，包含五张工单的参考控制与公开反馈、配重分流、输送恢复和机构检查。每次使用新目录。

```powershell
$root = "runs/" + [guid]::NewGuid().ToString("N")
& $cpu -B -X utf8 tools/paired.py run --suite proof --gpu $gpu --out "$root/run"
& $cpu -B -X utf8 tools/paired.py regrade --run "$root/run" --out "$root/grade" --replay
& $cpu -B -X utf8 -m paired_isaac.view "$root/grade" --out "$root/evidence.html"
```

打开 `$root/evidence.html` 查看驱动时序、按键峰值、称重选择和交接区间。要单独录制交接或测试接空、打滑与重试，见 [双臂样板](../handoff/README.md)。另有 [第三阶段录制命令](qualification.md) 和 [配对实验说明](paired.md)。
