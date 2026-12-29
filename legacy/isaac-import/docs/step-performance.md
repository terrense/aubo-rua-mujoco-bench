# 单站实时性诊断 · D01

[后续全速重测与原生 Linux 对照方法](native-linux.md) · [干扰记录逐项复核](../reports/paired/step5-trajectory.json) · [Nsight 采样](../reports/paired/step5-trace.json) · [传输与驱动对照](../reports/paired/step5-study.json) · [前一轮与计时定义](clock-contact.md)

**本次四分之一速、八分之一速和 B01 交接通过。全速 23 个请求均超限，扩样保持关闭。** [逐项资格检查](../reports/paired/step6-readiness.json) · [完整工单的轨迹比较](../reports/paired/step6-trajectory.json) · [逐步分解与复核摘要](../reports/paired/step6-verification.json)

## 怎么分辨瓶颈

本次只测开发起点 L0/1000 与公开反馈规则。每个工单一个进程、一个工位，GPU PhysX、GPU 宽相、TGS、32/8 迭代、2 ms 物理步长，单站无渲染。保留完整接触、驱动、滚阻门控、状态回读和每项安全判据。每个时钟请求都从提交时刻算绝对误差，超过 4 ms 或 50 步即无效。0.25 倍速 24 ms 延迟与 1 倍速 12 ms 延迟分别施加到同一个固定工单。它们有不同的注入等待，不估计速率的因果效应。

真实积分须等第一步到期才开始。以第一个 2 ms 物理步到期为界，若实际到期步数是 n，速度为 ρ，接收、上传、求解、读回和提交合计的墙钟预算是 `((2n + 4) − 2) / ρ` 毫秒。策略线程在此期间并行运行。下表只适用于对应的实测步数，超时或抖动导致步数变化时按原始时间戳逐请求重算。

| 速率 | 到期步数 | 首步到期 | 允许提交的最晚时刻 | 首步到期后的单步均摊 |
|---|---:|---:|---:|---:|
| 1 | 6 | 2 ms | 16 ms | 2.333 ms |
| 1/4 | 3 | 8 ms | 40 ms | 10.667 ms |
| 1/8 | 2 | 16 ms | 64 ms | 24.000 ms |

`clock_breakdown` 对每个等待步从控制进程起止时间和 Kit 的中间五个时间戳恢复不重叠的分项。控制进程可能在 Kit 进入下一轮时还在等待策略。直接累加 Kit 主循环的总时长会把空闲也算给物理步。新的分解对每个请求以整数纳秒检查各段之和等于实际提交时长。任何在到期前积分、缺少回读或少推进实际步数的样本均不能通过。

### Isaac Sim 与 PhysX

在独立的 D01 保持工况中，Nsight Systems 只采集启动后的第 32 至 63 步。32 段 NVTX 区间有 26,688 组一一对应的 CUDA 内核和启动事件，边界跨越为零。每步发射 834 次。耗时居前的是关节内部约束求解 `artiSolveInternalConstraintsTGS1T` 和块约束求解 `solveBlockUnified`。在前一轮未开启分析器的同一 600 步保持探针中，前 300 步 World 接口与后 300 步直接张量接口的中位耗时为 7.346 和 7.076 ms。两者都显著超出 2.333 ms。顺序窗口没有随机交叉，不能解释微小的接口差异。

| 有分析器时的区间 | 每步中位数 |
|---|---:|
| 整个 `World.step(render=False)` | 7.964 ms |
| 内核运行时间并集 | 3.286 ms |
| 内核、拷贝、填充并集 | 3.327 ms |
| 采样未覆盖到 GPU 活动的时间 | 4.637 ms |
| 所有线程 CUDA API 调用时间并集 | 2.583 ms |
| GPU 活动和 CUDA API 调用重叠 | 0.987 ms |

以上时间会重叠，各项中位数也不能直接相加。分析器会影响速度。GPU 空档中可能包括引擎主机代码、同步、驱动与系统调度，不能用差额指定责任方。单站直接使用 SDK 步进仍然慢。没有降低求解迭代、调整碰撞分区或更换动力学后端。

### Windows 与驱动

Windows 10 19045，RTX 5070 WDDM。按 Windows、WSL2、WSL2、Windows 的顺序执行同一段 CUDA Driver API 空内核。每个窗口预热 40 次，采集 500 次，批次为 64 个启动。核验同一 GPU 标识摘要、PTX 摘要和驱动 API 版本。单位为每次操作的微秒中位数。

| 入口 | 单次发射并同步 | 批量发射含末尾同步 | 事件间隔每次 |
|---|---:|---:|---:|
| Windows 1 | 23.5 | 3.780 | 3.138 |
| WSL2 1 | 31.1 | 3.986 | 3.185 |
| WSL2 2 | 32.3 | 4.080 | 3.290 |
| Windows 2 | 20.4 | 3.584 | 2.992 |

这项微基准未使用 Isaac，Python 解释器版本也有差别。不能把空内核延迟乘 834 当作求解成本，更不能把结果外推成原生 Linux 的速度。[NVIDIA 的 WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)说明两条路径共享 Windows 宿主驱动。本机缺少同卡原生 Linux 的等价整机对照，Windows 独立贡献尚未识别。没有改驱动、电源计划、注册表、系统优先级或系统级 CPU 亲和性。

### 项目代码与对照

每种条件独立启动 Isaac，保留第 64 步开始的 356 个样本作性能摘要。下面的总时长指 Kit 一轮控制传输、物理求解、接触查询、回读和整理，不含独立策略进程。各次顺序执行，表内差异受调度与热状态影响。

| 改动 | 单步中位数 ms | P95 ms |
|---|---:|---:|
| 原路径，前测 | 10.542 | 11.430 |
| 关闭 PhysX 性能统计 | 10.706 | 11.812 |
| 更换任务调度器 | 10.651 | 11.556 |
| 请求线程数 1 | 11.267 | 12.343 |
| 请求线程数 0 | 10.769 | 11.859 |
| 原路径，后测 | 10.741 | 11.869 |
| 当前进程使用 Windows 标出的性能核 | 9.643 | 10.617 |
| 性能核与读回缓冲区复用 | 9.633 | 10.514 |
| 再省去重复的伺服目标写入，前测 | 9.345 | 10.181 |
| 同一组合，后测 | 9.456 | 10.567 |

- 本机 CPU 有两种效率等级。单站进程按当前进程允许的逻辑核与高性能核的交集执行，子进程继承。没有更高等级时沿用当前设置。线程数接口未提供可核实的实际工作线程数，表中列请求值。
- 同一 World 内，伺服目标减去关节零位并转换为 float32 后，逐组、逐轴比较全部字节。第一次必写，最小一位变化也写。外加滚阻力矩每步重新计算并下发。物理张量每步重新查询，换用预分配的页锁定主机内存，复制完成后才读取。缓冲区标识变化直接报错。
- 持续保持和小幅动态对照各 420 步。动态对照逐步从 PhysX 取回伺服目标与原命令核对。1,680 次可能写入中执行 761 次、重复 919 次。基线与优化记录均有 836 条接触。13 组数组的类型、形状和原始字节全部一致。只覆盖实际测到的前缀，长工单仍独立回放。
- 第二次改动只给麦克风建立独立的力矩写入视图。原来的 27 行刚体缓冲区仍用于完整测量。当前步初始几何来自已完成的上一步，在等待新指令时计算指垫距离下界。只有收到真实指令才记录该步和施加力矩。没有预先执行物理步，也没有更改支撑载荷、触垫排除或扭矩公式。[第二组相同输入复核](../reports/paired/step6-probes.json)同样通过逐字节比较。第二组保持探针期间出现其他 GPU 负载，耗时不作优化依据。

## 受干扰的两次尝试

保留重复号 5 的所有实测，均为基础设施无效。D01 的两条工单都走完动作并完成控制回放。起始空闲检查和本项目的进程互斥锁无法阻止其他软件在采集中途启动。遥测每隔约 5 秒采样，不能证明每次请求具体受到多少干扰。

| 工单 | 超过 4 ms | 中位数 | 最大 |
|---|---:|---:|---:|
| D01 四分之一速 | 8/23 | 3.794 ms | 4.203 ms |
| D01 全速 | 23/23 | 53.323 ms | 651.246 ms |

四分之一速的第 0 号请求就超限。最大误差出现在第 14 号请求，采样为第 14,967 步。首步调度迟滞仅 0.0015 ms，三次物理调用共 21.673 ms，驱动上传 4.718 ms，回读结束到控制返回 2.698 ms。所有部分相加，实际提交比 40 ms 墙钟上限晚了 0.8122 ms。中位数进线不能挽救任何一个越线请求。全速记录中的峰值包含其他场景作业重负载。启动八分之一速时，GPU 忙检查返回失败，未认领或运行该条。该版本没有完整四项资格，不拼接旧结果。

`tools/step_compare.py` 核对原始输出、封条和去掉重复号及实例 ID 后的实验条件。相对于修改前，重复号 5 的全速 16,514 步和四分之一速 16,445 步各有 17 组数组完全相同，包含接触、关节、夹爪、滚阻、控制和工艺传感。当前只证实这两条轨迹。计时错误按真实提交时间独立保留。

## 连续空闲后复测

使用独立重复号 6。四次采集在同一设备和实现下串行运行，分别执行控制重放与独立物理判定。每次按单站进程和原始观测时间校验。D01 每档 23 个请求。全部结果均为本地反馈规则开发压力测试，只覆盖一个起点。

| D01 速率 | 等待步数合计 | 超限 | 中位误差 | P95 | 最大误差 | 判定 |
|---|---:|---:|---:|---:|---:|---|
| 1 | 138 | 23/23 | 47.664 ms | 50.391 ms | 51.453 ms | 计时无效 |
| 1/4 | 69 | 0/23 | 2.966 ms | 3.392 ms | 3.767 ms | 通过 |
| 1/8 | 46 | 0/23 | 1.158 ms | 1.442 ms | 2.465 ms | 通过 |

四分之一速的最紧请求为序号 19，采样第 15,607 步，39.0688 ms 提交，距最晚时刻还剩 0.9312 ms 墙钟时间。这一轮通过不能保证所有布局或负载都能稳定跟时。与最初同条件记录相比，等待中的驱动阶段中位数从 1.684 降到 0.732 ms，阻塞回读从 0.567 降到 0.217 ms，读回结束到控制返回从 1.029 降到 0.576 ms，物理调用从 7.008 降到 6.762 ms。多个改动和机况同时变化，不能把端到端收益全部归给单项改动。

全速的首个请求第 80 步采样，第 86 步提交，误差 48.379 ms。窗口内 138 个物理调用的中位数 6.827 ms。23 个请求中，单看 6 次物理调用的时间之和，最快 34.932 ms，中位 42.960 ms。首步到期后只剩 14 ms，连最快一组都需要约 2.5 倍的时间，尚未计入其余控制与回读。下一项有判别力的验证是同卡、同驱动分支、同场景和迭代设置的原生 Linux 探针。只有真实的物理调用能先压入 14 ms，才有理由进一步验证端到端全速。不能通过更换提交时间、提前推进或跳过物理信号过关。

本次同条件核验覆盖 D01 全速 16,514 步、四分之一速 16,445 步、八分之一速 16,424 步和 B01 的 8,832 步。四条记录分别与旧版对照，每条 17 组数组全部逐字节相同。B01 共持 518 ms，B 台稳放 2,452 ms。四条合计 14,027 个触垫步，残留滚阻力矩为零。全速工单物理交付达标，计时超限仍单列为基础设施无效。没有更改原始轨迹或计时门槛，未做实机标定。

本地 `runs/step6-diagnostics.html` 可按请求查看时延、误差与提交步。原始分解见 `runs/step6-breakdown.json`。恢复网格仍为 66/120，计时网格为 78/720，剩余 642 条内含恢复的 54 条。按[历史单站吞吐](paired-results.md)粗估，门槛通过后还需约 31–32 小时，不含端到端再校验。本次无新增网格成绩。

## 配对状态和审计

共享根目录里没有 `rfb-paired-v1` 的可验证协议或 MuJoCo READY。已验证本端 16 个封存包，历史 485 条加上本次 6 条共 491 条，全部临时、未配对。双端有效分母为零，不能报告策略首处分歧。已生成的 `runs/step6-join/differences.csv` 每行保留未配对原因。旧静置实验只见[历史记录](reset-onset.md)。

先前 485 条与受干扰的两条共 487 条以同一套本地判据重算，13 个对照字段差异为零。随后新采集的四条均已逐条控制回放。首次空闲等待超时没有认领任何任务。检测到渲染进程自然退出并连续空闲后，新重复号的四次 `run`、`regrade --replay`、两次轨迹对照、`clock_breakdown`、结果导出、逐包校验和 `compare` 返回 0。最终 `qualify-clock` 返回 3，唯一阻塞项是全速。`check-contract` 返回 3，双端未复判。两者均是预期的拒绝结果。

## 版本与回归

本机基线为 `d86f5886f9c66f6ce7fab74f0701491116a20c76`，Isaac Sim 5.1、Isaac Lab 2.3、Windows RTX 5070、驱动 591.74。独立的 `runs/*/environment.json` 记录采集代码与方案，`seals/` 记录物理、回执和逐步时钟的摘要。大文件仅保留在本地。最初一次 Nsight 命令把 Python 的 -B 参数传给了分析器，退出 1，未启动仿真。修正独立启动参数后采集成功，退出 0。重复号 5 的两次采集与控制重放均返回 0，下一档启动前因 GPU 忙返回 1。两条历史同条件轨迹比较、两份本端临时包导出和校验、未配对表生成均返回 0。首次共享协议检查返回 3。

| 完整回归命令 | 退出码 | 范围 |
|---|---:|---|
| `& $cpu -B tools/check.py` | 0 | 修改前快速核验 |
| `& $cpu -B tools/check.py --full --jobs 2` | 0 | 19、171、18、12、14 和 14 项测试。主套件的 USD 项在普通环境中跳过一次。1,433 个固定文件、136 次历史尝试、25,496 帧、2,400 个编译初态及历史反例通过复核 |
| `& $cpu -B -m paired_isaac.usd_check $gpu` | 0 | 使用已安装的 USD 依赖补验 1 项 |

## 复现

在仓库根目录打开 PowerShell。下例使用[安装说明](setup.md)中的独立环境，已有环境可直接指定解释器路径。按[交换说明](exchange.md)核对两端计时锁所在目录。每次使用新的输出路径。

```powershell
$cpu = (Resolve-Path -LiteralPath '.venv-cpu/Scripts/python.exe' -ErrorAction Stop).Path
# 可选。若两仓位于同一父目录，可取消下一行的注释，显式指定同级共享目录。
# $env:RFB_EXCHANGE = Join-Path (Split-Path -Parent $PWD.Path) 'RUA-FactoryBench-exchange'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$id = [guid]::NewGuid().ToString('N').Substring(0,12)
```

下面的离线复核需要原始采集目录和 Nsight 数据库。仓库只附带摘要，新克隆可跳过此段，继续按下节重新采集。

```powershell
& $cpu -B -m paired_isaac.trace_summary runs/step5-trace-02-ns.sqlite --expected-steps 32 --out "runs/trace-$id.json"
& $cpu -B -m paired_isaac.step_study --out "runs/probes-$id.json"
& $cpu -B tools/step_compare.py --pair runs/rt-wall-01 runs/step5-full --pair runs/rt-quarter-01 runs/step5-quarter --out "runs/trajectories-$id.json"
& $cpu -B tools/step_compare.py --pair runs/rt-wall-01 runs/step6-full --pair runs/rt-quarter-01 runs/step6-quarter --pair runs/rt-eighth-01 runs/step6-eighth --pair runs/rt-handoff-02 runs/step6-handoff --out "runs/step6-comparison-$id.json"
& $cpu -B -m paired_isaac.clock_breakdown runs/rt-wall-01 runs/rt-quarter-01 runs/rt-eighth-01 runs/step5-full runs/step5-quarter runs/step6-full runs/step6-quarter runs/step6-eighth --out "runs/clocks-$id.json"
```

### 重新采集保持探针

先按[运行说明](paired.md)准备 GPU 环境和 NVIDIA 许可确认。各开关在不同进程独立测试。显式指定 `--api world` 可全程使用 World 接口，避免探针的默认分段对照。正式资格入口不接受这些诊断开关。

```powershell
$gpu = (Resolve-Path -LiteralPath '.venv-gpu/Scripts/python.exe' -ErrorAction Stop).Path
if ($env:OMNI_KIT_ACCEPT_EULA -ne 'YES') { throw 'Kit licence confirmation unavailable' }
$case = "runs/probe-input-$id"
& $cpu -B tools/paired.py qualify-clock --prepare-only --replicate 6 --out "runs/probe-conditions-$id"
& $cpu -B tools/paired.py run --manifest "runs/probe-conditions-$id/full.json" --prepare-only --out $case
if ($LASTEXITCODE) { throw "probe inputs" }
$episode = (& $cpu -B -c "import json,sys; print(json.load(open(sys.argv[1]))['episodes'][0]['episode_id'])" "$case/plan.json")
$base = @('-m','paired_isaac.gpu','--cpu-python',$cpu,'--plan',"$case/plan.json",'--pack',"$case/pack",'--ids',$episode,'--api','world')
function Invoke-StationProbe([string]$label,[string[]]$flags) {
    $dest = "runs/$id-$label"
    & $cpu -B -m paired_isaac.launch --strict --gpu $gpu --log "$dest.log" -- @base --probe 420 --out $dest @flags
    if ($LASTEXITCODE) { throw "incomplete probe $label" }
}
Invoke-StationProbe 'base-01' @()
Invoke-StationProbe 'nostats-01' @('--no-stats')
Invoke-StationProbe 'dispatch-01' @('--dispatcher')
Invoke-StationProbe 'th1-01' @('--threads','1')
Invoke-StationProbe 'th0-01' @('--threads','0')
Invoke-StationProbe 'base-02' @()
$opts = @('--p-cores','--cached','--buffers')
Invoke-StationProbe 'equal-01' ($opts + '--verify-targets')
Invoke-StationProbe 'equal-base' @('--p-cores','--verify-targets')
Invoke-StationProbe 'opt-01' $opts
Invoke-StationProbe 'pcore-01' @('--p-cores')
Invoke-StationProbe 'buf-01' @('--p-cores','--buffers')
Invoke-StationProbe 'opt-02' $opts
Invoke-StationProbe 'compact-equal' ($opts + '--compact' + '--verify-targets')
Invoke-StationProbe 'compact-hold' ($opts + '--compact')
```

可选的 CUDA 追踪使用 Nsight Systems。历史采样使用 2025.1.3。若 `nsys.exe` 未加入 PATH，可将当前会话的 `RFB_NSYS` 指向已安装的可执行文件。

```powershell
$nsys = if ($env:RFB_NSYS) {
    (Resolve-Path -LiteralPath $env:RFB_NSYS -ErrorAction Stop).Path
} else {
    (Get-Command nsys.exe -CommandType Application -ErrorAction Stop).Source
}
& $cpu -B -m paired_isaac.launch --strict --gpu $gpu --log "runs/$id-trace.log" --nsys $nsys -- @base --probe 96 --trace --out "runs/$id-trace"
if ($LASTEXITCODE) { throw "profile failed" }
& $cpu -B -m paired_isaac.trace_summary "runs/$id-trace-ns.sqlite" --expected-steps 32 --out "runs/$id-trace.json"
```

以下对照需要已安装 CUDA 驱动和带 Python 3 的 WSL2 发行版。历史测量使用 Ubuntu 22.04。示例使用默认发行版，可通过当前会话的 `RFB_WSL_DISTRO` 指定 `wsl.exe --list --verbose` 所列的 WSL2 名称。两次 Windows 测量在两端，WSL2 两次居中，四次均共用计时锁。仅比较接口延迟，不执行工单。不要在计时期间启动分析器、录像或其他渲染任务。

```powershell
@'
from paired_isaac.launch import exclusive,exchange_root,no_kit,sample
from paired_isaac.plans import write
from pathlib import Path
import json,os,subprocess,sys
distro=os.getenv('RFB_WSL_DISTRO')
wsl=['wsl.exe'] + (['-d',distro] if distro else [])
code=Path("paired_isaac/driver_probe.py").read_bytes()
with exclusive(exchange_root()):
    no_kit()
    if sample()["util_pct"]>25: raise RuntimeError("GPU busy")
    for k in ("native1","wsl1","wsl2","native2"):
        cmd=(wsl+["--exec","python3","-B","-"]
             if k.startswith("wsl") else [sys.executable,"-B","-"])
        raw=subprocess.check_output(cmd,input=code,timeout=55)
        write(f"runs/{sys.argv[1]}-driver-{k}.json",json.loads(raw))
'@ | & $cpu -B -X utf8 - $id
& $cpu -B -m paired_isaac.step_study --prefix "$id-" --out "runs/$id-study.json"
```

正式复现使用[四项单站验证与分批续跑](clock-contact.md#复现与续跑)。为新一批选独立的 `--replicate`，本次第二版用了 6。新版本的采集和资格评估必须使用同一份代码。封存后的旧版本仍能使用 `clock_breakdown` 检查原始时钟。共享协议校验、导出、核包及合并命令见[交换说明](exchange.md)。代码变更不自动填补任何未运行条件。
