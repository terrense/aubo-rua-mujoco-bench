# 同一张显卡上，D01 为什么赶不上实时

[批次与校验摘要](../reports/paired/platform-verification.json) · [逐请求实测](../reports/paired/native-baseline.json) · [三次物理轨迹交叉核验](../reports/paired/native-trajectory.json) · [早期分项实验](step-performance.md) · [双引擎信号对照](peer-evidence.md)

**Windows 上的全速单站仍未通过。** 本次两轮从第一个请求起全部超限。相同的物体运动轨迹可以伴随不同的墙钟耗时。单站按最差请求验收，物理交付和控制回放均不能抵消超时。

## 一次决策有多少时间

D01 正常工况，L0/1000，018 麦克风，公开反馈规则。GPU PhysX，TGS 32/8，2 ms 步长，单站无渲染。12 ms 注入延迟下，本次每个请求到期 6 步。时钟允许 4 ms 的绝对误差，故必须在 16 ms 内提交，且观察年龄不得超过 50 步。第 1 步等到 2 ms 才能开始，余下全部工作只有 14 ms。

| Windows RTX 5070，驱动 591.74 | 上轮基线 | 复测 7 | 复测 8 |
|---|---:|---:|---:|
| 误差超限请求 | 23/23 | 23/23 | 23/23 |
| 绝对误差中位数，ms | 47.664 | 50.329 | 50.590 |
| 最快一组 6 步的 `World.step` 合计，ms | 34.932 | 37.654 | 33.274 |
| 单独看步进就超预算 | 23/23 | 23/23 | 23/23 |
| 扣去步进后其余工作仍超预算 | 21/23 | 22/23 | 22/23 |

复测 8 的首个请求在第 80 步采样。墙钟共 67.624 ms，误差 55.624 ms。六次步进合计 45.622 ms，其余时间包括首步到期、驱动写入、接触查询、状态回读、进程通信与调度。逐请求按不重叠的时间区间分解。单看步进的中位数为 44.086 ms，去掉首步到期与步进后的其他工作中位数为 16.416 ms。分项是已测区间的拆账，不能把扣除一段耗时当作实际提速。

三轮均有 16,514 步。相邻两轮逐一比较 17 个物理数组的形状、类型、有限性和字节，全部一致。复测 8 的 2,490 个指垫接触步中，外加滚阻力矩非零的步数为 0。两轮复测的整卡显存采样峰值为 4,603 和 4,366 MiB，显卡总量为 12,227 MiB。每 5 秒采样一次，不能排除采样间的尖峰。未观察到显存耗尽、后端回退或接触缓冲区溢出。

## Windows 能解释多少

`World.step` 内部同时有引擎、主机调度、驱动、CUDA 和同步。其他阶段也会与 CUDA 交互。仅给函数计时无法把墙钟开销全部归给 PhysX 或 Windows。[另一次保持工况的 Nsight 采样](../reports/paired/step5-trace.json)中，32 步每步发射 834 个内核，内核覆盖时间最短 3.283 ms，已超过每步均摊的 2.333 ms。采样有扰动，场景阶段也不同，不能将这个数字当作无分析器或其他操作系统的硬下界。

本机可见的磁盘分区与启动项中未找到原生 Linux。实测 Ubuntu 22.04 被检测为 WSL2，`native_linux=false`。[WSL 使用宿主 Windows 的 GPU 驱动](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)，无法隔离 Windows 驱动路径。H20 也会同时更换 CPU、GPU 和驱动。[NVIDIA 对 H20 的说明](https://forums.developer.nvidia.com/t/does-the-h20-graphics-card-support-isaac-lab-isaac-sim/339701)与 [Isaac Sim 5.1 要求](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)均说明缺少 RT Core 的显卡不受支持。因此发布的 Linux 栏保留为空。

## Linux 服务器上测到了什么

[H20-3e 两轮实测](../reports/paired/h20-cuda.json) · [RTX 5070 的 Windows 与 WSL2 原始摘要](../reports/paired/step5-study.json) · [CUDA 测量脚本](../paired_isaac/driver_probe.py)

同一段空内核 PTX，预热 40 轮，每个窗口实测 500 轮。每格给出两轮各自的中位数，单位为微秒。单发包含一次同步，批量为连续发射 64 次并在末尾同步后的单次均摊。事件区间包含设备等待下一次提交的间隙。

| 平台 | 单发同步 | 64 次批量均摊 | CUDA 事件均摊 |
|---|---:|---:|---:|
| RTX 5070 · Windows | 23.500 / 20.400 | 3.780 / 3.584 | 3.138 / 2.992 |
| RTX 5070 · WSL2 | 31.100 / 32.300 | 3.986 / 4.080 | 3.185 / 3.290 |
| H20-3e · Linux 容器 | 10.512 / 10.501 | 5.390 / 5.386 | 5.371 / 5.336 |

H20-3e 的单发同步更快，连续提交时单次分摊耗时却高于这台 Windows 工作站。服务器运行在 Docker 中，可见 HAMI 组件，驱动 580.105.08、Python 3.12.3。两次开测前设备利用率分别为 0% 和 1%，不能由此证明物理卡独占。主机、显卡、驱动、解释器和资源调度都有差异。两端只比较各自的本地耗时。

服务器未运行 Kit、PhysX 或工单。这些数据不能推算 D01 的步进时长，也不能分离 Windows 开销。原始输出在两端逐字节核对。公开摘要去掉了设备标识，并保留每个结果文件的 SHA-256。

## 如何做同卡复测

使用同一物理主机，分别直接启动 Windows 和原生 Linux。准备同一版仓库、已获得许可的 Isaac Sim 5.1.0.0、Isaac Lab 2.3.0、PyTorch 2.7.0+cu128、Python 3.11.15、MuJoCo 3.3.7 和 NumPy 2.3.5。CPU 与 GPU 解释器分开。只在空闲的单卡工作站上运行。另有多张卡可见时，`CUDA_VISIBLE_DEVICES` 需为一个完整的物理 GPU UUID。确认两端供电、温控与后台负荷可比。

在 Windows 的 PowerShell 中指定已有解释器。用一个新的复测编号，以下两端均用 9。为保证起点完全相同，先生成输入包。

```powershell
& $cpu -B tools/paired.py qualify-clock --prepare-only --replicate 9 --out runs/r9-plans
& $cpu -B tools/paired.py run --prepare-only --manifest runs/r9-plans/full.json --out runs/r9-win
```

将 `runs/r9-plans/full.json` 及此时 `runs/r9-win` 内的 `plan.json`、`pack/` 原样复制到 Linux，后两项放入全新的 `runs/r9-linux/`。两端都在各自的本地盘上执行，勿复制已运行后的环境、日志、声明或封存。

```powershell
& $cpu -B tools/paired.py run --resume --gpu $gpu --manifest runs/r9-plans/full.json --out runs/r9-win
& $cpu -B tools/platform_timing.py --windows runs/r9-win --out runs/r9-baseline.json
```

Linux 下将 CPU、GPU 两个变量指向各自虚拟环境的解释器，保留虚拟环境的符号链接。仿真进程需要已有的许可确认。单独设置本次实验的交换目录与线程数。

```bash
export RFB_EXCHANGE="$PWD/runs/r9-exchange"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$CPU" -B tools/paired.py doctor
"$CPU" -B tools/paired.py run --resume --gpu "$GPU" --manifest runs/r9-plans/full.json --out runs/r9-linux
```

两端都完成后，将整个 Linux 运行目录带回同一版本的工作树。逐字节复制，避免文本换行转换。

```powershell
& $cpu -B tools/platform_timing.py --windows runs/r9-win --linux runs/r9-linux --out runs/r9-pair.json
```

工具复查封存、运行时版本、CPU 型号与可用核数、GPU 身份摘要、输入包、代码、请求采样步与等待步。若两端均有异构核心拓扑信息，核对选择的逻辑核心数量。只在等待步序列及物理数组完全一致时给出耗时差。驱动版本分别保留。只凭该项对照仍无法细分内核、驱动和系统的独立贡献。

完整扩样仍以[四项单站资格](clock-contact.md)为准。前批四分之一速、八分之一速及 B01 的通过记录只用于历史说明。新批必须在同一版代码、相同复测编号和同一运行环境下通过全部四项。恢复覆盖维持 66/120，计时覆盖维持 78/720，剩余 642 条包括恢复的 54 条。
