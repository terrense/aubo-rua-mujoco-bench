# 48 项工单的在线验收

[本地验收台](../qualification/index.html)　[可机读结果](../qualification/summary.json)　[2 秒滚动实验](microphone.md)　[工单原表](../catalog/data/tasks.json)

选取原仓每项工单的 **L0 / seed 1000**。一次运行从对应初态开始，直到上游规则执行器结束、联锁阻止继续或达到仿真预算。最终按每项工单自己的终点验收。目标是验证后端的物理与工艺可执行性。总共 2,400 个公开初态中，其余 2,352 个在本轮没有在线执行。没有开放盲测、策略权限或模型排行榜。

## 判定与复核

| 统计口径 | 通过 | 未通过 | 异常退出 |
|---|---:|---:|---:|
| 48 项各自首次运行 | 31 | 14 | 3 |
| 同一配置一次重跑 48 项 | 48 | 0 | 0 |
| 以上各轮及全部中间尝试 | 115 | 18 | 3 |

[逐项录像与判项表](../qualification/README.md)列出每张工单的原始结果和统一复核。统一批次共 394,108 个有效物理步，294 个判项全部通过，包含 [B01 双臂交接](../qualification/film08/B01/film.mp4)、[D01 待取停机](../qualification/film08/D01/film.mp4)、[D02 卸盘回送](../qualification/film08/D02/film.mp4) 和 [D05 逆向返修](../qualification/film08/D05/film.mp4)。总档案共 136 次尝试，1,039,227 步。相同开发初态反复用于调试，136 次尝试不能用于估计泛化成功率。


- 首轮只取每个编号第一次运行。对接触误判、相机失效、异常退出保留原结论。带 `expert_error` 的尝试进入失败分母，没有补造缺失的末段。首次与统一复核之间的调试尝试全部保留。
- 统一复核固定了控制选项、工装、接触模型和 2 ms 物理步。48 个工位在同一 GPU 世界里，位置偏移见每项 `input.json`。站间接触、缓冲区饱和、硬件回退会触发执行错误。批量排列影响浮点精度，重跑应比较原判项和连续时间。
- `live03` 首次执行 B、D。`live04` 修正相机并执行 A、F、H 和部分 B。`live05` 修正触点时序、支撑力矩及运输控制，执行其余工单和回归。`live06` 引入夹爪接触对重建、力反馈按压和加宽撑盖。`live07` 只对 F01/F02 测试弹性压头。`live08` 为统一复核。
- 原判据和场景生成代码冻结于 [Stage 3](../vendor/stage3/benchmark/stage3/)。CPU 侧以每一帧原始控制、关节、速度及接触重新执行相同的上游控制器与裁判，另行重算驱动与滚阻，并对每个通过回合破坏一项必要证据确认拒绝。离线重判和反例都不增加物理尝试数。重判共享原裁判实现，不能排除裁判自身的系统性盲点。

## 优先复查的失败

| 工单 | 失败证据 | 改动和新观测 |
|---|---|---|
| B01 | [初次录像](../qualification/film03/B01/film.mp4)中物体已到台，记录仍出现意外支撑、过早释放和交接中断。接触发生于步初，旧分类器用步末夹爪定位，移动时把部分指垫接触算到了指杆。 | 统一到步初。原判据仍要求左独持 100 ms、空中共持 80 ms、右独持 100 ms、最终连续释放稳放 500 ms。 [重新积分](../qualification/film05/B01/film.mp4)共持 520 ms，稳放 2.460 s，时长 17.664 s。|
| B03–06、D02、D03 | [B03](../qualification/live03/B03/expert.json) 在观察后 0.43 s 误停。[D02](../qualification/film03/D02/film.mp4) 触发联锁，[D03](../qualification/film03/D03/film.mp4) 未确认安全停靠。 | 旧适配器只更新刚体，光学观测读取了过期相机矩阵。同步更新相机与射线几何。旧回放由 `legacy_camera.json` 显式区分。[D02 卸料和回送](../qualification/film05/D02/film.mp4) |
| D01 | [装盘后被拦截](../qualification/film03/D01/film.mp4)。运载车行驶时麦克风已滚偏，虽有盘面支撑，末态全姿态误差约 3.655°，超出 3°。| 对 C01、C06、D01 的 018 运输参考轨迹限至 0.40 m/s、0.27 m/s²，保留原工单时限。 [新运输](../qualification/film05/D01/film.mp4)取件前滚转峰值仍约 11.35°，落盘后全姿态误差约 2.06°。D01 到带料过窗并在交接区稳定停机即结束。|
| D04 | [初始载盘联锁](../qualification/live03/D04/expert.json) 在 0.6 s 阻断。角速度没有连续 120 步满足条件。| 将 C/D 的滚阻作用限制为台面、车面或载盘实际承载且未接触指垫的时刻。[到站分流](../qualification/film05/D04/film.mp4)。D05 [返修逆送](../qualification/film05/D05/film.mp4)、D06 [堵转隔离](../qualification/film06/D06/film.mp4) 的工艺分别核验。 |
| E02 | [按色入库](../qualification/live05/E02/expert.json) 第 995 步报手臂干涉。间隙 0.507 mm，报告点位于对侧表面。 | 沿测得法向恢复传感体一侧的点，仍用原 0.5 mm 判域，歧义时保守算指杆。对 30 次执行的 519,861 个夹爪触点复核，只有该点归属改变。[重新执行](../qualification/film06/E02/film.mp4)。 |
| F01、F02 | [撑盖失败](../qualification/film05/F01/film.mp4) 时盖子看似已打开，刚性边缘接触在两指间切换。将半开度从 7 增至 42 mm 的[对照](../qualification/film06/F02/film.mp4)仍失败。 | 恢复 7 mm。仅左手撑盖压头采用弹性接触估计，右手抓取和盖铰链不变。单独复跑时 [F01](../qualification/film07/F01/film.mp4) 和 [F02](../qualification/film07/F02/film.mp4) 的 `hold_s` 分别 3.866、3.978 s。仍要求开度 ≥65°、两垫连续撑开及越沿。|
| F03–06 | [双件分格](../qualification/film04/F03/film.mp4) 等报告意外指杆接触。 | 步初归属修正后用原抓放流程重跑。未给接触闪断增加宽限。[重新执行](../qualification/film05/F03/film.mp4) |
| H04 | [刚性同程按压](../qualification/film04/H04/film.mp4) 的两键行程差 0.614 mm，未达到严格大于 1 mm 的要求。 | 对两个按键使用同一控制律，上一帧法向合力经 20 ms 低通，按 4 kN/m 虚拟刚度抬腕，上限 15 mm。弹簧和判据保持不变。[实测行程](../qualification/live06/H04/expert.json) 17.052 和 8.632 mm。 |

### 为什么录像里压住了，还会判失败

统一取 F02 第 2,000–4,499 个零起始物理步，对每个左爪指垫与杠杆的所有法向力按步求和。此窗口只用于故障诊断，原裁判按真实开盖、抓取与越沿事件划分阶段。表中数字可在 [summary.json](../qualification/summary.json) 的 `pad_forces_ticks_2000_to_4499` 中核对。

| 压头与半开度 | 指垫 0 / 1 零力步数 | 两指各自法向力中位数 |
|---|---:|---:|
| 刚性，7 mm，live05 | 0 / 2,500 | 3.222 / 0.000 N |
| 刚性，42 mm，live06 | 1,787 / 378 | 0.000 / 3.185 N |
| 弹性，7 mm，live07 | 0 / 0 | 1.643 / 1.579 N |
| 弹性，7 mm，live08 | 0 / 0 | 1.663 / 1.564 N |

左臂在刚性压头条件下只靠一个指垫也能撑住盖子。两指是否同时承载要看力记录。弹性压头允许接触处发生微小压缩，改善两指分担载荷的情况。不同批次的工位偏移也不同，不能由此表单独反推真实材料刚度。

## 仿真范围与局限

- **动力学**由 Isaac Sim 5.1 的 PhysX GPU 积分。CPU 侧加载 MuJoCo 对应的模型和规则程序，提供运动学、候选规划、相机视锥与射线。在线推进由 [适配器](../factorybench/expert.py) 转交 [GPU 工位](../factorybench/campaign.py)。物体自由运动，未吸附、瞬移或按录像设定抓取结果。每站控制器可访问物理真值，不能据此声称视觉策略具备同等能力。
- **记录**中 `physics.npz` 的 `q/v` 为步末读数，`ctrl` 为控制指令，`drives` 为位置与速度目标。`contacts` 依次为零起始步号、两个几何编号、法向力 N 和工位坐标 m。`detail` 为法向、间隙和两个刚体编号。`roll` 记录支撑力、施加的滚阻矩、步末角速度。无滚阻时该数组为空。500 Hz 记录无法恢复求解器内部每个子步或实际电机轴力矩。
- **接触**中，018 的 62 g 版本使用[扫描网格拟合](microphone.md)。F01/F02 按原工单使用独立的 88 g 五段盒体，几何偏差仍在。滚阻使用 2.5 mm 力臂和单步角动量限幅，按上一帧载荷计算，采样间仍可能短时做正功。夹爪扭转接触半径 18 mm、最小半径 6 mm 属近似。弹性压头用 20 kN/m、20 N·s/m 的局部力弹簧，约 1.6 N 单点载荷对应 0.08 mm 压缩，尚无实测标定。这是明确的工装版本差异，不应与刚性压头混报。
- **录像**使用 Isaac Sim RTX 对实测运动学状态重新渲染，每帧对应归档的一个 2 ms 步，保留时间戳。镜头跟随和材质仅影响展示。画面不作为裁判证据。夹爪、工位表面和光照仍含代理几何或估计参数。低采样率画面看不出毫秒级失触，应结合接触轨迹核查。录像为 1280 × 720，常规版本 12 fps。Kit 曾在 5 段中报告渲染内部丢帧，使用完全相同的物理轨迹另行渲染为 15 fps，检查新日志并逐帧解码。具体为 live03 的 D05，live05 的 D01、C06、G02 和 live08 的 F03。
- **还需实测**的量包括两种实物的质量与重心、指垫力压曲线、弹簧力位移、载盘表面的起滚角、空载及负载制动曲线和相机标定。量具、坐标、频率和模板见[现场采集说明](../calibration/README.md)。

## 复现

按[环境说明](setup.md)准备 `$cpu`、`$gpu` 和已接受许可的会话。每次使用新目录。命令仅针对公开开发初态。多工位并发会提高内存负荷，单工位复查可缩小 `--tasks` 范围，并在记录中保留工位偏移。

```powershell
& $cpu -B -m factorybench.compile --layout 0 --seed 1000 --jobs 3 --out runs/first48
$codes = (& $cpu -B -c "from catalog import tasks; print(' '.join(t['code'] for t in tasks()))").Split(' ')
& $gpu -B -u -m factorybench.campaign --cpu-python $cpu --pack runs/first48 --out runs/recheck --tasks $codes --gentle --soft-tip --compliant
& $cpu -B -m factorybench.qualify --only-replay runs/recheck --jobs 4
& $gpu -B -u -m factorybench.film --cpu-python $cpu --run runs/recheck --pack runs/first48 --out runs/films --tasks ALL --fps 12 --samples 2
& $cpu -B -m factorybench.gallery --run runs/recheck --films runs/films --out runs/index.html
```

已有证据的离线完整审计可直接运行 `& $cpu -B -X utf8 tools/check.py --full --jobs 4`。单条重判可用 `& $cpu -B -m factorybench.expert --replay qualification/live05/B01`。所有重试都有独立目录和摘要，文件哈希由 [清单](../evidence/sha256.json) 固定。
