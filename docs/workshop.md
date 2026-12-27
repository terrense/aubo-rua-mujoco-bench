# 车间复现实验　麦克风过窗，空盘返回

[主页](../README.md) · [离线回放](../benchmark_release/v1_1/index.html) · [成功恢复](../benchmark_release/v1_1/workshop/compound/cycle.mp4) · [正确停机](../benchmark_release/v1_1/workshop/jam/cycle.mp4) · [44 回合结果](../benchmark_release/v1_1/workshop/summary.json)

![麦克风传送的一次完整过程](gallery/cycle.gif)

## 先复现，再替换决策器

在安装根目录 requirements.txt 的 Python 3.11 环境下运行。命令输出到新目录，保留原始记录。物理跑分不需要显卡或模型服务。生成视频需 OpenGL 和中文字体，非 Windows 可将环境变量 `RUA_FONT` 指向可用的中文字体文件。

```sh
python -m benchmark.workshop --condition compound --out runs/shop01
python -m benchmark.workshop.film runs/shop01/compound
python -m benchmark.workshop --condition jam --out runs/shop02
python -m benchmark.workshop.film runs/shop02/jam
python -m benchmark.workshop --policy benchmark.workshop.probe:make --out runs/probe01
```

最后一项是有意不完成任务的 [最小外部策略](../benchmark/workshop/probe.py)。它只调度、读一次泊车结果，然后退出。预期 `protocol_ok=false`。用这个例子检查换策略后是否真的影响了结果。

### 决策器接入

从仓库根执行 `python -m benchmark.workshop --policy my_agent:make --out runs/agent01`。在 Python 能导入的 `my_agent.py` 中定义 `make(available)`，接收已注册技能名元组，返回实现 `reset / decide / consume / tokens_used` 的 [RUA Policy](../llm/upstream/agent_harness/agent/policy.py)。可以复制上面的 probe 作为模板。每次 `decide(view)` 选择一个 `Decide("技能名", {})`，或 `Finish(是否声称成功)`。参数由工位从已验证的观测绑定。接模型时要据实填写预算消耗。

车间使用仓库内的 [RUA 闭环](../llm/bridge.py)，通过 ToolClient、注册表、执行回执和每回合临时账本运行。默认决策来源是 [CyclePolicy](../benchmark/workshop/runtime.py)，它在前一版传送带规则策略上增加调度与回程分支。**本批次未调用语言模型**。允许替换受信任的本地策略，同进程 Python 接口不能隔离主动访问磁盘或仿真实例的代码。提交第三方评测前需要独立进程和文件权限隔离。

| 可见通道 | 含义 |
|---|---|
| `view["payload"]["task"]` | 目标物、工艺与卡滞时的要求。所有工况使用同一任务文本 |
| `sensors` | AGV 状态、绿黄灯、当前告警与语音事件代号、交付确认标志 |
| `history` | 之前的技能和结果，例如按键行程、泊车余量、相机复查、带速和方向 |
| `receipt` | 首步之后有上一动作执行状态、调用成败、物理效果是否已核验和失败说明 |
| 仅供评分 | 初态精确坐标、注入配置、所有接触、速度、事件时间、最终结果和未执行的轨迹 |

日志中 `steps[i].observation` 是执行第 i 步之前记录的实际公开载荷。`result` 和 `truth` 在动作后写入。完整 JSON 只供审计，禁止整份输入策略。RUA 的位姿来自带量化的仿真定位技能。到位判断通过几何光线检测。两者均未训练视觉检测器。

## 四重故障，31 次动作

首批种子 0 加上 [两批额外初态](../benchmark_release/v1_1/workshop/holdout/summary.json) 合计 132 回合，33 个独立初态，各跑四种工况。正常、四重故障、回程按空各有 33 次完整往返。33 次卡滞均核验停机且申报未完成。故障类型在 [首批](../benchmark_release/v1_1/workshop/summary.json) 和 [其余逐步记录](../benchmark_release/v1_1/workshop/holdout/evidence.jsonl.gz) 中可以逐例复查。恢复工况下 66 / 66 完成往返，适用范围是这些已知故障和确定性脚本。

[查看完整 JSON](../benchmark_release/v1_1/workshop/compound/case.json) · [50 Hz 重放数据](../benchmark_release/v1_1/workshop/compound/motion.npz) · [车载视角与 ROS 2](mobile.md)

| 仿真秒 | 决策时依据或随后可读的回执 | 策略选择及裁判如何核实 |
|---:|---|---|
| 0.160 | 车辆在门口，黄灯 | RUA 调用 `agv.dispatch`，导航规划器负责绕柜与局部控制 |
| 10.850 | 到达报告为真，停车核验却返回 `ready=false`，余量 −54.863 mm | 请求 `agv.repark`，重新检查。12.740 s 余量 +45.996 mm，整车静止后放行 |
| 15.414 → 20.732 | 左臂已验证夹持，装载确认成功 | 裁判读到双指接触、离筐和托盘支撑，以及足够长的低速稳定区间 |
| 23.056 | 启动按钮第一次没按到，面板显示黄灯和零带速 | 重按并读面板。23.290 s 触发正送，随后测得 +104 mm/s |
| 28.318 | 没有到位通知，带速仍是 +104 mm/s | 主动 `station.query_camera`。裁判在 27.890 s 已看到光学通道命中，28.400 s 才有主动复核回执 |
| 29.242 | 右侧停止键首次按空，面板仍是绿灯 | 再按、复核。30.084 s 盘位 401.344 mm，距上限 3.656 mm，带速为零 |
| 33.102 → 37.538 | 右臂有夹持证据，交付核验通过 | 检查离盘、在 B 台连续稳定 ≥500 ms、已释放。回程还未完成 |
| 38.736 → 41.608 | 左臂已在左蓝键待命，交付已确认 | 右臂按右蓝键，确认回程速度 −80 mm/s。载物时不允许反向 |
| 49.426 → 50.788 | 左侧接近开关触发 | 左臂按左蓝键，确认回弹和停带。盘心最终 −242 mm，物品仍稳在 B 台。19 项里程碑全部通过 |

四个故障分别是短停、正送按空、到位通知丢失、正送停止按空。回程启动按空另设 `return_miss`，不能把两项数据合并成五重故障。持续卡滞 `jam` 也单独运行。卡滞时速度衰减，驱动仍处于正向，不能只凭零速离开。麦克风例在 22.254 s 触发告警，22.564 s 触发停带，23.172 s 复核关闭，策略申报未完成。裁判记录 `safe_stop=true`、`cycle=false`、`delivery=false`。

## 真值从哪里来

[几何](../benchmark/workshop/geometry.py) → [500 Hz 接触与传感](../benchmark/workshop/cell.py) → [工位互锁和回执](../benchmark/workshop/runtime.py) → [独立判分](../benchmark/workshop/judge.py) → [离线复判](../benchmark/workshop/suite.py)

1. 每回合创建一套 MuJoCo 模型。7 × 6 m 内部空间，5 m 外墙，西门净宽 1.60 m、高 2.50 m。车体、物品、托盘与按键在同一世界运行。物品持有关系来自接触，无中途重置或焊接取放。停车余量按旋转后车体四角相对蓝框内沿计算。
2. 物理步长 2 ms。事件来自夹爪接触、支撑面、速度、姿态、光学命中、按钮行程及带速。黑色两键控制正送，蓝色两键控制回程。指定侧指垫触碰且下压至少 4 mm 才计数。回弹到 1 mm 以下且不再接触才可再次触发。托盘为伺服滑台，输送带的辊纹只用于显示。
3. 交接区必须满足 `0.253 < x < 0.405 m`、光学确认、驱动关闭、带速绝对值小于 4 mm/s。B 台目标中心为 (0.825, 0) m，X、Y 容差分别小于 26 和 22 mm。放稳要求还有高度、姿态和低速条件。回程时物品必须持续在 B 台，归位允许偏差小于 10 mm。
4. 录像每秒 12 帧，来自 50 Hz 位姿记录。判分依据是每个技能边界保存的隐藏样本和由物理步累计的事件与计数器。离线复判不从录像推断接触，也无法从 50 Hz 文件还原全部 500 Hz 物理过程。`cycle` 验证完整流程，`protocol_ok` 另核验任务类别和策略最终声明。已测试删除中间事件、只给终点、未卸载回送、残余驱动等反例。
5. 仿真按技能推进，策略思考期间物理时钟暂停。该回合仅剩 3.656 mm 的位置裕度，按原速度约等于 35 ms。因此闭环演示不能推断实时推理或实机时序可行性。[原版时序对照](timing.md)

### 报警如何进入环境

两侧工业灯显示黄停绿行，另有 2 Hz 红色闪灯。报警事件写入仿真时钟。`CycleAdapter(..., on_speech=callback)` 可让仿真前端收到 `callback(仿真秒, WAV字节)`，每次报警只触发一次。默认无头运行时不访问系统扬声器。播放器将预先用 [中文 SAPI 合成](../benchmark/workshop/voice.ps1) 的 [语音片段](../benchmark_release/v1_1/workshop/voice) 按触发时间写进 MP4。报警解除后允许短语播完。回放片尾保留约 3.5 秒静帧，不计入完成时间。红灯和音轨是模拟事件表现，无声学空间建模。

## 批量评测与复核

```sh
python -m benchmark.workshop.suite --out runs/shop44 --jobs 3
python -m benchmark.workshop.suite --out runs/shop44 --check
python -m benchmark.workshop.suite --out runs/seed61 --seed 61 --jobs 3
python -m benchmark.workshop.suite --out runs/seed83 --seed 83 --jobs 3
python -m benchmark.workshop.holdout --pack runs/seed61 runs/seed83 --out runs/more
python -m benchmark.workshop.holdout --check --out runs/more
```

每批 11 种物品、每种 4 个配对工况。种子控制平面初值的 X ±26 mm、Y ±35 mm、偏航 ±24°。套件只为麦克风保存额外的可视化运动文件。`--resume` 仅用于接续同一批次。自定义策略批量评测和复核都需传入相同的 `--policy`。新种子 61、83 只针对车间扩展做初态复验，与 1.0 同号种子、同一批物体有联系，不能宣称未见物体泛化。
