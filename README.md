# RUA-FactoryBench · Isaac Sim

面向工业协作、故障恢复与实时决策研究的仿真基准。**v0.2.1 是 Isaac Sim 路线的开发验收版**，与 [MuJoCo 第三阶段](https://github.com/terrense/aubo-rua-mujoco-bench/tree/15fba868c0e4b7fa2c0e06efd31204012a0e62e4) 共享工单编号、布局、物体和初态。这次在 PhysX GPU 上逐项执行第三阶段 48 张工单，按原裁判验收。所有尝试都是开发数据，尚未开放策略排名。

[查看 48 项工单](catalog/README.md) · [离线浏览器](viewer/index.html) · [复现步骤](docs/setup.md) · [验收协议](docs/protocol.md) · [实机标定表](calibration/README.md) · [实验日志](EXPERIMENT_LOG.md)

## 第三阶段实测

[在线逐项查看录像与判定](qualification/README.md) · [本地验收台](qualification/index.html) · [逐项结果与失败分析](docs/qualification.md) · [全部判项摘要](qualification/summary.json) · [麦克风滚动对照](docs/microphone.md)

**L0 / 1000** · 统一配置复核 **48/48 项通过，294/294 个判项通过**。首轮 31 项通过、14 项未过、3 项异常退出。每张工单总共 50 个配对初态，本轮只选一个。打开本地 HTML 可查看每个工单的第一轮、重试、逐项判定、录像和 500 Hz 原始证据。GitHub 只显示 HTML 源码。

| [B01 · 从料筐到空中交接与 B 台释放](qualification/film08/B01/film.mp4) | [D01 · 小车进站、带料过窗和按键停机](qualification/film08/D01/film.mp4) |
|---|---|
| [![B01 双臂共持](qualification/film08/B01/frame.png)](qualification/film08/B01/film.mp4) | [![D01 卸车装盘](qualification/film08/D01/frame.png)](qualification/film08/D01/film.mp4) |
| 空中共持 0.518 s，释放稳放 2.454 s。查看[首次误判](qualification/film03/B01/film.mp4)。 | D01 在交接区稳定待取结束。对照[落盘姿态超限](qualification/film03/D01/film.mp4)和 [D02 卸盘回送](qualification/film08/D02/film.mp4)。 |

画面由 Isaac Sim RTX 从每次运行的实测状态重新渲染，标注仿真时间，未插值。裁判依据每 2 ms 的接触、指令和状态，视频只用于观察。按键、指垫、物体、材质和光照含估计参数。[实机标定](calibration/README.md)仍需现场测量。

## 历史工程样板

| [双臂空中交接 · 16.6 秒录像](examples/handoff/wide.mp4) | [双向传送车间 · 完整往返录像](examples/workshop/wide.mp4) |
|---|---|
| [![i10H 和 i5H 空中共持麦克风](examples/handoff/frame.png)](examples/handoff/wide.mp4) | [![小车、双臂和过窗输送装置](examples/workshop/frame.png)](examples/workshop/wide.mp4) |
| i10H 夹起，双臂共持 538 ms，i5H 放到 B 台。最后连续稳定 2.11 s。 | AGV 进站、装盘、按钮正送、过窗、卸盘、B 台交付、空盘回程。19 个环节均有证据。 |

两段实录来自本仓工程样板的 PhysX GPU 复跑。它们有自己的物理参数和工艺，单独复判。第三阶段的 B01 和 D01–D06 使用各自的工单与初态。

## 能复现到哪一步

| 核验项 | 本版证据 | 结论边界 |
|---|---:|---|
| [任务与资产](catalog/data/) | 8 族、48 项工单、100 类目录物体 | 27 项单臂，21 项双臂，9 项含小车。物体按工艺分配 |
| [配对初态](evidence/starts.json) | 48 × 5 布局 × 10 初态，共 2,400 组 | 已从归档首帧和工位定义编译几何、关节、质量和惯量 |
| [原裁判复验](factorybench/reference.py) | 2,400 条原始记录和 2,400 个证据变异 | 原记录判据一致，变异全被拒绝。未新增策略回合 |
| [GPU 复位](evidence/resets/) | 每项每布局首个种子，共 240 个初态 | 每站保持 0.5 s，记录 710 条工件与机构轨迹。另有 48 个无补偿对照 |
| [跨引擎对照](evidence/paired.json) | 同一批 240 个初态 | 比较最大位移与姿态变化。静置实验不产生工单成绩 |
| 第三阶段在线工单 | 48 张工单，L0 / 1000 | 在线闭环、逐步重放、负例及录像均见[验收记录](docs/qualification.md)。历史样板单列 |

固定 62 g 工件、惯量和台面滚阻，修正网头与尾端碰撞曲面。B01 在 2 s 静置中最大水平偏移由 5.487 mm 降至 0.636 mm，最大姿态变化由 15.216° 降至 1.649°。旧 0.5 s 静置档报告的是三维位移，保留作[历史对照](EXPERIMENT_LOG.md)。

## 从这里开始

克隆后双击 [viewer/index.html](viewer/index.html) 离线查看工单、布局、种子和各工位的漂移记录，GitHub 网页只显示 HTML 源码。只读工单仅需 Python 3.11 标准库。

```powershell
git clone https://github.com/terrense/rua-factorybench-isaac.git
Set-Location rua-factorybench-isaac
py -3.11 -B -X utf8 -m catalog resolve B01 0 1000
py -3.11 -B -X utf8 -m catalog list --task D01 --layout 0
```

安装独立的 CPU 复核环境后，可以离线重判视频对应的物理记录。以下命令不启动 Kit，无需显卡和模型密钥。

```powershell
py -3.11 -m venv .venv-cpu
$cpu = (Resolve-Path .venv-cpu/Scripts/python.exe).Path
& $cpu -m pip install -r requirements.txt
& $cpu -B -X utf8 tools/check.py --full
```

要启动 Isaac Sim，请按[双环境指南](docs/setup.md)配置 `$gpu`，在确认许可的会话里执行。每次使用新输出目录。以下先编译四张配对工单，再执行闭环并录制 RTX 画面。全量命令见[复现说明](docs/qualification.md)。

```powershell
& $cpu -B -m factorybench.compile --tasks B01 D01 D02 D06 --layout 0 --seed 1000 --out runs/cell
& $gpu -B -u -m factorybench.campaign --cpu-python $cpu --pack runs/cell --out runs/first --tasks B01 D01 D02 D06 --gentle
& $cpu -B -m factorybench.qualify --only-replay runs/first
& $gpu -B -u -m factorybench.film --cpu-python $cpu --pack runs/cell --run runs/first --out runs/film --tasks B01 D01 D02 D06 --fps 12
```

## 工单目录

| 族 | 01 | 02 | 03 | 04 | 05 | 06 |
|---|---|---|---|---|---|---|
| A 工作台 | 邻件拣选 | 双基准靠挡 | 拆垛取底 | 同步解锁 | 长条转向 | 滑盖取料 |
| B 双臂交接 | 空中交接 | 桌面中转 | 反向限区 | 读单定向 | 中心换抓 | 共抬长梁 |
| C 移动物流 | 入库卸车 | 西门发货 | 车内转向 | 称重分流 | 撤车换托 | 悬持移泊 |
| D 双向传送 | 跨窗接驳 | 空盘回送 | 停扫续送 | 到站分流 | 返修逆送 | 堵转隔离 |
| E 仓储货架 | 高位拣出 | 按色入库 | 先进先出 | 跨层换库 | 限高上架 | 整盘带料 |
| F 包装装箱 | 撑盖出库 | 入箱合盖 | 双件分格 | 码垛 | 拆包换件 | 盖板封盒 |
| G 工业装配 | 圆销 | 定向键 | 套环 | 双孔桥板 | 压轨进给 | 装座插芯 |
| H 质检返工 | 测宽 | 差重 | 读码 | 按键回弹 | 凸销补压 | 双端拉伸 |

需要精确工单、每个布局的变化和物体分配时，使用[工单原表](catalog/data/tasks.json)和[物体清单](catalog/data/objects.csv)。[handoff](handoff/README.md) 和 [workshop](workshop/README.md) 各自说明执行、故障和复判。开发边界见[项目约定](PROJECT_CHARTER.md)，来源与许可见[第三方说明](NOTICE.md)。
