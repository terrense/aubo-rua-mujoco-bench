# RUA-FactoryBench · Isaac Sim

面向工业协作、故障恢复与实时决策研究的仿真基准。**v0.2.0 是 Isaac Sim 路线的开发版**，与 [MuJoCo 第三阶段](https://github.com/terrense/aubo-rua-mujoco-bench/tree/15fba868c0e4b7fa2c0e06efd31204012a0e62e4) 共享工单编号、布局、物体和初态。这一版先验证复位和过程证据，尚未开放策略排名。

[查看 48 项工单](catalog/README.md) · [离线浏览器](viewer/index.html) · [复现步骤](docs/setup.md) · [验收协议](docs/protocol.md) · [实机标定表](calibration/README.md) · [实验日志](EXPERIMENT_LOG.md)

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
| 第三阶段端到端验收 | **尚无通过资格的工单** | 尚待逐项接入 PhysX 过程取证、参考执行器和反例。未跑模型 |

特别注意 B01 麦克风。L0 静置时，加入原仓台面滚阻近似后，最大位移从 17.17 mm 降至 6.26 mm，最大姿态变化仍有 14.95°，MuJoCo 对照为 2.01°。详见[失配记录](EXPERIMENT_LOG.md)。当前优先解决物理一致性，保留所有失败记录。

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

要启动 Isaac Sim，请按[双环境指南](docs/setup.md)配置 `$gpu`，在确认许可的会话里执行。每次使用新输出目录。第一组命令生成一座对应第三阶段的工位并导出 USD，后两条分别运行两套完整流程。

```powershell
& $cpu -B -m factorybench.compile --tasks B01 --layout 0 --seed 1000 --out runs/b01
& $gpu -B -m factorybench.reset --pack runs/b01 --out runs/b01-gpu --usd
& $gpu -B handoff/run.py --out runs/mic --fault nominal
& $gpu -B workshop/run.py --cpu-python $cpu --out runs/belt --condition clean --render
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
