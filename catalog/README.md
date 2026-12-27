# 第三阶段工单与初态配对目录

本目录收录 RUA-FactoryBench 1.0 的 MuJoCo 开发集规范，固定上游提交 `15fba868c0e4b7fa2c0e06efd31204012a0e62e4`。**本目录计入的 Isaac 实测为 0。** 每个初态的 `isaac_status` 均为 `unvalidated`。旧版空中交接和车间输送另作工程样板。即便场景同名，也不将其折算为第三阶段复现。

| 已核对的上游范围 | 数量 |
|---|---:|
| 场景族 / 工单 | 8 / 48 |
| 单臂 / 双臂 / 含移动小车的工单 | 27 / 21 / 9 |
| 工单与布局组合 | 240 |
| 逐例配对键及初态 | 2,400 |
| 有目录物体的工单 / 初态 | 34 / 1,700 |
| 有两条直接举升见证的物体类别 | 100 |

每项工单有 5 个布局，每布局 10 个初态。小车属性与臂数交叉。目录物体中 16 件沿用源尺寸，84 件经等比缩小。另有 14 项工单使用专用几何。资产字段为空可代表专用零件，不能据此判定工位为空。物体出现在工位中也不能据此计作已举升。

## 快速查询

在仓库根目录运行，Python 3.11 标准库即可。命令返回 UTF-8 JSON，失败返回非零退出码。查询和复核均不启动仿真、不加载策略、不连接外部服务。

```console
python -m catalog tasks --task B01
python -m catalog list --task B01 --layout L0
python -m catalog list --seed 1000 --asset 018_microphone
python -m catalog resolve B01 0 1000
python -m catalog objects --asset 018_microphone
python -m catalog audit
python -B -m unittest -v catalog.test_catalog
```

省略 `tasks`、`objects` 或 `list` 的筛选参数可查看全表。布局接受 `0` 到 `4` 或 `L0` 到 `L4`。布局 L 的种子从 `1000 + 10 × L` 到 `1009 + 10 × L`。种子跨工单重复，唯一键为工单、布局、种子三元组。例如 `B01/L0-1000` 和 `B02/L0-1000` 属于不同工单。填入 `B01 1 1000` 会被拒绝，目录不会替换成相近初态。

```python
from catalog import audit, cases, objects, resolve, tasks

assert audit()["cases"] == 2400
assert len(cases(task="B01", layout=0)) == 10
job = resolve("B01", 0, 1000)
assert job["case_id"] == "B01/L0-1000"
assert job["initial"]["xy_mm"] == [-472.43, -36.1]
assert job["initial"]["yaw_deg"] == 8.868
assert job["t0"] == 0.002
```

## 用于迁移的字段

| 文件 | 上游来源与使用边界 |
|---|---|
| [tasks.json](data/tasks.json) | 第三阶段同名文件原始字节。保留工单标题、目标、臂型、小车属性、场景族、5 组布局和资产集合。原表的 passed 来自上游。查询工单时省略该字段 |
| [objects.csv](data/objects.csv) | 第三阶段同名文件原始字节。保留物体 ID、缩放、三轴尺寸 mm、接触截面 mm、质量 g、举升量 mm、两次任务键与分配计数。未包含网格或实物参数标定 |
| [cases.csv](data/cases.csv) | 第三阶段同名文件原始字节。每个配对键对应资产、原始记录摘要和轨迹摘要。通过状态、耗时、帧数与负例判据属于 MuJoCo 规则专家开发记录 |
| [starts.jsonl](data/starts.jsonl) | 逐条解压上游第三阶段记录，取 code、layout、seed、initial、start_qpos、t0 六个字段。每条以 UTF-8 JSON 排序键、无额外空格、末尾 LF 写入，次序与 cases.csv 一致。无末态、专家动作或评分证据 |

`resolve` 通过配对键合并工单、对应 `layout_spec`、逐例资产、初态和摘要。上游 `initial` 的单位随字段而变，例如 B01 使用 mm 与 deg，工位基座位置使用 m。必须保留原字段和单位，不能假定所有场景共用一个坐标系。`start_qpos` 是上游首个记录时刻的 MuJoCo 广义位置，按原程序保留至 8 位小数。其长度随工艺与物体变化，向量可能同时包含机械臂、夹爪、工件和机构。`t0` 是首个记录的秒数，部分工单已经过短时沉降。只用随机种子或把整个向量写入 Isaac 关节都无法实现配对复现。

场景实现需逐工单核对关节名称、刚体参考点、单位、四元数顺序、沉降时间、碰撞几何及公开观测。库内没有完整引擎状态、传感器校准、控制带或模型初始隐状态。工单配对成功只证明目录能定位上游初态。建议在独立运行清单记录配对键、上游记录摘要、Isaac 资产与构建版本、实测初态偏差和验收证据，分开统计实现缺项、初始化失败、物理失败和交付成功。**解析结果仅供评测主机使用**，不得把完整初态、任务真值、上游成绩或种子直接发给被测策略。公开开发初态不能再宣称未见盲测。

## 复核范围

默认 `audit` 从磁盘重读四个文件，核对[固定 SHA-256](index.py)、上游类型还原后的全表摘要、三元组完整性、布局去重、每个布局下初态与广义位置去重、资产分配总数和两条直接举升索引。两条索引分别取自 A01/H02 与 A06/H01，均回连到同一资产的单件案例。静态目录检查不会重新积分或重判接触。

如有授权的完整上游第三阶段发布目录，可额外运行下列命令。PowerShell 变量 `STAGE3_RELEASE` 应指向含三张原表及 `records` 的目录。Git 暂存区检查只在版本库中使用。

```powershell
python -m catalog audit --source $env:STAGE3_RELEASE
python -m catalog audit --git-index
```

`--source` 核对三份原始文件字节和 2,400 份记录集合，按上游规范对解压后的完整 JSON 排序键并求摘要，逐条回连 cases.csv，再比对布局、资产、轨迹摘要与六个初态字段。首次提取时已通过此检查。默认检查返回的 `upstream_records_checked=0` 表示该次未读独立原档。`--git-index` 逐一比较四份数据与暂存区字节，用于发现换行转换或损坏。摘要能验证与固定副本的一致性，提交来源和保管链仍需独立确认。
