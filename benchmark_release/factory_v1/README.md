# Factory　工业工位与决策时延

[返回仓库](../../README.md) · [案例浏览器](../../docs/factory/explorer.html) · [30 份验收定义](tasks.json) · [规模与环境](summary.json) · [文件指纹](SHA256SUMS.json) · [实测时钟](timing/report.json)

这是 MuJoCo 1.2 的独立任务集。它评估给定有限技能和结构化传感器后，决策器能否读工单、正确排序、选择分支并满足物理验收条件。1.1 的 AUBO 双臂车间、持续卡滞和旧版故障轨迹保持原样，不计入以下分母。

| 任务族 | 工位数 | 每工位案例 | 训练 | 验证 | 测试 | 划分依据 |
|---|---:|---:|---:|---:|---:|---|
| A · 双龙门转运 | 10 | 100 | 600 | 200 | 200 | 100 种缩比载荷按上游类别固定分组 |
| L · [产线与移动物流](../../docs/line10.md) | 10 | 10 | 60 | 20 | 20 | 专用载具、机械参数、初态和工单 |
| M · [机械工艺](../../docs/machine10.md) | 10 | 10 | 60 | 20 | 20 | 专用工装、初态与机构参数 |
| **合计** | **30** | | **720** | **240** | **240** | **1,200 个不同物理初态** |

**怎样读 4,800**　1,200 个布局各有四种时间设置。正式测试每个模型应提交 240 × 4 = **960** 个回合。没有把物体重复套在检重机、机械锁等专用工位上。每组工位都出现在三个子集，测试解释为同任务下的新载荷或新参数。这里没有测试未见任务、未见工厂、实机迁移或图像泛化。

## 先跑一条

在仓库根使用 Python 3.11 和 [锁定依赖](../../requirements.txt)。Windows 示例将依赖、缓存和新结果都留在 D 盘。已有环境可以直接从第二段运行。

```powershell
New-Item -ItemType Directory -Force D:\BenchRuns\tmp | Out-Null
$env:TEMP = 'D:\BenchRuns\tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = 'D:\BenchRuns\pip'
py -3.11 -m venv D:\BenchRuns\venv
D:\BenchRuns\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```powershell
python -B -m benchmark.factory.release
python -B -m benchmark.factory.release --replay A01-018_microphone-2027
python -B -m benchmark.factory.run --case A01-018_microphone-2027 --tier offline --out D:\BenchRuns\mic01
python -B -m benchmark.factory.run --case M02-fixture-0097 --tier realtime --delay-ms 6000 --out D:\BenchRuns\drawer01
python -B -m benchmark.factory.suite --split test
```

最后一条只打印计划。单回合输出目录必须全新，`trial.json` 中 `decisions[].view` 是决策器可读内容，`actions` 是执行回执，`grade` 是裁判私有过程证据，`metrics` 是最终成绩。`ledger.sqlite` 是 RUA 调用台账。当前默认策略为本地规则，以上均不接触实机或在线模型。浏览器需下载或克隆后用新版 Edge / Chrome 本地打开。可直接定位 `explorer.html#M08-fixture-0139/3`。

## 工位是怎样区分的

每个任务有独立的可执行工序和验收条件。换颜色、换载荷、换时间档都不增加任务数。点击画册放大。A 组通过两套四自由度直角坐标机构控制带磁性工装的托盒，工具与对应端片发生接触后才能激活约束。每个载荷由独立缩比网格和协议质量构成，与托盒刚接。[100 类图谱、来源、几何和质量](../../docs/assets100.md) 给出详细口径。

| 编号 | 工艺 | 防止走捷径的关键条件 |
|---|---|---|
| A01 | 跨沟空中换手 | 西端单持起升，沟上方连续共持至少 80 ms，东端独持后落稳 |
| A02 | 转台换向上料 | 卸到实体转台，撤手，由摩擦带动货物转 90°，检查最终方向 |
| A03 | 双端同步越梁 | 超过起升高度后两端都要吸合，越梁全程监控倾斜与接触 |
| A04 | 托盘叠码 | 底座自由运动，定位、接触和叠高同时达标 |
| A05 | 拆垛取底件 | 独立上盖先落在缓存位，禁止整叠抬走 |
| A06 | 低顶料架抽取 | 离开架口后才可举升，碰顶锁存 |
| A07 | 双面读码分流 | 两个反向驻留姿态均有效后才显示去向，按码投送 |
| A08 | 双工位换箱 | 用唯一缓存位交换两盒，检查两物末态和过程碰撞 |
| A09 | 无夹持靠尺齐边 | 推头接触、靠尺接触、退开，终局仍需离开 |
| A10 | 包装落冲检测 | 自由落段、着垫前速度、冲击和稳定性都要成立 |

[![双龙门](../../docs/factory/transfer.jpg)](../../docs/factory/transfer.jpg)

[![产线](../../docs/factory/line.jpg)](../../docs/factory/line.jpg)

[![机械工装](../../docs/factory/machine.jpg)](../../docs/factory/machine.jpg)

## 可解性与裁判

1. **冻结布局**　用类别 ID 的加盐 SHA-256 排序确定 60 / 20 / 20 的载荷划分，相同类别在所有 A 工位保持同一划分。L、M 采用相同的一组预先指定种子按 6 / 2 / 2 分组。生成器在 [core.py](../../benchmark/factory/core.py)。物理指纹来自几何、质量、网格、初态等物理数组，排除名称和种子。指纹用于查重复，不替代完整重放。
2. **生成见证**　对每个初态，规则参考根据公开观测选择技能。500 Hz MuJoCo 逐步积分，判分器读取接触、关节状态、位姿、驻留及事件顺序。未完成合法工序或发生被禁止的状态时，到达终点仍可失败。参考解只证明存在可行路径，任意合法替代路径都可得分。
3. **从零复核**　新建仿真，只重放动作与等待步数，不写回中间姿态，不再次调用参考策略。逐回合比对观测、回执、终态、裁判和控制量、等式约束开关、位置与速度的逐步摘要。最后以立即结束作为同初态负例。归档含 8,510 次技能、1,200 次结束和 4,924,840 个参考物理步。另有工序级反例测试，见 [A](../../tests/test_transfer10.py)、[L](../../tests/test_line10.py)、[M](../../tests/test_machine10.py)。
4. **分离答案**　[训练](train.jsonl)、[验证](dev.jsonl)、[测试](test.jsonl) 只列案例与评分元信息。[训练参考](witness/train.jsonl.gz)、[验证参考](witness/dev.jsonl.gz)、[测试参考](witness/test.jsonl.gz) 供评估方复核。参考动作、事件时间、判分器状态不会进入模型输入。仓库和浏览器包含测试答案，当前采用程序隔离，不是保密榜单。外部评测要把策略运行于隔离进程或服务，只转发公开载荷。训练时仅选 train，裁掉私有字段，dev 做调参，test 留给预先固定的策略。

```powershell
python -B -m benchmark.factory.release --replay all --jobs 4
python -B -m unittest discover -s tests
python -B -m benchmark.factory.build --jobs 4 --out D:\BenchRuns\ref01
python -B -m benchmark.factory.release --root D:\BenchRuns\candidate01 --pack D:\BenchRuns\ref01
```

失败候选写入独立文件，打包拒收不完整集合。严格重放以 [summary.json](summary.json) 的数值环境为准。跨平台浮点差异要定位首处分歧，不得把不匹配的证据计成严格复现。

## 四档时钟与策略入口

时间倍率借鉴 [RUABench Evaluation](https://ruabench.github.io/docs/evaluation-protocol.html)。本任务集单独定义 40 秒仿真预算、32 次决策（含 finish）、结构化传感器和技能粒度，不与其官方榜单换算。

| 档位 | 推理时经过 1 秒墙钟，仿真推进 | 墙钟预算 | 60 ms 参考试验 | 平均 AT |
|---|---:|---:|---:|---:|
| offline | 暂停 | 按技能消耗仿真时间 | 30 / 30 | 不定义 |
| low | 0.125 s | 320 s | 30 / 30 | 90.92 |
| medium | 0.25 s | 160 s | 30 / 30 | 90.82 |
| realtime | 1 s | 40 s | 30 / 30 | 90.02 |

只有每项首个 dev 初态做了这组实时时钟验收，共 120 回合。策略是原仓库的 [RUA ClosedLoop](../../llm/upstream/agent_harness/agent/loop.py) 配合本地参考控制器，每轮额外休眠 60 ms。每档 30 个有效回合，零基础设施无效。睡眠值不等于实测总决策耗时，调度和台账也耗时。这是运行器检查，不构成 LLM 性能证据。

- [运行器](../../benchmark/factory/run.py) 为每步提供一次冻结的公开快照。决策在线程内执行，时钟使用单调时间，物理线程在等待中继续推进，所有动作都在抵达时的状态执行。墙钟与仿真相差不足一个步长时保留余量。离线决策单次 120 秒超时。
- [时钟](../../benchmark/factory/clock.py) 监测物理落后量。超过 0.25 秒仿真时间并持续 0.25 秒墙钟，或峰值超过 0.25 + 0.25 × 倍率，记作 `infra_invalid`，排除且单列。不自动重试。只有结构化传感器，没有图像流，故图像年龄为空。非法输出、超时和提前声明成功都无法凭声明通过。
- **成功**要求在期限内结束，且独立物理判分通过。`grade.passed` 单列物理结果。`metrics.success` 还需要按时返回 finish。积分事件按参考里程碑集合等权分 80 分，成功另加 20。已达里程碑可保留部分分，即使后来失败。在线 AT 为累计进度曲线在墙钟预算内的平均高度，提前完成后保持最终值。先按任务内的有效案例平均，再对 30 个任务等权平均。整项缺失时不报完整宏平均。记录实际延迟与无效数，比较模型时固定初态、服务区、提示、解码参数和策略版本。

### 同样的规则会被时间拖垮吗

[独立压力试验](timing/pressure.jsonl.gz) 中的 M02 锁销抽屉，6 个动作加 1 次结束，每次决策额外等待 6 秒。四个回合的机械验收均通过。实时档的结束声明来迟，这是报告超时。另一个 A08 则在操作还没做完时超时。不要把两种错误归为同一类。

| 工位与等待 | 时钟 | 完成的技能 | 实测墙钟 s | 物理验收 | 按时通过 | 得分 | AT |
|---|---|---:|---:|---|---|---:|---:|
| M02 · 6 s | offline | 6 | 42.42 | 是 | 是 | 100 | — |
| M02 · 6 s | low | 6 | 71.06 | 是 | 是 | 100 | 87.23 |
| M02 · 6 s | medium | 6 | 56.61 | 是 | 是 | 100 | 79.77 |
| M02 · 6 s | realtime | 6 | 40.00 | 是 | 否 | 80 | 37.96 |
| A08 · 60 ms | realtime | 15 | 18.13 | 是 | 是 | 100 | 68.63 |
| A08 · 1.7 s | realtime | 14 | 40.01 | 否 | 否 | 53.33 | 26.03 |

A08 快速组取自前述 120 回合，未重复计数。以 `A08-017_calculator-2060` 和 `M02-fixture-0097` 为案例 ID 可复跑。墙钟耗时随主机负载波动。此次为开发机多进程验收。正式模型对比建议单并发或固定隔离资源。很多工位停稳后可等待，延时在这些工位主要影响预算与 AT。动态按停另看 [1.1 车间的时间窗口](../../docs/latency_study.md)。

```powershell
python -B -m benchmark.factory.timing_audit --jobs 4 --out D:\BenchRuns\clock01
python -B -m benchmark.factory.suite --archive-timing D:\BenchRuns\clock01 --out D:\BenchRuns\report01
python -B -m benchmark.factory.run --case A08-017_calculator-2060 --tier realtime --delay-ms 1700 --out D:\BenchRuns\swap01
```

[120 条实测原始日志](timing/trials.jsonl.gz) 压缩前每行一回合。`thinking_ticks` 为技能调用之外实际执行的物理步，包含推理和调度。档位并没有改变物体或增加案例。

## 接外部策略

在自己的模块中提供不带参数的策略工厂，每回合会创建一个实例。下例只演示返回格式，会立即结束并判失败。工厂仅接收公开输入，不能导入本地裁判或访问答案。接入远端时只向服务端发送传入的快照，在客户端设置请求超时，不要把密钥、原始错误栈或鉴权信息写入日志。

```python
# mypolicy.py
def create():
    def decide(view):
        # view["instruction"], view["skills"], view["obs"], view["history"]
        # 合法技能的返回格式为 {"action": "latch_left", "reason": "公开可见的简短依据"}
        return {"action": "finish", "claimed_success": False}
    return decide
```

```powershell
python -B -m benchmark.factory.suite --split dev --tasks A01 M02 L03 --first --tiers offline --policy mypolicy:create --execute --out D:\BenchRuns\interface01
```

去掉 `--execute` 可只核对规模。外部策略应在独立目录生成结果，禁止凭已有参考覆盖失败响应。运行前固定测试协议，首次运行后保留原始错误和预算。当前没有阿里云对照、训练后 VLA 评测、裸物抓取验证或跨机构迁移结论。使用固定技能简化了底层控制，不能据此声称全流程操作泛化。下一轮建议增加未见工序与持续动态故障，独立封存新种子，做多模型配对重复、盲审反例和分层置信区间。
