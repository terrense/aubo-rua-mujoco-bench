# 同一张工单，两台仿真器从哪一步开始不同

[十个交接起点](../reports/paired/b01-peer-review.json) · [Isaac 原始接触核查](../reports/paired/b01-contact-check.json) · [传送带时间轴与配对清单](../reports/paired/peer-snapshot.json)

**B01 的首个可见差异出现在抓取之前。** 十个起点都先在麦克风与料筐的支撑信号上分开。D01 的公开记录则在首次观测和发车指令时就已不同。这两项比较都不计入跨引擎成绩。

## B01 · 接触、共持和稳放

比较 MuJoCo 第三阶段原始规则轨迹和 Isaac 开发集专家轨迹。核实同一物体、布局、种子和初态定义，5 个布局各 2 个起点。对两端记录的十列信号做逐步判定，未读取原判定的通过标记。以 500 Hz 计时，编号从零开始，接触位于步初。达标时间取达到连续长度后的右边界。

| 事件 | MuJoCo，L0/1000 | Isaac，L0/1000 | 十个起点的时差，Isaac 减 MuJoCo |
|---|---:|---:|---:|
| 料筐首次支撑 | 7 | 4 | −6 ms |
| i10H 空中独持满 100 ms | 1,369 | 1,370 | 0 至 +2 ms |
| 空中共持满 80 ms | 4,353 | 4,350 | −6 至 −2 ms |
| i5H 空中独持满 100 ms | 4,623 | 4,621 | −4 至 0 ms |
| B 台释放后连续稳定满 500 ms | 7,896 | 7,855 | −96 至 −62 ms |

两端各十条记录都满足直接交接的连续保持和禁项检查。最长连续共持分别为 256–258 步和 259–260 步。时差没有通过平移首帧或填补中断来消除。最后一行是连续稳定达标的时间差，不能解释为纯落地滚动时间。

Isaac 侧另从封存的物理数组、工位定义和双臂指垫几何重建 90,129 步，核对 901,290 个值，均与归档信号一致。十次首接触均在第 4 步，法向力竖直分量绝对值之和为 2.878–2.891 N。该量只描述接触瞬间。MuJoCo 侧提供信号游程编码，没有相应的逐接触记录。两端控制器和接触提取方式可能不同，现有证据无法把 6 ms 的差异归因给特定求解器。

## D01 · 决策的起点已经不同

使用 [MuJoCo 独立试点](https://github.com/terrense/aubo-rua-mujoco-bench/blob/fb62884ec3b365946e3bff3488eea254a16d69b0/docs/paired-trace.html)和 Isaac 公开反馈规则，均为 L0/1000、暂停决策时钟。以下为各自的本地 tick。前五行描述正常启动过程，末行是首次按空的另一条工况。动作列用提交时刻，驱动列为真实状态沿。

| 事件 | MuJoCo | Isaac |
|---|---:|---:|
| 首次观测并发车 | 0 | 80 |
| 请求取件 | 5,475 | 7,775 |
| 请求装盘 | 7,657 | 9,956 |
| 请求按启动 | 10,205 | 12,501 |
| 驱动开启 | 11,077 | 13,373 |
| 首按未启动后的再次请求 | 11,381 | 13,676 |

从发车请求到取件请求，相差 2,220 步即 4.44 s。从正常按启动请求到驱动开启，两端各用 872 步。仅看终局或绝对步号会把早期的调度差带入后续动作。故障位置、技能与传感器定义仍需对齐，无法据此定位传送带的首个物理分歧。

## 哪些资料能用于正式配对

[MuJoCo 快照](https://github.com/terrense/aubo-rua-mujoco-bench/tree/fb62884ec3b365946e3bff3488eea254a16d69b0)中的结果表有 440 条记录。另有独立试点 12 条，未并入该表。与本轮结束时 Isaac 的 493 条开发记录按工单、布局和种子匹配，有 50 个共同起点。公开表缺少 11 个配对字段，包括契约、故障日程、策略、权限和提示摘要。B01 的时间上限分别为 18,000 步和 30,000 步。两端均使用 2 ms 也不足以保证条件一致。

检查时本地交换区未收到可验证的共享契约或 MuJoCo READY 包。正式配对为 0，保留全部未配项。A04、H06 和 D03 的旧源归档缺完整的逐步信号，无法从累计时长还原连续区间。公开源码和表格可用于核查设计，不能用来补造缺失的正式结果。

## 复核方法

[归档信号复判](../tools/b01_peer_review.py)读取原始 Stage 3 记录及 Isaac 两批封存的开发归档。[接触交叉检查](../tools/b01_contact_check.py)从物理证据重建再逐列核对。[公开数据核查](../tools/peer_snapshot.py)只读取固定提交的 Git 对象，不运行外部代码。仓库发布精简复判表和摘要，完整运行目录需由相应采集端提供。输出应使用空闲路径。

```bash
python -B tools/b01_peer_review.py --records "$STAGE3/records" --runs runs/paired-proof-1008 runs/paired-p1-1048 --output runs/b01-recheck.json
python -B tools/b01_contact_check.py --runs runs/paired-proof-1008 runs/paired-p1-1048 --output runs/contact-recheck.json
python -B tools/peer_snapshot.py --peer "$MUJOCO_REPO" --join runs/nat8-join --views runs/rf-proof runs/rf-expanded-v4 --out runs/peer-recheck.json
```

详见[结果包和复判要求](exchange.md)及[同卡实时性测试](native-linux.md)。
