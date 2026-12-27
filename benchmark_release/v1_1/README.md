# MuJoCo 1.1　实验索引与复核

[回到主页](../../README.md) · [能力范围](../../docs/coverage.md) · [车间回放](index.html) · [交接时间线](transfer/index.html) · [文件校验清单](manifest.json)

在本地浏览器打开本目录的 `index.html`，或直接查看 [车间复合故障](workshop/compound/cycle.mp4)、[持续卡滞](workshop/jam/cycle.mp4)。请完整保留目录结构。由 MuJoCo 3.3.7 运行，新增实验全程使用脚本或控制带，无新在线模型请求。

| 数据 | 仿真或审计单位 | 证据 |
|---|---|---|
| AUBO 车间，种子 0 | 11 物体 × 4 工况。33 完整往返，11 卡滞停止 | [逐例路径](workshop/summary.json)，麦克风含可重绘运动文件 |
| 相同车间，种子 61 和 83 | 22 个另采样初态。66 完整往返，22 卡滞停止 | [成绩](workshop/holdout/summary.json) · [每行一个完整 JSON 回合](workshop/holdout/evidence.jsonl.gz) |
| AUBO 交接扩展，种子 11 | 76 项脚本通过，1 项真实工单错误被拒。另列 5 条合成示意 | [汇总](transfer/summary.json) · [逐物理步离散证据](transfer/evidence.jsonl.gz) |
| AUBO 铰链活门 | 同一复位状态，1 项开盖协作成功，1 项提前松开被拒 | [实际角度和接触事件](transfer/assist/summary.json) |
| 技能与动作块对照 | 4 对无故障演示，双方各 34,337 步，另含五张渲染对照 | [控制带索引](interfaces/summary.json) |
| 双龙门可达性 | 种子 47，正反向各 11 物体 × 2 工艺，44 项通过。gantry.json 中两项为子集 | [按机体单列](interfaces/gantry_matrix.json) |
| 双龙门分拣 | 同一世界三件。正确、错序、错区各一次，九条物体轨迹 | [顺序和分区判据](interfaces/batch/summary.json) |
| 双龙门滑台 | 49 mm/s 移动取件。跟随成功，冻结坐标抓空 | [受控对照](interfaces/moving/summary.json) |
| 小车导航、传感与建图 | 车间复合轨迹的复用、一次分段 Nav2 规划跟踪、一次 SLAM Toolbox 局部建图 | [先验](mobile/structure.pcd) · [ROS 2](mobile/ros2_humble.json) · [停靠](mobile/nav2_docking.json) · [局部图](mobile/slam/result.json) |

所有条目与 [冻结主批次](../v1/README.md) 分开统计。专门验证错误的对照保留失败判决。没有将物体轨迹、仿真步、规则决策条数或合成示例当作独立任务。

## 在仓库根复核

前两项可单独用 Python 3.11 标准库。后续命令使用根目录 requirements.txt。`audit11` 只检查字节完整性。不同专项的 `--check` 和 `--audit` 会复算过程判定、检查控制带或按命令重放，详细范围见 [车间](../../docs/workshop.md)、[双臂](../../docs/transfer.md)、[接口](../../docs/interfaces.md) 和 [移动](../../docs/mobile.md)。

```sh
python -m benchmark.audit11
python -m benchmark.score --out benchmark_release/v1 --check
python -m benchmark.workshop.suite --out benchmark_release/v1_1/workshop --check
python -m benchmark.workshop.holdout --out benchmark_release/v1_1/workshop/holdout --check
python -m benchmark.transfer.run --audit benchmark_release/v1_1/transfer
python -m benchmark.transfer.assist --audit benchmark_release/v1_1/transfer/assist
python -m benchmark.interfaces --audit benchmark_release/v1_1/interfaces
python -m benchmark.interfaces.batch --audit benchmark_release/v1_1/interfaces/batch
python -m benchmark.interfaces.moving --audit benchmark_release/v1_1/interfaces/moving
python -m unittest discover -s tests
```

基准分组需按任务、工况、机体、策略权限、预算、初态配对。1.1 仅是专项扩展。复核原 1.0 时保留 `benchmark.VERSION` 对应的清单身份。禁止将新实验写回发布目录。
