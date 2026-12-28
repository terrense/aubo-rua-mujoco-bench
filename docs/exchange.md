# 双端证据交换

在仓库根目录用 CPU Python 3.11 运行。交换层仅使用标准库和本地文件。交换命令优先使用显式 `--exchange`，其次使用环境变量 `RFB_EXCHANGE`。均未指定时，`paired_isaac.launch.exchange_root` 在 Windows 优先选择可用 D 盘根目录下的 `RUA-FactoryBench-exchange`，其次选择仓库同级已存在的同名目录，最后回退到本仓 `runs/` 下的同名目录。以 `check-contract` 输出的实际路径为准。

## 本次离线结果

[摘要](../reports/exchange/proof01/summary.json) · [逐例表](../reports/exchange/proof01/differences.csv) · [全列](../reports/exchange/proof01/differences.jsonl)

本端首次本地导出 `dry-proof01` 共 23 行。导出时没有共享合约或 MuJoCo 结果就绪。23 行均标为临时证据，主配对为零。四格全为零表示暂无可比较的样本。不同配置的结果不会并入同一对，也不能用上游过往成绩补空格。

失败示例 `D01-1153871151a3ce0ac226` 的开环策略只尝试启动一次，行程 1.383 mm，没有有效驱动沿。结束时载盘中心 x 约 −0.242 m，策略申报已交付。逐例表保留实际未达标的工艺判项、空启动时刻、申报和最终坐标。该例只能说明本端失效，双端最早分歧仍待一致的事件证据。

## 从新批次导出

按[安装说明](setup.md)设置 CPU 解释器 `$cpu`，将 `$run` 指向已采集并封存的原始批次。若要自定义交换位置，在启动任何计时进程之前，给两端分别设置指向同一共享目录的 `RFB_EXCHANGE`，以便共用 `timing.lock`。

```powershell
# 可选。若两仓位于同一父目录，可取消下一行的注释，显式指定同级共享目录。
# $env:RFB_EXCHANGE = Join-Path (Split-Path -Parent $PWD.Path) 'RUA-FactoryBench-exchange'
& $cpu -B -X utf8 tools/paired.py check-contract
& $cpu -B -X utf8 -m unittest discover -s tests -p 'test_exchange*.py'
$id = 'isaac-' + [guid]::NewGuid().ToString('N')
$grade = "runs/exchange-grade-$id"
& $cpu -B -X utf8 tools/paired.py regrade --run $run --out $grade
$bundle = "runs/exchange-$id"
& $cpu -B -X utf8 tools/paired.py export --rows "$grade/episodes.jsonl" --metadata "$grade/metadata.json" --episode-root "$grade/evidence" --run-id $id --provisional --out $bundle
& $cpu -B -X utf8 tools/paired.py check-result $bundle
& $cpu -B -X utf8 tools/paired.py compare --isaac $bundle --out "runs/exchange-view-$id"
```

`check-contract` 返回 0 表示选中唯一且通过夹具自测的版本，3 表示尚未就绪或版本冲突，2 表示命令或输入错误。`check-result` 复核文件与统计一致性，不重新运行策略或认定物理通过。

明确需要共享时，执行下面的发布命令。它只写 `results/isaac/<run_id>/`，不会发布合约。先在同一文件系统的临时子目录复制原始证据，校验完整性，重命名目录，最后放入 READY。已存在的目录一律拒绝覆盖。失败中断后使用新编号。

```powershell
& $cpu -B -X utf8 tools/paired.py export --rows "$grade/episodes.jsonl" --metadata "$grade/metadata.json" --episode-root "$grade/evidence" --run-id $id --provisional --publish
```

## 对端就绪后的增量合并

无显式 `--mujoco` 时，每次只读扫描 `results/mujoco/*/READY`。要复核指定批次，可用 `--mujoco <目录1> <目录2>`。已有正式配对行只需再次运行 compare，输出选新目录。`--isaac` 可传多个目录。同端同一完整键重复时整次拒绝，不自动保留最好一次。合约锁定使用 `RFB_CONTRACT_SHA256`，未设时仅接受唯一兼容并通过自测的版本。

如果本端尚为临时证据，取得经复核的本地适配器后，可用一条命令同时做合约验证、自测、离线复判和比较。这里 `$adapter` 是与对端纯 Python 判分包对应的本地可信桥接脚本。对端包尚未到达时缺少该绑定，不能声称已经验证共同判分。本仓测试中有独立玩具判据进程，仅验证传输和拒绝边界。

```powershell
& $cpu -B -X utf8 tools/paired.py compare --isaac $bundle --adapter $adapter --rejudge --out ("runs/exchange-merged-" + [guid]::NewGuid().ToString('N'))
```

- 合约只读取 `contracts/<摘要>/READY` 对应的完整包。按相对路径排序的 SHA256SUMS 覆盖除清单自身及根 READY 外的所有文件，目录名等于清单原始字节的 SHA-256。检验单位、时钟、来源、判据及种子版本。重复 JSON 键、非有限值、文件缺失、额外文件、路径别名、链接及跨目录引用均拒绝。摘要不能替代签名或可信执行。
- 适配器为显式指定的本地 Python 文件，不能位于交换目录。执行 `python -I -S -B -X utf8 <adapter>`，标准输入输出各一个 UTF-8 JSON 对象。仅检查 READY 时不执行任何共享代码。适配器获取 `operation, protocol, contract_sha256, contract_dir`，输出相同 `contract_sha256` 及 `results`。操作 `fixtures` 用共享判分器执行包内全部正负例，结果须与 `expected.json` 严格一致，包括布尔类型、首拒、事件顺序和边界 tick。未自测、未知字段绑定或不一致时禁止正式配对。
- 操作 `rejudge` 另传 `result_dir, source_sha256`。适配器只用原始物理和公开交互证据生成标准事件，不能用历史通过标记代替取证。返回来源摘要与逐例 `results` 数组，每项含 `episode_id, status, passed, checks, reasons`。缺行、重复、改变输入身份、超时或设施故障被改判为有效、通过标记与布尔判项矛盾均拒绝。保留 `original_judgment`、原始 SHA 和适配器 SHA。发现缺少不可重建的量应返回 `insufficient_evidence`。原目录不变。脚本是可信本地代码，隔离启动参数不提供恶意代码沙箱。

## 本地交换格式与边界

`rfb-isaac-exchange-1` 是协议到达前的本端封装。尚未核对对端字段时，未知封装记入 `rejected`，显式指定的坏包直接报错。合约变更后不得替换旧摘要或只修改标签。每包保存 run.json、plan.json、episodes.jsonl、episodes/<episode_id>/、SHA256SUMS、READY。逐例目录保留源文件并增写 exchange-row.json。源行提供 raw_sha256 时逐文件复核。

| 类别 | 内容 |
|---|---|
| 版本与单位 | `protocol=rfb-paired-v1`，正式行需 `contract_sha256`。临时行必须为空值。m、kg、s、rad、N、WXYZ，物理步 2 ms |
| 身份 | `episode_id, task, layout, seed, variant, fault_schedule_id, replicate, group_id, case_id`。布局、种子及重复号均为非负整数 |
| 配置 | `policy_hash, permissions, clock, budget, spec_sha256, implementation_sha256` 必填。附提示、策略参数、控制器和几何摘要、工位和初始状态。目标规格与策略配置必须一致，实施差异另列 |
| 有效性 | `valid` 需要布尔 passed，策略 `timeout` 记 false。未跑 `unrun`、设施故障 `infra_invalid`、证据不足 `insufficient_evidence` 记空值，不计失败 |

全外连接先按相同协议、合约、基础条件、故障、重复号、策略、权限、预算、时钟、目标规格核对，再比较分支、组、提示和策略参数。每个不匹配的源行单独保留。配对差异标注控制器、几何与物理实现，记录可比较事件流的首处差别。缺乏事件时显示需补的观测。报告不推定差异来自求解器。

`summary.json` 分组列出计划、已跑、有效、超时、设施故障、未跑、证据不足和临时数量。有效分母含策略超时。四格只计匹配的有效行。每个任务与策略配置下，至少 10 个独立场景组时以 group_id 整组重采样 2,000 次，给出 Isaac 减 MuJoCo 通过率差的描述性百分位区间。组数更少只提供逐例诊断。此规则不构成统计功效保证。另见[018 物理迁移诊断](mic-transfer.md)。
