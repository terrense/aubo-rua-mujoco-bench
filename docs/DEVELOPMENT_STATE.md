# RUA-FactoryBench 开发状态

2026-12-29 · 单机双引擎 · 所有结果为离线开发诊断。远程榜单提交 0，付费调用 0，实物动作 0。

## 迁移验收快照

- 主仓 terrense/aubo-rua-mujoco-bench，持续开发使用 main。迁移分支 migration/unified-factorybench 的实测代码为 12a384fe901e045efb57413fbcc9cc63d04b68a7。之后的状态提交只更新文档与实测记录。工作树实际 HEAD 用 `git rev-parse HEAD` 读取。
- terrense/ros2-multimodal-robot-collab 的 integration/factorybench-system1 为唯一 Core。当前 pin 为 2bdfbccb05cbcedf91c0013d73ef342a074c37f8，RUA_CORE_LOCK.json 的 SHA-256 为 1bf76fc1e1e9b7b2e864daba50569ec2215d73afe6556d9ee6d5330fce274aac。用 `contract-v1`、SI、xyzw，共用 AUBO 关节顺序和标定。Uni 为有出处的跟踪器移植。ORA 没有验证过的 AUBO 注册与碰撞模型，未启用。详见 Core 的 docs/SYSTEM1_SOURCES.md。
- 从 bf92ee4 通过 92e017c 导入 d9903ac 完整历史，原树位于 legacy/isaac-import。原 MuJoCo 电脑确认无增量。Isaac 14 个本地增量和另一 Core 分支 30 项冲突中改动已备份在交付包 Recovery，均未混入主线。本地验收阶段未修改原工作树。迁移发布目标仅为 MuJoCo 仓 main，旧 Isaac 仓保留原状，后续开发统一在本仓进行。[审计](MIGRATION_AUDIT.md) 和 [逐项映射](CONSOLIDATION_MAP.md) 记录具体去向。
- 运行时走 benchmark 的 catalog、runner、adapters、verifiers。独立 CPython 3.11.15 环境分别使用 MuJoCo 3.3.7 和 Isaac Sim 5.1.0.0 / Isaac Lab 2.3.0，Kit 使用 RTX 5070 的 PhysX GPU。视觉子进程使用 Core 的 NumPy 1.26.4、OpenCV 4.10。按 [README](../README.md) 设置 RUA_CORE_ROOT、RFB_ISAAC_PYTHON 和可选的 RFB_VISION_PYTHON。Kit 适配器要求在用户已接受许可的仿真子进程中提供 OMNI_KIT_ACCEPT_EULA 确认，不持久化。

## 实测

|门禁|状态|证据与范围|
|---|---|---|
|M0|PASS|2/2 来源分支完整，1661 个原文件，2400 条历史规则资格及 136 份 Isaac 回放与视频。旧 Isaac 48/48 与独立 39/1/8 分列|
|M1|PASS|两解释器各 8/8 共用契约。CPU 统一测试 25/25 含这 8 项。Core 215 项通过，缺少 rclpy 跳过 1 项|
|M2|PASS|B01 4/4，双端各 1 次有界动作及 1 次零步拒绝。独立克隆复验，包括 A01 物理初测|
|M3|PASS|A01 开发 6/6。每端固定 30 局。原始 MuJoCo 25/30、Isaac 24/30，修复回归为 30/30、28/30|
|M4|PASS|A01 同一 RGB 配置，mujoco 3/3，isaac 3/3，共 6/6 局已评|
|M5|PASS|6/6 通过，计划 6。本地单动作开发基线，1000 同时为首轮验证。mujoco 1000 通过, 1001 通过, 1002 通过。isaac 1000 通过, 1001 通过, 1002 通过。|

M3 预注册于 b492b55。首个失败均为 1013 搬运。修正夹持偏移、倾斜物件底部和指垫间隙，140 步复位、2926 步控制、2 ms 步长与裁判保持一致。独立复判结果为双方通过 28 组，仅 MuJoCo 通过 2 组，无无效、缺失或碰撞。Isaac 1027、1029 在离桌后下一帧回触，按 lift 失败保留。回归已经看过失败案例，不作盲测。

M4 首次在 Isaac 1000 的 RTX 资源释放阶段出错，未派发，保留日志。按路径释放后，cb3fb0d 的 6 局独立复判为双端各 1/3。1001、1002 因遮挡后长轴估计使腕部超速，均零步拒绝。接着加入至少半圆的轮廓拟合和短宽工件的备选夹持轴，不更改速度、预算和判定标准。只使用相同的单幅俯视 RGB、标定和关节读数。MuJoCo 从实测状态重渲染，Isaac 使用 RTX。真值仅供事后评分。未声明持物，假持物率无分母。

96869fd 的同组回归两端各 2/3，1002 物体可抓起并全程持稳，终局偏差分别为 20.99 和 19.84 mm，超过 13 mm。5862411 保持同一相机，按可见前景条估计遮挡区间，取中心的区间中点。三次修复及原始失败分列留档。

|引擎|初态|结论|首帧定位误差 mm|终局偏差 mm|搬运双指接触|视觉耗时 s|进程耗时 s|
|---|---|---|---:|---:|---:|---:|---:|
|mujoco|1000|通过|0.59|1.00|100.0%|0.97|7.11|
|mujoco|1001|通过|4.96|5.71|100.0%|0.88|7.02|
|mujoco|1002|通过|8.58|9.34|100.0%|0.97|7.03|
|isaac|1000|通过|1.38|1.20|100.0%|0.97|80.66|
|isaac|1001|通过|5.59|5.27|100.0%|1.83|61.28|
|isaac|1002|通过|7.63|7.54|100.0%|1.62|61.98|

未派发时没有轨迹，误差留空。用独立裁判核对 SHA256SUMS、同一配对键、请求、像素、动作、双指接触及 16 轴停止速度。结果记录于交付包 Evidence/rgb-audit-v4.log。阶段指标及命令见 [MIGRATION_STATUS.json](../MIGRATION_STATUS.json)，路径相对交付包，脱敏占位符对应原始同名 JSON 的 cwd 和 cmd。

历史 MuJoCo B01、D01 的严格回放为 0/2，物理判据 2/2。旧配对测试 46/47，H02/0/1006 严格轨迹哈希不一致。保留失败，不改原基准。现有 D01 隔离器要求的 Ubuntu 24.04 和系统 Python 3.12 未就绪，不能运行任意外部策略。A01 只允许固定代码在 Ubuntu 22.04 的独立 CPU 进程加载锁定的本地 Qwen2.5-3B-Instruct。仅发送从图像计算的公开几何，不接受代码或自由工具调用。ClosedLoop 只允许 pick_place 或拒绝，评分在运行结束后独立进行。这项开发测量不能说明模型具备多步规划、故障恢复或跨工单泛化能力。

M5 的 48625e3 首测中，两个后端都拒绝了请求并保持在复位后第 140 步。651b933 向模型提供已测关节范围、驱动速度与控制步数的预检结果，明确不承诺接触结果。模型文件锁取自 benchmark/runner/local_cpu/qwen.lock.json。固定 CPU 进程用贪心解码，种子 1000，每局一次、输出至多 64 个 token、进程限时 360 秒。相同的 1000 计入开发集，首测与复测分开。独立裁判会复算原始物理轨迹，校验模型输入、Git 源码、回读与两端配对键。六类异常证据的临时副本均被拒绝。

## 复跑和下一步

```powershell
.\.venv\Scripts\python.exe -B -m benchmark smoke --backend mujoco
.\.venv\Scripts\python.exe -B -m benchmark sensor --backend isaac --seed 1001
$paths = Get-ChildItem ..\Evidence\sensor-*-v4 -Directory | Select-Object -ExpandProperty FullName
.\.venv\Scripts\python.exe -B -m benchmark.verifiers.rgb_audit @paths
```

原始 M3 和修复回归分别用 c5f98e7 及 9c799b8 的干净副本，配合同级 Core 75d1edd486a4cac5628b8c160c56a80b2a001d30。恢复两份 bundle 到独立目录后，在相应目录用 `git switch --detach <版本>`。把 docs/REPRODUCE.md 复判命令中两个目录替换成 Evidence/diagnostic-mujoco 和 Evidence/diagnostic-isaac，回归时两者均追加 -retest。新的 Core 锁不能回填旧结果。

## 合并后实验

主仓通过 PR #1 合入两个引擎及源历史。GitHub main 的独立检出通过 28 项 CPU 测试、8 项 Kit 契约测试、目录核验和MuJoCo 和 Isaac Sim 各自的原生 B01、A01 验证。详见[双端对照](dual-engine.md)和[复跑指南](REPRODUCE.md)。

首个跨布局配对在 7eb2326 和 Core 2bdfbcc 上完成。布局 4、初态 1040，双端各一次，2/2 通过独立复判。该初态已消耗，后续同案例仅作回归。[摘要](paired-results/a01-first-pair.json)包含登记、版本和封存哈希。完整本地轨迹与备份不随仓库分发。

已在 e6576a2 完成第三版载荷判断的 A01 双端 60 局回归，MuJoCo 30/30，Isaac Sim 30/30。结果仅适用于真值辅助校准。RGB 与模型路径继续使用各自的观测和动作策略，详见[研究记录](dual-engine.md)。

**下一步**　保留 1040 作为回归样本，独立注册新的成组初态，扩大跨布局 RGB 基线。单独报告进程冷启动与推理耗时，维持控制步数和物理判定。
