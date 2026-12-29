# 合并路径与复验

源前缀 M = bf92ee495e1fc8ef8c648b1c599b1abe1a0e1c67，I = d9903ac6ac29cf801b576f66e721586263739600。I 的完整原路径均在 legacy/isaac-import 下。原始清单见本地 Recovery/*-inventory.tsv。

|源|当前调用者与用途|验证|
|---|---|---|
|M benchmark_release/stage3，I catalog|benchmark.catalog 复用 M 三张表与 I starts 投影，构建器专用 resolve。对外仅任务摘要|python -m benchmark catalog|
|M benchmark/stage3、llm/sim/aubo|benchmark.adapters.mujoco、Isaac CPU 场景编译、共用 aubo.profile|smoke 与 oracle|
|I factorybench/compile、dynamics、usd、contact、line、microphone、passive、campaign|benchmark.adapters.isaac，由同一入口调用，移除旧 reference 和 expert|smoke --backend isaac|
|I factorybench/reference、expert、vendor/stage3|仅在原 cwd 独立进程复现 15fba868c0e4b7fa2c0e06efd31204012a0e62e4，禁止从新入口加载|在导入子目录 python -B -m factorybench.qualify --replay --decode|
|I catalog、evidence、qualification、calibration、workshop、examples、handoff、reports、NOTICE.md|历史归档和授权，禁止混入策略|导入子目录 python -B tools/check.py --full|
|I paired_isaac/public、channel、exchange、tools/paired.py 与 M tools/paired.py|原路径分开保留，历史兼容，双机 ACK 停用|git ls-tree -r HEAD legacy/isaac-import|
|M benchmark/pairing/shared/wire.py|唯一 rfb-paired-v1 字段、单位与配对键，诊断不发布为官方工单成绩|test_paired_protocol.py|
|M llm/upstream、benchmark/pairing/rua_policy.py|vendor 冻结在历史，客户端改为校验外部 Core。原版用 M 独立检出复跑|test_paired_transport.py|
|I 本地 cloud_review、tools/autodl、tests、readiness|仅本地保全，未启动远程作业|Recovery/isaac-delta.json|
|两端的俯视 RGB 与相机标定|benchmark/adapters/{mujoco,isaac}/overhead.py 采集，runner/rgb.py 仅转发像素与标定，唯一视觉测量在 Core 的 manipulation/plane_rgb.py|test_unified_optics.py、test_unified_isaac_optics.py、verifiers.rgb_audit|
|M llm/sim/oldcell.py 公开机械臂逆解|benchmark/adapters/aubo_ik.py 和 arm.py 按已测轮廓编译统一驱动，原有 expert 只保留在历史或 oracle 诊断中|test_unified_arm.py|
|Core agent/loop.py、agent/policies.py|runner/baseline.py 复用 ClosedLoop、HostedModelPolicy 和受限传输。本机固定工具不加载外部策略代码|test_unified_baseline.py、verifiers.guard_tests|
