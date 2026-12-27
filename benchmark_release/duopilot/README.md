# AUBO 双臂直接抓取试点

[五件物体的双路线合辑](overview.mp4) · [逐件对照页](index.html) · [30 条轨迹摘要](evidence.json) · [源码](../../benchmark/duopilot) · [AUBO 机体来源](../../v2/aubo/SOURCES.md)

![同一麦克风在空中交接和 A 台中转时的不同状态](compare.jpg)

当前主实验由左侧遨博 i10H 和右侧 i5H 协作。小车只作为起点，停在固定位置。双龙门仍在 [Factory 1.2](../factory_v1/README.md) 作为单独的工业设备工位。两者独立统计。现阶段只考察五件物体，未启动百类扩展。

## 先看视频

下载或克隆后本地打开 `index.html`。两条路线各自完整播放，按钮可从两倍速切回原速。合辑四倍速，末段定格分别取自交接和中转的关键时刻。视频用种子 11，每帧按实测物体和两臂关节位置渲染，判分使用未抽帧的全部 500 Hz 记录。

| 物体 | 手递手 | 桌面中转 | i10H / i5H 规划抓位偏移 | 空中共持 | 中转台完全放手稳定时间 |
|---|---|---|---|---:|---:|
| 麦克风 | [播放](018_direct.mp4) | [播放](018_relay.mp4) | −10.4 / +41.1 mm | 516 ms | 6.336 s |
| 锤子 | [播放](020_direct.mp4) | [播放](020_relay.mp4) | −40.9 / +10.2 mm | 522 ms | 6.312 s |
| 遥控器 | [播放](079_direct.mp4) | [播放](079_relay.mp4) | −27.3 / +27.3 mm | 538 ms | 6.336 s |
| 牛奶盒 | [播放](038_direct.mp4) | [播放](038_relay.mp4) | −35.4 / +15.3 mm | 574 ms | 6.230 s |
| 水瓶 | [播放](001_direct.mp4) | [播放](001_relay.mp4) | −12.5 / +43.7 mm | 584 ms | 6.198 s |

抓位偏移只列空中路线。零点是物体包围盒中心，沿水平投影长轴计量。它是指垫中心的规划位置，力传感来自实际碰撞。中转路线在 A 台重新测位，两手可以先后使用同一抓区。

## 抓点、交接位置和验收

1. [工位](../../benchmark/duopilot/station.py) 复用厂商六关节 URDF 与连杆网格，末端为仿真平行夹爪。物体源于 [RoboTwin-OD 清单](../../benchmark/factory/assets/provenance.json) 与简化表面网格。使用相应 GLB 乘其元数据缩放后的包围盒，恢复原尺寸。每件仅指定资产、原尺寸和显示色，质量沿用实验设定。沿长轴切片生成多段凸碰撞体，不会精确保留所有凹槽。物体有独立自由关节，无焊接、无磁吸、无刚性绑定。控制器只写执行器目标。
2. [几何规划](../../benchmark/duopilot/plan.py) 使用仿真位姿，将网格旋转至当前姿态，在 37 个纵向位置按 25 mm 的指垫长度截取表面，检查开口、支撑范围、两侧接触高度和偏心程度。空中路线联合选择间隔超过 50 mm 的两个抓位，桌面路线允许共用一段。无需人工为每件物体指定抓点。
3. 按起始位姿、两个抓位和目标台确定候选区域。枚举平移、偏航和离台高度，以双臂逆解、关节限位和张开夹爪的接近姿态碰撞筛选，按转移距离和关节行程等排序。空中路线同时检查两臂，桌面路线分别检查。完整轨迹仍需仿真验收。i5H 接取前重新读取物体姿态，运输阶段在下降前校正实测偏差。
4. [过程裁判](../../benchmark/duopilot/judge.py) 不读取动作序列。每个指垫与物体间法向合力须大于 0.10 N 才计负载。起点必须有料筐支撑。i10H 和 i5H 分别需要高处独持至少 100 ms。手递手还需双臂在高处同时夹住至少 80 ms，中转需双臂脱手并在 A 台连续稳定至少 300 ms。B 台终态须双臂无接触且连续稳定至少 500 ms，物心相对目标中心偏差小于 26 mm 和 22 mm。稳定要求线速度低于 15 mm/s、角速度低于 0.13 rad/s。抛掷、借台、错误支撑、违规碰撞或跌落均可使任务失败。

种子 11、19、31 各有五组匹配的初始 XY 和偏航，合计 15 个初始布局和 30 个回合。两条路线各通过 15 / 15。按存档控制量从头积分，30 条的关节与物体位姿、指垫受力、信号和判分均与存档一致。这是筛选开发阶段的**参考可解性**。本次使用几何规划与规则控制器，未测模型决策、视觉感知、任意三维姿态、跨机体迁移或实机。自碰撞覆盖继承自原工位，不能用于实体操作安全认证。

## 复跑

在仓库根用 Python 3.11 与 [锁定依赖](../../requirements.txt) 运行。以下示例使用 D 盘全新目录。审核现有轨迹可直接把审计命令的路径改为 `benchmark_release/duopilot/data`、`pose19` 或 `pose31`。

```powershell
$work = 'D:\BenchRuns\AUBO-review'
New-Item -ItemType Directory -Path "$work\tmp" -Force
$env:TEMP = "$work\tmp"
$env:TMP = $env:TEMP
python -B -m unittest discover -s tests -p 'test_duo*.py'
python -B -m benchmark.duopilot.run --out "$work\data" --seed 11 --jobs 3
python -B -m benchmark.duopilot.run --out "$work\pose19" --seed 19 --jobs 3
python -B -m benchmark.duopilot.run --out "$work\pose31" --seed 31 --jobs 3
foreach ($d in 'data','pose19','pose31') {
    python -B -m benchmark.duopilot.run --out "$work\$d" --audit --jobs 3
}
python -B -m benchmark.duopilot.render $work --jobs 2 --short 018 020 079 038 001
python -B -m benchmark.duopilot.review $work
```

每份 NPZ 内有初始位置、逐步控制、关节与载荷位置、四个指垫的实际法向力、判分信号、列名和工艺元数据。重放使用初态和执行器命令，不向仿真写入录像中的中间姿态。详细渲染需要 OpenGL 和中文字体。两份对照时间取自各自回合，逐帧并排不要求两条路线在同一时刻完成同一动作。
