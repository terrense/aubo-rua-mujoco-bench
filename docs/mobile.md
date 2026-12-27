# 从西门调度到蓝框泊车

[回到主页](../README.md) · [移动模块](../benchmark/mobile) · [传感器与实测数据](../benchmark_release/v1_1/mobile) · [复合故障回合](../benchmark_release/v1_1/workshop/compound/case.json)

**任务层决定何时派车、何时复查和重泊。导航层负责避障与速度控制。** 两者可以分别替换。复合故障案例用脚本参考策略调用 `agv.dispatch`。首次靠站偏短，`station.check_dock` 未通过，策略调用 `agv.repark` 再验收。即使车心在框内，只要有一角越线或车还在移动，夹取就不能放行。

| 西门 · 0.02 s | 绕开控制柜 · 3.16 s | 蓝色停车区 · 6.32 s |
|---|---|---|
| ![相机正对控制柜](../benchmark_release/v1_1/mobile/rgb_00.png) | ![绕过控制柜后看到工位](../benchmark_release/v1_1/mobile/rgb_01.png) | ![车头靠近蓝色车位](../benchmark_release/v1_1/mobile/rgb_02.png) |

以上是同一台车身上的 MuJoCo 相机视图。局部图只有前向视野，越靠近传送带，支腿遮挡越严重。全局地图和里程计为这种工况提供独立信息。

## 三次独立验证

| 运行 | 实测结果 | 结论范围 |
|---|---|---|
| [复合故障导航段](../benchmark_release/v1_1/mobile/sensors.json) | 从门口到重泊结束约 3.916 m，入框余量 46.0 mm，632 帧里程计和 IMU | 使用静态先验、内置 A* 和理想定位。此段不依赖 RGB-D 识别 |
| [ROS 2 Nav2 全局规划](../benchmark_release/v1_1/mobile/ros2_humble.json) → [MuJoCo 跟踪](../benchmark_release/v1_1/mobile/nav2_docking.json) | NavFn 返回 96 个路径点。携带麦克风行驶 3.992 m，12.71 s，最小保守净距 40.6 mm，入框余量 46.0 mm | 单独的正常泊车实验。ROS 在 WSL 求全局路线，Windows 在同一工位模型上跟踪，末段由公共控制器完成 |
| [SLAM Toolbox](../benchmark_release/v1_1/mobile/slam/result.json) | 64 帧深度生成 241 束水平截面，结合里程计输出 [73 × 73 局部栅格](../benchmark_release/v1_1/mobile/slam/local.pgm)。空闲 1,740 格，占用 129 格，未知 3,460 格 | 关闭地图先验，每格 5 cm。只验证能够重建局部图，未测回环、漂移、全图精度或建图后导航 |

这些是组件联调结果，不能折算成 RUA、VLA 或导航算法的成功率。先验轨道、无先验建图轨道和只使用车载图像的策略应分开计分。

## 不装 ROS 也能复现

在仓库根目录按主页安装依赖。先跑离线单测，再把存档中的真实 Nav2 路径交给 MuJoCo。所有输出请使用新路径。

```sh
python -m unittest discover -s tests -p test_mobile.py -v
python -m benchmark.mobile.follow benchmark_release/v1_1/mobile/ros2_humble.json --out nav2_check.json
```

下一条命令从同一份车间运动记录中重新渲染相机，生成给 SLAM 用的稠密采样。需要可用的 MuJoCo 离屏渲染环境。发布包只带 5 帧预览，完整重渲染无需调用 LLM。

```sh
python -m benchmark.mobile.export --motion benchmark_release/v1_1/workshop/compound/motion.npz --out runs/dense --frames 64
```

### 坐标和导航

- 车间地图 `map` 以米为单位，+Z 向上。西门起点为 `(-3.88, -1.65, 0)`，对正点为 `(-1.45, -0.135, 0)`，终点为 `(-0.82, -0.135, 0)`，末项是偏航弧度。车体依靠仿真中的 X、Y、偏航三个关节运动。基线按全向底盘设定，未模拟差速轮打滑。
- [structure.pcd](../benchmark_release/v1_1/mobile/structure.pcd) 是根据墙、门楣、柜体和基座表面采样的 26,929 个静态 XYZ 点。无物品、故障、未来轨迹或动态障碍物。它是一份结构先验，未逐点扫描东侧设备内部。`x ≥ -0.46 m` 的工位在车用地图中整片禁入。
- [map.yaml](../benchmark_release/v1_1/mobile/map.yaml) 配套 PGM 为 5 cm 栅格。内置规划器把 3.5–55 cm 高的结构点投影到地面，填充柜体和基座，用车体半长 240 mm、半宽 212 mm 的外接圆再加 28 mm 膨胀，生成 [guard.yaml](../benchmark_release/v1_1/mobile/guard.yaml)。A* 禁止斜穿障碍角，直线简化后检查净距，并保留末段直线。
- 反馈控制器每 20 ms 读取实测位姿和速度，平移命令上限 0.64 m/s，加速度上限 0.66 m/s²。车位内半长 291 mm、半宽 258 mm。验收使用车身旋转后的四角和停车状态。导航净距按外接圆计算，比矩形碰撞检查保守。
- NavFn 测试在上述膨胀半径上加一格补偿插值。初测与内置规划器使用相同余量时，NavFn 拐角处的保守净距达到 −5.2 mm，被检查拒绝。复测采用 78 mm 余量，规划最小净距 44.8 mm。压缩路径后以不超过 5 mm 的间距复核，再送入模拟器。

替换路径规划器时，返回 `map` 坐标里的路径点即可。换局部控制器时，把车体系命令先转换到地图系。任务层仍应通过调度和核验接口触发工作，不应把整段审计轨迹发给策略。

```python
from benchmark.mobile import control, plan_path, pose_twist
from benchmark.workshop.cell import Workcell

world = Workcell("018_microphone", 0, "clean")
route = plan_path()
for _ in range(1600):
    pose, twist = pose_twist(world.d)
    world.drive(control(pose, twist, route, dt=.02))
    if route.done or world.errors:
        break
world.wait(.25)
print(world.parked(), world.errors)
```

### 车载传感器

[RealSense D435i 系列资料](https://www.realsenseai.com/product-family/430-series/)列出深度视场和惯性测量能力。这里实现的是受其启发的理想 RGB-D 与 IMU 接口。前置相机位于 `base_link` 的 `(0.238, 0, 0.296) m`，下俯 9°。渲染采用 320 × 180、垂直视场 58°、方形像素。深度和 RGB 已对齐，光轴深度单位米，有效区间 0.20–3.00 m，区外为 NaN。未复刻厂商双目匹配、噪声、曝光或 IMU 偏置。

`frame_*.npz` 保存时间、RGB、深度、内参 K、理想里程计、机身速度、加速度和角速度。`odometry_imu.npz` 是整个进站段的 50 Hz 序列。IMU 根据车身速度差分计算，含重力、偏心安装的转动项。录制回放使用中心差分，实时入口采用后向差分。离线差分和整段运动文件只用于回放或审计。

```python
import numpy as np
from benchmark.mobile.sensors import backproject
with np.load("benchmark_release/v1_1/mobile/frame_00.npz") as frame:
    xyz = backproject(frame["depth_m"], frame["K"], stride=2)
    print(xyz.shape)  # (13218, 3)，相机光学坐标
```

## ROS 2 Humble 复现

已在 Ubuntu 22.04 / WSL、Humble、Cyclone DDS 上测试。需要 `numpy`、`rclpy`、`tf2_ros`、标准消息、`rmw_cyclonedds_cpp`，另按需安装 `nav2_planner`、`nav2_navfn_planner` 和 `slam_toolbox`。这里的回放侧无需安装 MuJoCo。命令只在仿真专用本机域运行，不连接设备侧网络。每次只运行一个桥，以免两个地图发布者互相覆盖。

```bash
source /opt/ros/humble/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=67 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_HOME="$PWD/runs/ros" ROS_LOG_DIR="$PWD/runs/ros/log"
mkdir -p "$ROS_LOG_DIR"
python3 -m benchmark.mobile.probe benchmark_release/v1_1/mobile --nav2 --out runs/humble.json
python3 -m benchmark.mobile.slam runs/dense --out runs/local_map
```

第一条 Python 命令用真实 ROS 消息验证了 12 个发布话题和 `cmd_vel` 的回传。RGB 与深度逐字节一致，300 ms 无新命令后速度归零。再通过 [Nav2 参数](../benchmark/mobile/nav2.yaml) 启动独立规划服务，对门口至预泊车点请求路径。可把 `runs/humble.json` 换入上文 `follow` 命令检查闭环跟踪。本机默认 DDS 的生命周期请求曾超时，以上使用实测通过的 Cyclone DDS。

第二条命令运行 [SLAM Toolbox 的 Humble 版本](https://github.com/SteveMacenski/slam_toolbox/tree/humble)。输入来自前文新生成的 64 帧，深度按相机下俯角反投影成水平扫描。没有额外的实体雷达。建图时不发布静态地图、先验点云或 `map → odom`。SLAM 自行建立的局部坐标原点可以与车间不同，异步消息调度也可能影响栅格计数。

### 接入自己的算法

所有话题均在 `/aubo_bench_sim` 下。外部节点还需把绝对名称 `/tf`、`/tf_static` 和 `/clock` 映射到该命名空间，回放时开启 `use_sim_time`。坐标链和传感器约定见 [Nav2 坐标变换](https://docs.nav2.org/rolling/configuration_and_development/first_time_robot_setup_guide/transformation/setup_transforms/)与[传感器设置](https://docs.nav2.org/rolling/configuration_and_development/first_time_robot_setup_guide/sensors/setup_sensors/)。

| 相对话题 | ROS 消息及语义 |
|---|---|
| `clock`、`tf`、`tf_static` | 仿真时间与坐标链。默认 `map → odom → base_link → d435i_optical_frame / d435i_imu` |
| `map`、`prior_points` | OccupancyGrid 和 PointCloud2，transient local。普通桥使用未膨胀地图，Nav2 探针使用额外留边的配置 |
| `odom`、`imu/data_raw` | Odometry 和 Imu。里程计以门口为零，机身 X 前、Y 左、Z 上 |
| `camera/color/image_raw`、`camera/depth/image_rect_raw` | Image，rgb8 和 32FC1。各自配套 `camera_info` |
| `camera/depth/points` | PointCloud2，水平和垂直各隔一像素采样。光学坐标 X 右、Y 下、Z 前 |
| `scan` | 可选 LaserScan，来自水平 RGB-D 截面。使用 `--scan` 启用 |
| `cmd_vel` | 接收机身坐标 Twist。较新的控制器可选 `--stamped` 使用 TwistStamped，参考 [Nav2 迁移说明](https://docs.nav2.org/rolling/configuration_and_development/migration_guides/jazzy/Jazzy/) |

```bash
python3 -m benchmark.mobile.ros --replay runs/dense --no-prior --scan
```

回放期间收到的速度不会改写轨迹。如果 Linux 的同一 Python 环境同时拥有 ROS 和 MuJoCo，可运行 `python3 -m benchmark.mobile.ros --simulate 60 --scan` 测试自定义控制器，接口在仿真内限速并执行区域检查。此实时模式在本机尚未联合验收。已验证的是局部话题、分阶段全局规划与运动跟踪、无先验局部建图。更换 ROS 发行版、传感器外参或非全向底盘时，需重新检查配置、控制模型和净距。
