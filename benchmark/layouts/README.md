# 五个物理工位与六种工位任务组合

[建场代码](../scenes.py) · [66 个附加验收回合](smoke.jsonl) · [关键帧生成器](inspect_stations.py) · [视觉接口](../visual.py)

工位沿用原点、米制坐标、AUBO 官方关节链、简化双指夹具和载荷碰撞体。三个新工位分别改变具体几何与运动参数。以三种基本工艺统计任务，按五种设备布置统计工位。以下画面均由 MuJoCo 麦克风复合故障场景的实际状态渲染，观察镜头用于展示。

| 手递手工艺 | 中转工艺 |
|---|---|
| ![工作台直接共持](frames/bench_direct.png) | ![工作台中转](frames/bench_relay.png) |
| **bench · direct**　工作台上方交接。i5H 抓稳后 i10H 才可松手。 | **bench · relay**　i10H 在桌面 A 放稳后撤离，i5H 再抓取。 |
| ![防护隔板上方](frames/portal_direct.png) | ![斜置定位夹具](frames/nest_relay.png) |
| **portal · direct**　新增有碰撞体的隔板和立柱。共持时物体须越过隔板。 | **nest · relay**　升高中转支撑面，新增四个硬限位块。递出臂旋转放置，接收臂按实测方向重新抓取。 |

| 过窗工艺 · 标准线 | 过窗工艺 · 低净空线 |
|---|---|
| ![标准输送线](frames/conveyor_conveyor.png) | ![低净空通道](frames/slow_line_conveyor.png) |
| **conveyor**　额定带速 104 mm/s。AGV 停妥后上料，左右按钮翻转驱动状态，全局相机触发到位信号。 | **slow_line**　额定带速 82 mm/s。上方限高梁与左右导轨收紧通道，净宽 280 mm，输送盒支撑面以上净高 110 mm。 |

## 物理检查

调用 `build_scene(scene_id, route, item, seed)` 获取独立模型、数据与技能适配器。每个进程复用少量已编译的几何模板，每次建场拷贝模型。对比测试确认固定的 bench、conveyor 初态、技能表与原接口一致。夹具和防护工位的运动由标定过的技能执行器完成，模型选择技能，无需从文字猜测笛卡尔参数。

`fixture_check(env)` 复查 50 Hz 状态帧。基础运动控制与接触检测仍在 500 Hz 执行。三种新工位的附加判据如下。

| 工位 | 附加证据 | 麦克风复合故障、种子 0 |
|---|---|---|
| nest | 在稳定放置事件最近的一帧，A 支撑、无共持、底面位置 720 ± 6 mm，偏航 22° ± 3° | 720.0 mm，22.015° |
| portal | 至少一帧双方夹持且中心偏差沿 X 小于 35 mm、沿 Y 小于 30 mm。以上各帧底面均高于 844 mm | 26 帧，最小 864.95 mm |
| slow_line | 物体中心在墙厚范围内且受输送盒支撑，至少一帧，以上各帧顶面均低于 775 mm | 最高 710.62 mm |

底面、顶面均以载荷中心与标称半高计算。物体倾斜时还需结合实际碰撞检测。安全停带、主动中止等未到达工艺节点的回合，不能用交付完成条件代替应停机判据。

设备验收中，三个新增工位分别运行全部 11 种物体、正常与复合故障各一次，种子 0。66 个回合均通过技能层交付核验、附加几何检查且无物理错误。这里直接调用 `Reference` 和原生适配器，单独记录，不计入正式 RUA 成绩。下列命令从仓库根目录执行，输出请使用空闲路径。图像导出需要可用的 OpenGL 后端。

```sh
python -m unittest discover -s tests -p test_scenes.py
python -m benchmark.layouts.inspect_stations --smoke runs/commissioning.jsonl --jobs 2
python -m benchmark.layouts.inspect_stations --frames runs/frames
```

## RGB-D 与连续控制技术探针

[visual.py](../visual.py) 提供独立的 VLA 输入输出接口检查。当前未运行视觉策略，未验证连续控制整回合交付或视觉策略分数。在线探针固定为 clean 工况，未接入 AGV 行驶和 RUA 高层技能。控制仅限仿真。默认镜头为 wide，分辨率 320 × 180。两臂工位可用 detail、overhead、oblique，传送带工位可用 detail、global_cam。

```python
from benchmark.visual import VisionCell

with VisionCell("bench", "direct", "018", seed=0) as cell:
    obs = cell.observe()
    target = obs["qpos"].copy()
    target[0] += 0.005
    next_obs = cell.step(target)
```

模型应只收到返回的观测字典。观测包含 `time_s`、`rgb`（uint8）、`depth_m`（相机视轴深度，米）与双臂自身的 16 个 `qpos`、`qvel`。动作按 i10H、i5H 顺序拼接，每臂依次为 6 个绝对目标关节角（弧度）与 2 个手指滑块目标（米）。探针在 10 个 2 ms 物理步内线性插值，单步上限为每关节 0.04 rad、每滑块 0.006 m，并检查模型关节范围。触发仿真约束错误后结束当前探针。观测中没有物体位姿、故障名、最终分数、夹持真值或控制命令。向不可信策略提供数据时，应在进程外仅发送观测，不传整个 Python 对象。

```sh
python -m unittest discover -s tests -p test_visual.py
python -m benchmark.visual --scene bench --route direct --item 018 --out runs/hold --frames 3
python -m benchmark.visual --scene conveyor --route conveyor --item 018 --motion llm/deepseek/conveyor__compound/motion.npz --camera wide --start 4 --frames 2 --stride 3 --out runs/rgbd
```

第二条命令在初始姿态执行保持。第三条从旧轨迹重建第 4 和第 7 帧（从 0 开始），根据可见的执行器灯色渲染，不输出隐藏标志位。`--frames 0` 可导出起始帧后全部选中帧。选择与归档对应的工位、路线和物体，文件本身仅能校验形状、数值和采样间隔。同维度工位之间不能靠状态数组自动识别。

- `observations/*.npz` 仅含当前帧的观测。
- `manifest.json` 保存固定相机标定、关节顺序、原始帧索引与采样间隔。
- `controls.npz` 单独保存同时间戳的 16 个伺服器控制采样。归档只有 50 Hz 采样，不能恢复全部 500 Hz 控制，也不能直接当作下一时刻动作标签训练。完整行为克隆数据需要重新采集实际下发的控制序列并标明观测与动作的先后关系。
