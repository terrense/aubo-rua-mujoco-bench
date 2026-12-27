# 同一张桌，两种控制入口，两种仿真机体

这份 1.1 补充实验回答两个问题。第一，RUA 的一次技能会调用几百个伺服周期，把这些指令交给另一套连续动作入口，过程裁判会不会给出不同结论？第二，把两条六轴机械臂换成两台直角坐标龙门，接力转交的定义还能不能沿用？

**复现不需要购买任何机械臂或小车。** 论文或报告应保留机体、控制接口和传感器条件。复算 1.0 成绩要加载归档版本的仿真模型。更换机体后应单列结果，原因包括工作空间、夹爪几何与执行时间都可能变化。

[四组逐步对照](../benchmark_release/v1_1/interfaces/summary.json) · [双龙门麦克风示例](../benchmark_release/v1_1/interfaces/gantry.json) · [双向全量结果](../benchmark_release/v1_1/interfaces/gantry_matrix.json) · [独立过程裁判](../benchmark/interfaces/process.py) · [集成测试](../tests/test_interfaces.py)

## 快速复现

在仓库根目录的 Python 3.11 环境执行。安装依赖后，所有测试都能离线运行。`--audit` 只依赖 NumPy。渲染新图像还需要可用的 OpenGL 上下文。

```sh
python -m pip install -r requirements.txt
python -m benchmark.interfaces --audit benchmark_release/v1_1/interfaces
python -m benchmark.interfaces --out runs/interfaces_01
python -m benchmark.interfaces.gantry --out runs/interfaces_01
python -m benchmark.interfaces.gantry --matrix --out runs/interfaces_01
python -m unittest discover -s tests -p "test_interfaces*.py" -v
```

重新生成时选一个没用过的目录。`--audit` 校验四组摘要、指令带和五张 PNG 的一致性。需要检查动力学时再执行三条 `--out` 命令。当求解器或硬件版本变化，优先比较双方在同一环境生成的成对结果。

## 实验一　同一个 MuJoCo 场景，两种动作入口

```mermaid
flowchart LR
    S["公开任务与技能回执"] --> R["RUA 决策"] --> K["注册技能和伺服控制"]
    V["RGB-D、指令、关节"] --> P["连续策略"] --> A["动作块校验"]
    K --> M["MuJoCo，每步 2 ms"]
    A --> M
    M --> S
    M --> V
    M --> E["评测端提取接触、支撑和速度"]
    E --> J["ProcessJudge 与工位约束"]
```

每组先运行仓库原有的 RUA 框架和 `Reference` 脚本，逐个物理步采集实际的 `d.ctrl`。然后重建相同配置的世界，低层回放器每次接收 RGB-D 观测，从指令带读取最多 128 行目标位置，交给 MuJoCo 重新积分。回放器没有写入关节实测值或物体位姿。这里验证的是控制路径一致性，**没有运行训练过的 VLA，也没有新调用 LLM**。

四组都使用麦克风、种子 47、无故障。每组两侧的初态、目标控制序列、逐步积分状态摘要和物理裁决全部一致。表中每行对应一个任务的两次执行。

| 工位 | 路线 | 各自物理步数 | 伺服指令 |
|---|---|---:|---|
| 桌面 | 空中转交 | 8,293 | [下载](../benchmark_release/v1_1/interfaces/bench_direct.npz) |
| 桌面 | 桌面中转 | 8,915 | [下载](../benchmark_release/v1_1/interfaces/bench_relay.npz) |
| 挡板 | 空中转交 | 8,275 | [下载](../benchmark_release/v1_1/interfaces/portal_direct.npz) |
| 定向治具 | 桌面中转 | 8,854 | [下载](../benchmark_release/v1_1/interfaces/nest_relay.npz) |

每侧合计 **34,337 个物理步**。只让机械臂维持初始姿态 200 ms 的负例超时且未通过。每个 NPZ 包含 `targets[N,16]` 和 `period_s`。归档的控制回放用到了同回合的专家动作，因此不能用这四项结果估算未知任务上的成功率。

### 给 RUA 接入一个策略

```python
from benchmark.interfaces.bench import Task, skill_track

task = Task(scene="bench", route="direct", item="018_microphone", seed=47)
record, controls = skill_track(task)
print(record["actions"], record["grade"]["events"], controls.shape)

def one_observation(frame, available):
    if frame["history"]:
        print(frame["history"][-1])
        return False
    return "giver.observe"

probe, _ = skill_track(task, choose=one_observation)
print(probe["grade"]["success"])  # False，演示只观察一次就结束
```

`choose` 只收到公开任务、回执等字段和可选逻辑技能。它可选择一个技能，或返回布尔值申报完成或放弃。预检可用的技能集合与实时允许执行的动作有差异，底层仍会执行状态检查。接入已有 RUA 决策器时使用 `skill_track(task, policy=...)`。脚本申报、框架判定与独立物理结果分别记录为 `claim`、`framework`、`grade`。

### 给 VLA 接入一个策略

```python
import numpy as np
from benchmark.interfaces.bench import ChunkEnv, Task

with ChunkEnv(Task(), width=320, height=180, horizon=0.20) as env:
    obs = env.reset()
    print(env.calibration())
    print(obs["instruction"], obs["rgb"].shape, obs["depth_m"].shape)
    hold = np.repeat(obs["qpos"][None, :], 100, axis=0)
    obs, stopped = env.step(hold)
    assert stopped
    print(env.finish()["grade"])
```

将策略写成 `policy(obs) -> targets`，在收尾时返回 `None`，即可用 `rollout(policy, Task())` 驱动完整回合。`obs` 只包含 `instruction`、`time_s`、`rgb`、`depth_m`、`qpos` 和 `qvel`。返回动作前可用标定表检查关节顺序、单位和相机参数。按 20 Hz 决策时，每次输出 25 行平滑的目标值。观测间隔由动作块长度决定。

| 接口约束 | 当前 AUBO 配置 |
|---|---|
| 每步 | 2 ms，动作块 1 至 128 行 |
| 每行 | 左侧 6 个关节角与 2 个指爪位置，然后右侧同序，共 16 个绝对位置目标 |
| 单位 | 弧度、米。RGB 为 uint8，深度为米 |
| 限制 | 每步目标角变化不超过 0.008 rad，指爪变化不超过 0.0012 m，整块先查范围和有限性 |
| 终止 | 默认预算 30 s。策略可提前终止，违规可中断动作块 |

策略函数只应拿到公开输入。评测方持有环境、`finish()` 结果、控制带和物理摘要。同一 Python 进程里的 API 适合可信的本地实验。接受第三方提交时还要将策略和评测隔离到不同进程，并禁止策略读取测试资产和答案。比较算法时分别报技能轨和连续控制轨，统一种子、时间预算和场景。当前两轨获得的信息与动作抽象层级不同。

## 过程裁判如何排除终点投机

评测端为每个 2 ms 步生成一个 `Witness`。它包括每个物理夹爪是否接触物体、是否两个指垫同时接触、支撑面、是否抬高、两个落点是否满足稳定条件及异常。角色映射统一成 `giver` 和 `receiver`。裁判按下面的连续时间顺序过关。

| 顺序 | 空中转交 | 桌面中转 |
|---|---|---|
| 1 | 交出方独持离台 100 ms | 同左 |
| 2 | 双方同时夹持且悬空 80 ms | 在 A 处静止且两臂均脱离 240 ms |
| 3 | 接收方独持离台 100 ms | 同左 |
| 4 | 在目标稳定放置并脱离双爪 500 ms | 同左 |

只有物体抬升超过 35 mm 且没有支撑才算离台。终点误差必须小于 X 26 mm、Y 22 mm、Z 6 mm 和姿态 3°。稳定要求线速低于 15 mm/s、角速低于 0.13 rad/s。最后一帧仍需满足持续放稳条件。空中转交途中借桌面支撑、掉落或中转途中双夹共持均会触发违规。挡板和定向治具还保留 [原有工位几何检查](../benchmark/scenes.py)。

例如桌面空中转交，模拟时钟 2.746 s 通过首次独持，8.258 s 通过双方共持，8.800 s 确认接收方独持，15.086 s 确认放稳。计时自仿真初始化开始，控制轨从 0.180 s 的预稳定状态接手。只把物体送到终点不会填补缺少的交接事件。

## 实验二　换掉两条六轴机械臂

![双龙门在同一张桌上共持麦克风](../benchmark_release/v1_1/interfaces/gantry.png)

[双龙门模型](../benchmark/interfaces/gantry.py) 每侧采用 X、Y、Z 三条直线轴、一个偏航轴和两个平行手指，共 12 个执行器。它沿用同一张桌、物体碰撞体与指垫参数。重置后通过位置伺服和接触动力学执行。没有把物体焊接到夹爪。机架立柱和导轨仅作外观示意，移动机构、手指、载荷和桌面参与碰撞。

种子 47 的麦克风在正向两条路线上各执行 7,555 步。空中转交于 8.500 s 通过共持，桌面中转于 6.272 s 确认 A 处稳定。反向任务把物体放在右侧桌 B，以金色龙门为交出方，由蓝色龙门送回左侧车筐。物体初始位置沿 X 轴平移，保留同一个物体与种子的坐标偏移和偏航，裁判只改变角色与起终点映射。

| 实际物料流向 | 空中转交 | 经 A 中转 | 麦克风关键事件 |
|---|---:|---:|---|
| 车筐 → 桌 B | 11/11 | 11/11 | 共持 8.500 s，中转放稳 6.272 s |
| 桌 B → 车筐 | 11/11 | 11/11 | 共持 8.494 s，中转放稳 6.266 s |

[完整矩阵](../benchmark_release/v1_1/interfaces/gantry_matrix.json) 共 **44 个案例**，包含上面的两项正向示例。11 种物体各用种子 47 生成一个起始位姿，合计 332,420 个物理步。脚本直接使用初始位姿和物体截面，工位上没有额外故障。结果说明这套机构在该组初态可达，并能复用同一过程裁判。尚未测试同一策略零样本迁移或真实设备。

### 接入其他机械臂或小车

1. 声明机体 ID、夹具、碰撞模型、传感器、坐标标定及控制周期。独立记录每个任务的可达性和工位覆盖率。保留失败案例，公开任何改变底座或目标位置的调整。
2. 用 [Binding](../benchmark/interfaces/roles.py) 将逻辑角色指向物理对象，将逻辑技能指向本机实现。两臂不可共享 ID。缺少必需能力时在启动前报错，不能用空动作冒充能力。
3. 由可信后端逐步读取碰撞、速度和位姿，映射为 [Witness](../benchmark/interfaces/process.py)。气动吸盘或其他抓具须另行定义并验证持物证据，双指接触条件只覆盖本次平行夹爪配置。
4. 首先运行成功交接、单臂直达、共持时间不足和错误角色四类测试，再对齐时间步与场景约束。单列不同机体和不同策略的结果，附标定、控制带和判定事件。

```python
from benchmark.interfaces.roles import Binding

profile = Binding(
    "cell_07",
    {"giver": "west", "receiver": "east", "transport": "cart_3"},
    {"giver.pick": "west.grab", "transport.dispatch": "cart_3.goto"},
)
registry = {"west.grab", "cart_3.goto"}
print(profile.bind({"giver": ["pick"], "transport": ["dispatch"]}, registry))
```

上例只展示局部注册。完整桌面技能列表由 `requirements("direct")` 或 `requirements("relay")` 生成。车间运行时还会校验 `WORKSHOP_REQUIRED`，包括小车派送与重停、停靠核验、正送控制及回程准备、启动、等待、停止和整周期核验。不同小车可在后端实现相同派送能力，仍需按各自车体外廓、定位和停车误差验证蓝框约束。这里的连续控制入口当前只覆盖桌面、挡板与定向治具的无故障任务。

## 视觉变化如何归因

同一个共持瞬间，用相同控制前缀在不同渲染设置下重跑。五次逐步积分状态摘要一致。只改变光照或台面颜色时深度不变，移动相机时深度也随之改变。

| 原图 | 低照度 | 相机沿 X 移动 14 cm |
|---|---|---|
| ![原图](../benchmark_release/v1_1/interfaces/frames/nominal.png) | ![较暗](../benchmark_release/v1_1/interfaces/frames/reduced_light.png) | ![相机平移](../benchmark_release/v1_1/interfaces/frames/shifted_camera.png) |
| 台面 A 改为蓝色 | 三项同时变化 | |
| ![蓝色台面](../benchmark_release/v1_1/interfaces/frames/blue_table.png) | ![组合干预](../benchmark_release/v1_1/interfaces/frames/combined.png) | |

`ChunkEnv(variant=...)` 可选 `nominal`、`reduced_light`、`shifted_camera`、`blue_table` 或 `combined`。桌面还能用 `Task(wording="conditional")` 单独改变指令措辞。以上测试只确认可控变化真实进入观测，视觉鲁棒性需要用根据图像决策的策略单独测试。

## 实验三　同一回合连续分拣三件物体

**任务要求按红、青、黄顺序递送，前一件在 B 台稳定放置后才能取下一件，每件必须放入同色区。** 三个尺寸不同的刚体一开始就在同一车筐内。横向行程扩展至 ±120 mm，三条目标区中心线相距 92 mm。每个回合只在开始时重置一次，两台龙门完成三次空中交接。控制器知道方块几何和初始位置。

| 正确顺序，第二次递送青块 | 错误顺序，第二次递送红块 |
|---|---|
| ![第二次青块](../benchmark_release/v1_1/interfaces/batch/correct_second.png) | ![第二次红块](../benchmark_release/v1_1/interfaces/batch/wrong_order_second.png) |
| 正确分区 | 青块和黄块放反 |
| ![正确完成](../benchmark_release/v1_1/interfaces/batch/correct.png) | ![两件物体放反](../benchmark_release/v1_1/interfaces/batch/wrong_lanes.png) |

三个回合从相同初态出发，每回合连续模拟 25,115 步，控制段为 50.230 s。负例改动了真实抓取顺序或目标位置。独立裁判跟踪三件物体的接触、抬升、共持、接收方独持和落点，另行检查前一件是否先放稳。

| 执行 | 实测拿起顺序 | 指定区放稳 | 批次通过 |
|---|---|---:|---|
| 正例 | 红 → 青 → 黄 | 3/3 | 通过 |
| 错序 | 青 → 红 → 黄 | 3/3 | 失败 |
| 错区 | 红 → 青 → 黄 | 1/3 | 失败 |

正例的三次放稳发生于 14.906、30.818、46.728 s。错序例的三件物体最终全在正确位置，只看终点会误判。三次执行是预先设计的裁判对照，不能将 1/3 当成模型成功率。

```sh
python -m benchmark.interfaces.batch --audit benchmark_release/v1_1/interfaces/batch
python -m benchmark.interfaces.batch --out runs/batch_01
```

第一条从 [归档](../benchmark_release/v1_1/interfaces/batch/summary.json) 逐物体还原相同证据连续出现的步数，重算九条过程判定，再检查序列、放稳时刻和最终分区。第二条重新执行 [MuJoCo 分拣脚本](../benchmark/interfaces/batch.py)，同时渲染四张图。

## 实验四　跟随匀速滑台取物

独立的[滑台场景](../benchmark/interfaces/moving.py)中，麦克风由接触摩擦带动。直线滑台经过 180 ms 加速后，取物阶段以 49 mm/s 为目标沿 Y 轴移动。两次执行使用相同初态、速度计划与双龙门机构。跟随脚本读取滑台编码器并补偿伺服滞后，负例只使用加速结束时读到的 Y 坐标。这里没有 AGV，车间仍然要求小车停稳并核验通过才能取物。

| 编码器跟随 | 冻结初始坐标 |
|---|---|
| ![麦克风被抬起](../benchmark_release/v1_1/interfaces/moving/follow.png) | ![冻住旧坐标的夹爪抓空](../benchmark_release/v1_1/interfaces/moving/frozen.png) |

裁判要求双指夹持且物体仍接触滑台时，滑台实测速度相对目标、物体和夹爪相对滑台的速度误差各小于 4 mm/s，夹爪与物体横向偏差小于 4 mm。上述条件必须连续成立 80 ms，再依次通过离台、共持、接手和放稳。即使完成后半段，静止抓取也不能通过。

跟随脚本的三者同步夹持持续 362 ms，2.618 s 达到动态抓取门槛，9.180 s 确认双龙门共持，14.784 s 确认放稳。冻结坐标后，夹爪全程未碰到麦克风，核验抓空后终止。两次执行均为控制器对照。

[判分与接触记录](../benchmark_release/v1_1/interfaces/moving/summary.json) 中的 `columns` 对应 [跟随实测值](../benchmark_release/v1_1/interfaces/moving/follow.npz) 和 [冻结坐标实测值](../benchmark_release/v1_1/interfaces/moving/frozen.npz) 的 `measured` 列顺序。每个采样间隔 2 ms。

```sh
python -m benchmark.interfaces.moving --audit benchmark_release/v1_1/interfaces/moving
python -m benchmark.interfaces.moving --out runs/moving_01
python -m unittest discover -s tests -p test_moving.py -v
```
