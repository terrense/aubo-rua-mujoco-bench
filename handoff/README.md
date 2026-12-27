# AUBO 双臂空中交接

这个独立样例用于检查 RUA-FactoryBench 的 Isaac Sim 后端。i10H 从供料小车上夹起物体，在空中交给 i5H。i5H 搬运到 B 台，松爪后撤离。全程使用物体自由运动与接触，控制器只下发关节目标和目标速度。故障作用在驱动输入上。每次启动只执行一条轨迹，失败也保留完整记录。

它沿用早期 `direct-018` 交接工位，是第三阶段 B01 的前身。物体、标定、起点和控制段都属于本样例。请把它单列为**开发参考**，不要合入第三阶段 48 项任务覆盖、盲测或在线模型成绩。同一任务支持的两套布局、两种工件和四种工况不能算成 16 个不同任务。

## 第一次运行

在仓库根目录执行以下命令。使用已经配置好的 Isaac Sim 5.1、Isaac Lab 2.3 和 Python 3.11 环境，需支持 RTX 渲染和 CUDA 的 NVIDIA 显卡。运行前应完成 NVIDIA Omniverse 许可确认。本程序只检查当前进程的 `OMNI_KIT_ACCEPT_EULA=YES`，不会代为接受或修改全局环境。

```powershell
python -B handoff/run.py --help
python -B -m unittest discover -s handoff -v
python -B -u handoff/run.py --out runs/mic-nominal
python -B handoff/replay.py --dir runs/mic-nominal --require-success
```

打开 `runs/mic-nominal/wide.mp4` 看实际渲染，在 `score.json` 中先看 `success`、`cause`、`fault_tick` 和 `retry_tick`。每次指定一个新的输出路径，已有目录不会被覆盖。随仓库提供的 URDF、预处理网格、深度模板和相机标定都在 [rig_data](rig_data/) 内，复制整个 `handoff/` 目录即可运行。无需下载策略权重、MuJoCo、旧仓或外部 CAD 文件。

| 用途 | 本地核对过的环境 |
| --- | --- |
| 物理与渲染入口 | Isaac Sim 5.1.0.0，Isaac Lab 2.3.0，PyTorch 2.7.0+cu128，NumPy 1.26.0，OpenCV 4.11.0 |
| 判分和测试 | Python 3.11，NumPy 1.26.0 或 2.3.5，Pillow 11.3 或 12.0，imageio-ffmpeg 0.6.0 |

在独立的 CPU 环境可用 `python -m pip install -r handoff/requirements-cpu.txt` 安装复判依赖。Isaac 环境沿用其兼容的 NumPy、PyTorch 和 OpenCV。视频以 imageio-ffmpeg 提供的 FFmpeg 软件编码。GPU 动力学、GPU 管线、GPU broadphase 和关节张量均会在启动时检查，缺项会中止。

## 复现失败与恢复路径

```powershell
python -B -u handoff/run.py --out runs/mic-miss-fixed --fault miss --policy fixed
python -B -u handoff/run.py --out runs/mic-miss-feedback --fault miss --policy feedback
python -B -u handoff/run.py --out runs/probe-retry --object probe --fault retry
python -B -u handoff/run.py --out runs/mic-slip --fault slip
python -B -u handoff/run.py --out runs/probe-bay2 --object probe --scene bay2 --y-mm 30 --yaw-deg 1
```

| `--fault` | 触发条件 | 注入方式 |
| --- | --- | --- |
| `nominal` | 默认 | 无干预 |
| `miss` | 右爪首次开始闭合 | 两指各自的滑块目标限制到 28 mm，检查接空与复抓决策 |
| `retry` | 左爪首次开始闭合 | 两指各自的滑块目标限制到 35 mm，检查起升前复抓 |
| `slip` | 进入搬运阶段，左爪已开、双指各低于 0.2 N，右爪双指各至少 2 N，连续 460 个采样 | 将右爪每指驱动力上限持续降至 0.11 N，保留后续滑移和跌落 |

滑块位置按单指计，包含指垫厚度。接空由 [plant.py](plant.py) 缩短闭合行程并同步缩放速度实现。实际夹持和物体运动由 PhysX 解算。若在到达触发条件之前停机，`fault_tick` 留空。若触发了持续失力，停臂不会锁住物体，也不会恢复驱动力，物体仍可能掉落。用 `physical.violations` 和 `physical.final` 核查停机后的实际结果。

默认工件是 `mic` 圆柄麦克风，另一种是 `probe` 方壳探头。第二工位把小车沿 Y 移动 36 mm，并改变照明和垫面外观。`--y-mm` 是相对样例名义物体初态的偏移，在两个工位分别默认 0 和 +30 mm，取值限制为工位位移上下 12 mm。`--yaw-deg` 在约 19.155° 的名义偏航上增加 −2° 至 +2°。这些是开发范围。给定工况可能因深度定位、时序、夹持或落台姿态而失败。

## 同一动作接口

- `fixed` 按固定顺序选择七项技能。默认的 `feedback` 读取成功下发的历史和四路指尖接触力范数，发现闭合后双指均低于 0.2 N 时尝试再次闭合。两者都是本地脚本。
- `--policy external --policy-script path/to/client.py` 可接入自行提供的本地 Python 客户端，可用 `--policy-python` 指定另一个解释器。只运行可信的本地程序。进程边界用于隔离依赖，不提供恶意代码沙箱。
- [transport.py](transport.py) 通过标准输入输出逐行交换 UTF-8 JSON。每条请求只能回复一行，包含换行最多 64 KiB，最长等待 240 秒。日志写标准错误。等待策略时仿真暂停，记录墙钟延迟。超时、无效回执和主动中止都保留原始结果，无规则接管。

| 观测字段 | 定义 |
| --- | --- |
| `request_id`、`instruction`、`history` | 24 位十六进制请求标识、英文工单、已接纳动作名称数组 |
| `q`、`qd` | 各 16 个实数。先 i10H 后 i5H，每臂 6 个转轴和 2 个滑块，使用 rad、m 及其每秒变化率 |
| `load_N` | 依次为 i10H 两指和 i5H 两指的净接触力范数。策略看不到具体接触对 |
| `rgb_png`、`depth_mm_png`、`K` | 640×480 俯视图，Base64 编码 RGB 和 16 位毫米深度 PNG，深度 0 表示无效，另附 3×3 内参 |

返回值包含原样的 `request_id`、一个 `action` 字符串和 `evidence.input_sha256`。摘要对收到的原始 JSON 字节去掉末尾换行后计算。参考 [baselines.py](baselines.py)。动作是 `pick`、`present`、`approach`、`close_receiver`、`transfer`、`carry`、`place`、`abort` 中的一项。策略负责选技能，[skills.py](skills.py) 用深度模板估算 Y 偏移并生成关节运动。策略收不到物体位姿、注入标签或判分结果。

复抓要求再次选择上一项 `pick` 或 `close_receiver`。为防止把已有夹持误判成抓空，执行层还要求最近 20 步的低载荷、滑块位置、速度和跟踪误差都符合条件，接收爪复抓时递出爪也必须稳定。全程至多一次复抓，占用原有静止段的 120 步，不增加期限。最多八次技能选择，`retry` 是故障类别，没有单独的同名动作。

## 严格判分与只读复查

[verify.py](verify.py) 处理独立物理证据，并以固定 SHA-256 核对 [原始过程判据](process_mujoco.py)。判据不读取动作名、策略自报成功或故障标签。每步 2 ms，先静置 90 步，再记录 8,293 个控制步，物理档案共 8,383 行。初态后相机时钟从 tick 0 开始，录像按 25 fps 记录 415 帧，RGB-D 存在决策点和每 200 步的诊断点。物理判据 `events` 的时间包含 0.180 s 静置，和录像对齐要减去这段时间。策略决策、联锁和故障的 `tick` 已经扣除静置。

| 阶段 | 必须连续满足的物理条件 |
| --- | --- |
| 抬起 | i10H 双指垫均接触，i5H 无接触，物体无支撑且中心高于名义落台中心 35 mm 以上，100 ms |
| 双持 | 空中保持上述高度，两爪各自双指垫均接触，80 ms |
| 接收 | 空中保持上述高度，i5H 双指垫接触且 i10H 无接触，100 ms |
| 放稳 | B 台单独支撑，双臂均脱离，保持到最后至少 500 ms。XYZ 绝对误差分别严格小于 26、22、6 mm，角差小于 3°，线速度小于 15 mm/s，角速度小于 0.13 rad/s |

还会检查碰撞、途中支撑、首次抵达 B 台前失去接触、坠落、关节限幅、速度和不连续位移。[phase_guard.py](phase_guard.py) 在运动中检查编码器与载荷，三次连续低于每指 2 N 会触发夹持保护。抬起前、递出爪松开前、接收爪松开前分别使用 50、40、40 步历史确认夹持。**保护停机不算交付成功。** `score.json` 的 `valid` 仅表示证据完整且可核验。交付看 `success`，须同时通过物理判据和动作执行检查。实际注入、复抓和成功交付同时发生时才记 `recovery`。

| 文件 | 用途 |
| --- | --- |
| `run.json`、`backend.json`、`episode.json` | 请求的开发条件、源文件摘要、实测 GPU 配置、实际注入和联锁事件 |
| `physics.npz` | 每步物体位姿和速度、驱动请求和执行目标、指尖力、碰撞对、接触点、表面反力与滚阻 |
| `rgbd/`、`wide.mp4`、`frame_ticks.txt` | 原始观测、全景视频、画面序号对应的物理步 |
| `decision.jsonl`、`*.input`、`*.output` | 策略决策、原始请求及回执 |
| `score.json`、`receipt.json` | 复算后的结论，以及输入、复判程序和判分文件的散列 |

正常运行会自动生成判分和回执。若用 `--capture-only` 仅采集，则首次执行 `python -B handoff/replay.py --dir runs/mic-nominal --seal`。保存终端打印的 `RECEIPT_SHA256`。之后复判使用下面的命令，最后一个参数可选，便于和独立保存的摘要比对。

```powershell
python -B handoff/replay.py --dir runs/mic-nominal --expected-sha256 <已保存的摘要>
```

复判不启动 Kit。它重新计算物理结论，按记录的传感器样本与决策重建每步驱动、实际故障、滚阻和联锁状态。两种内置脚本会重新决策。外部策略只检查原回执和执行证据，`policy_recomputed` 为假。原始动力学不会重新积分。回执保障前后文件一致性，不能替代可信时间戳、外部签名或硬件证明。复判失败会返回非零码。加 `--require-success` 时，证据有效但交付失败会返回 2。

## 仿真边界与资产

- [rig.py](rig.py) 读取两份 H 型 URDF 的连杆、惯量和关节限值，合入自制平行夹爪质量。连杆采用理想重力补偿。每指 18 N 驱动上限、0.36 m/s 速度上限、指垫静摩擦 1.5、动摩擦 1.2、扭转接触半径 6 mm、关节驱动增益均为仿真设定。驱动估算值不能代替电流或实测夹紧力。
- [objects.py](objects.py) 用复合解析碰撞体近似 88 g 麦克风，方壳探头为 132 g 工程替代件。台面静摩擦 0.85、动摩擦 0.75、恢复系数 0。麦克风另有 [滚阻模型](rolling.py)，按前一步台面反力和轴向滚动速度施加力与力矩，等效压力中心偏移暂取 0.10 mm。它不指向目标角度，不重设位姿。瞬时被动性检验不能证明离散积分收敛，滚阻、惯量、接触和真实传感器噪声仍需实测校准。
- 机械臂 URDF、碰撞 STL 和原始判据来自 [早期 AUBO 仓库](https://github.com/terrense/aubo-rua-mujoco-bench/tree/3a0ea6003c8d2487e0b31c519880aedf611036a4)，机械臂描述对应 [AuboRobot/aubo_description](https://github.com/AuboRobot/aubo_description/tree/47fa5e02fa873f27f7e812d31f31e3f4cf5e56b1)。[sources.json](rig_data/sources.json) 记录 URDF 和原始网格输入散列。[links.npz](rig_data/links.npz) 缓存了碰撞几何和本地 i10、i5 视觉 DAE 网格。外观与 H 型实体存在差异，公开分发前应核对资产许可。相机模板是两个零偏开发姿态的深度图。
- 保留 `.gitattributes` 对原始字节的约定，尤其是 URDF 和过程判据。需要改变控制或物理设定时，请保存旧代码与证据，在新目录运行并单列结果。
