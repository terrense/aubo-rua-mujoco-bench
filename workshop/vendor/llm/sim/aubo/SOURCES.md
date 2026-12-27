# 遨博 AUBO i10H 与 i5H 的来源与转换说明

两份标称 URDF 和 14 个连杆网格取自遨博 [AuboRobot/aubo_description](https://github.com/AuboRobot/aubo_description/tree/47fa5e02fa873f27f7e812d31f31e3f4cf5e56b1)，固定版本为 `47fa5e02fa873f27f7e812d31f31e3f4cf5e56b1`。上游 [package.xml](https://github.com/AuboRobot/aubo_description/blob/47fa5e02fa873f27f7e812d31f31e3f4cf5e56b1/package.xml) 声明为 BSD，署名 Allen Liu。具体文件的上游路径、Git 对象标识及 SHA-256 摘要见 [sources.json](sources.json)。

- [i10H 官方 URDF](https://github.com/AuboRobot/aubo_description/blob/47fa5e02fa873f27f7e812d31f31e3f4cf5e56b1/urdf/aubo_i10H.urdf)
- [i5H 官方 URDF](https://github.com/AuboRobot/aubo_description/blob/47fa5e02fa873f27f7e812d31f31e3f4cf5e56b1/urdf/aubo_i5H.urdf)

上游的 `meshes/aubo_i10H/collision` 与 `meshes/aubo_i5H/collision` 是指向 `../aubo_i10/collision/` 与 `../aubo_i5/collision/` 的 Git 符号链接。本地副本已按官方链接展开，便于 Windows 直接读取。链接目标和二进制 STL 均与上游 Git 目录树逐项核验。两臂的运动学和惯性参数仍分别由对应 H 型号的 URDF 读取。

## 转换边界

`build_arm.py` 将固定底座和六个旋转关节加入 MJCF，按米、千克、弧度计算，保留原始关节坐标变换、轴向、角度范围、连杆质量、质心与完整惯性张量。MuJoCo 的 compiler 需指定 `angle="radian"`。工具由调用方接到法兰 `wrist3_Link`。网格采用厂家碰撞 STL，同时用于显示和碰撞。MuJoCo 的普通刚体网格接触使用凸包，配色为实验自定义，未附原厂外观 DAE 和 3DS。

模型采用重力补偿，关节伺服、速度和力矩限制的执行、夹具和碰撞掩码由上层仿真负责。实际机器人出厂 DH 补偿、底座外参、夹具 TCP、伺服响应未校准。本包只用于仿真，不直接发送任何实机指令。
