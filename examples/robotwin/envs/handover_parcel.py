"""RoboTwin 2.0 双臂递送示例，放入 envs/handover_parcel.py。

复用 handover_block.play_once()，不需要遥操作。为新任务另配指令和步数上限。
指令建议“用靠近红色包裹的手拿起它，在空中交给另一只手，竖直放在蓝垫上并松开双手。”
check_success 只验终态。正式交接评测还要逐物理步核验两手持物历史。
本示例未在 RoboTwin 中跑过，需在目标仿真机上验证两个方向的规划、接触和回放。
"""

import numpy as np
import sapien

from .handover_block import handover_block
from .utils import create_box


class handover_parcel(handover_block):
    def load_actors(self):
        # 基类按 episode seed 设置 np.random。台面世界高度已经包含 table_z_bias。
        # 传 self.scene 给 create_box，避免再加一次高度偏移。下列长度均为米。
        table_z = float(self.table.get_pose().p[2])
        side = int(np.random.choice([-1, 1]))
        self.receiver = "right" if side < 0 else "left"
        width, height = [(0.05, 0.18), (0.055, 0.20), (0.06, 0.20)][np.random.randint(3)]
        self.parcel_half = (width / 2, width / 2, height / 2)
        self.pad_half = (0.05, 0.05, 0.005)

        # 反向场景同时镜像初始偏航。四元数按 w, x, y, z 排列。
        u = np.random.uniform
        yaw = -side * (np.pi / 8 + u(-0.15, 0.15))
        start = sapien.Pose(
            [side * u(0.12, 0.22), u(0.04, 0.18), table_z + height / 2 + 0.002],
            [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)],
        )
        # long 提供上段抓取姿态 0–3、下段 4–7 和底心功能点 0。
        # 换已标注资产可用 create_actor(self.scene, start, modelname=..., model_id=...,
        # convex=True)。先核对 model_data*.json 的局部轴、原点和标注，按需重排
        # 接触帧与功能帧，并重算初始高度、接力高度和底面判据，勿照搬编号。
        self.box = create_box(
            self.scene, start, self.parcel_half, color=(1, 0, 0), name="box", boxtype="long"
        )
        pad = sapien.Pose([-side * u(0.13, 0.22), u(0.15, 0.20), table_z + self.pad_half[2]])
        self.target_box = create_box(
            self.scene, pad, self.pad_half, color=(0, 0, 1), is_static=True, name="target_box"
        )
        for obj in (self.box, self.target_box):
            self.add_prohibit_area(obj, padding=0.10)

        # 父类按包裹 X 的正负选递出臂。交接目标是包裹底心，保持中心在台面上方约 26 cm。
        self.block_middle_pose = [
            u(-0.015, 0.015), u(-0.01, 0.01), table_z + 0.26 - height / 2 + u(-0.01, 0.01),
            0, 1, 0, 0,
        ]

    def check_success(self):
        # 目标垫水平且无偏航。检查底面四角的投影都在垫内，防止中心到位但严重悬边。
        bottom = self.box.get_functional_point(0, "pose").p
        pad_top = self.target_box.get_functional_point(1, "pose").p
        delta = np.abs(bottom - pad_top)
        rotation = self.box.get_pose().to_transformation_matrix()[:3, :3]
        half_extent = np.abs(rotation[:2, :2]) @ self.parcel_half[:2]
        return bool(
            rotation[2, 2] > np.cos(np.deg2rad(8))
            and np.all(delta[:2] + half_extent <= self.pad_half[:2])
            and delta[2] < 0.005
            and self.check_actors_contact(self.box.get_name(), self.target_box.get_name())
            and self.is_left_gripper_open()
            and self.is_right_gripper_open()
        )
