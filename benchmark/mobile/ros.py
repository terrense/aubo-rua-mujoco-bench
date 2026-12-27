"""Optional ROS 2 interfaces. No physical robot transport. Defaults to a self-contained localhost domain."""
import argparse
import math
import os
from pathlib import Path
import time
import numpy as np

from .navigation import START, GRID, ORIGIN, PADDING, WALLS, clearance, inflate, occupancy, prior_points
from .sensors import MOUNT, OPTICAL_XYZW, backproject, clip_twist, kinematics, horizontal_scan

NS = "/aubo_bench_sim"
TF_REMAP = ["--ros-args", "-r", "/tf:=" + NS + "/tf", "-r", "/tf_static:=" + NS + "/tf_static"]
SIM_DOMAIN = "67"


def require_isolation():
    if os.getenv("ROS_DOMAIN_ID") != SIM_DOMAIN or os.getenv("ROS_LOCALHOST_ONLY") != "1":
        raise RuntimeError("simulation only: set ROS_DOMAIN_ID=67 and ROS_LOCALHOST_ONLY=1")


def stamp_at(t):
    from builtin_interfaces.msg import Time

    secs, ns = divmod(round(1e9 * float(t)), 10 ** 9)
    return Time(sec=secs, nanosec=ns)


def xyz(obj, v):
    obj.x, obj.y, obj.z = map(float, v)


def quaternion(q, v):
    q.x, q.y, q.z, q.w = map(float, v)


def transform(parent, child, pos, rotation, stamp):
    from geometry_msgs.msg import TransformStamped

    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = parent, child
    t.header.stamp = stamp
    xyz(t.transform.translation, pos)
    quaternion(t.transform.rotation, rotation)
    return t


def point_msg(cloud, frame, stamp):
    from sensor_msgs.msg import PointCloud2, PointField

    p = PointCloud2()
    p.header.frame_id, p.header.stamp = frame, stamp
    p.width, p.height = len(cloud), 1
    p.fields = [
        PointField(name=k, offset=4 * i, datatype=PointField.FLOAT32, count=1)
        for i, k in enumerate("xyz")
    ]
    p.point_step = 12
    p.row_step = p.point_step * p.width
    p.data = np.asarray(cloud, dtype="<f4").tobytes()
    p.is_dense = True
    return p


class Bridge:
    """ROS topics for a simulated AGV. No command publisher or device API."""

    def __init__(self, *, prior=True, guard=False, stamped=False, scan=False):
        require_isolation()
        import rclpy
        from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
        from sensor_msgs.msg import Image, CameraInfo, PointCloud2, Imu, LaserScan
        from nav_msgs.msg import Odometry, OccupancyGrid
        from rosgraph_msgs.msg import Clock
        from geometry_msgs.msg import Twist, TwistStamped
        from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster

        n = self.node = rclpy.create_node("mobile_benchmark_bridge", namespace=NS, cli_args=TF_REMAP)
        self.tf = TransformBroadcaster(n)
        self.static = StaticTransformBroadcaster(n)
        self.clock = n.create_publisher(Clock, "clock", 10)
        self.odom = n.create_publisher(Odometry, "odom", 10)
        self.imu = n.create_publisher(Imu, "imu/data_raw", qos_profile_sensor_data)
        self.scan = n.create_publisher(LaserScan, "scan", qos_profile_sensor_data) if scan else None
        self.points = n.create_publisher(PointCloud2, "camera/depth/points", qos_profile_sensor_data)
        self.rgb = n.create_publisher(Image, "camera/color/image_raw", qos_profile_sensor_data)
        self.depth = n.create_publisher(Image, "camera/depth/image_rect_raw", qos_profile_sensor_data)
        self.info = [
            n.create_publisher(CameraInfo, "camera/" + c + "/camera_info", qos_profile_sensor_data)
            for c in ("color", "depth")
        ]
        self.velocity = np.zeros(3)
        self.received = -math.inf
        self.valid_commands = 0
        self.stamped = stamped
        self.last_sim_time = 0.0
        self.cmd = n.create_subscription(TwistStamped if stamped else Twist, "cmd_vel", self.ingest, 1)
        static = [
            transform("base_link", "d435i_optical_frame", MOUNT, OPTICAL_XYZW, stamp_at(0)),
            transform("base_link", "d435i_imu", MOUNT, [0.0, 0.0, 0.0, 1.0], stamp_at(0)),
        ]
        if prior:
            static.append(transform("map", "odom", (*START[:2], 0.0), [0.0, 0.0, 0.0, 1.0], stamp_at(0)))
            stable = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.map = n.create_publisher(OccupancyGrid, "map", stable)
            self.map_cloud = n.create_publisher(PointCloud2, "prior_points", stable)
            p = prior_points()
            self.map_cloud.publish(point_msg(p, "map", stamp_at(0)))
            grid = occupancy(p)
            if guard:
                # NavFn interpolates between cell centres. Reserve one extra cell at corners.
                grid = inflate(grid, padding=PADDING + GRID)
            msg = OccupancyGrid()
            msg.header.frame_id = "map"
            msg.info.resolution = GRID
            msg.info.height, msg.info.width = grid.shape
            xyz(msg.info.origin.position, (*ORIGIN, 0.0))
            msg.info.origin.orientation.w = 1.0
            msg.data = (grid.astype("i1") * 100).ravel().tolist()
            self.map.publish(msg)
        self.static.sendTransform(static)

    def ingest(self, message):
        msg = message.twist if self.stamped else message
        self.received = -math.inf
        if self.stamped:
            if message.header.frame_id not in ("", "base_link"):
                return
            s = message.header.stamp
            if not -0.05 <= self.last_sim_time - (s.sec + s.nanosec * 1e-9) <= 0.30:
                return
        self.velocity[:] = msg.linear.x, msg.linear.y, msg.angular.z
        if np.all(np.isfinite(self.velocity)):
            self.received = time.monotonic()
            self.valid_commands += 1

    def command(self, yaw):
        if time.monotonic() - self.received > 0.30:
            return np.zeros(3)
        return clip_twist(self.velocity, yaw)

    def send(self, f):
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Imu, Image, CameraInfo
        from nav_msgs.msg import Odometry

        self.last_sim_time = float(f["time_s"])
        stamp = stamp_at(self.last_sim_time)
        self.clock.publish(Clock(clock=stamp))
        x, y, a = f["odom"]
        pos = (x, y, 0.0)
        rot = (0.0, 0.0, math.sin(a * 0.5), math.cos(a * 0.5))
        self.tf.sendTransform(transform("odom", "base_link", pos, rot, stamp))
        od = Odometry()
        od.header.frame_id, od.child_frame_id, od.header.stamp = "odom", "base_link", stamp
        xyz(od.pose.pose.position, pos)
        quaternion(od.pose.pose.orientation, rot)
        xyz(od.twist.twist.linear, (*f["twist"][:2], 0.0))
        od.twist.twist.angular.z = float(f["twist"][2])
        self.odom.publish(od)
        im = Imu()
        im.header.frame_id, im.header.stamp = "d435i_imu", stamp
        im.orientation_covariance[0] = -1.0
        xyz(im.linear_acceleration, f["accel_m_s2"])
        xyz(im.angular_velocity, f["gyro_rad_s"])
        self.imu.publish(im)
        if "rgb" not in f:
            return
        height, width = f["depth_m"].shape
        frame = "d435i_optical_frame"
        info = CameraInfo()
        info.header.frame_id, info.header.stamp = frame, stamp
        info.height, info.width = height, width
        info.k = f["K"].astype("f8").ravel().tolist()
        info.r = np.eye(3).ravel().tolist()
        info.p = np.column_stack([f["K"], np.zeros(3)]).ravel().tolist()
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        for pub in self.info:
            pub.publish(info)
        for pub, key, encoding, dtype in [
            (self.rgb, "rgb", "rgb8", "u1"),
            (self.depth, "depth_m", "32FC1", "<f4"),
        ]:
            image = Image()
            image.header = info.header
            image.height, image.width = height, width
            image.encoding = encoding
            buf = np.ascontiguousarray(f[key], dtype=dtype)
            image.step = buf.strides[0]
            image.data = buf.tobytes()
            pub.publish(image)
        self.points.publish(point_msg(backproject(f["depth_m"], f["K"], 2), frame, stamp))
        if self.scan is not None:
            from sensor_msgs.msg import LaserScan

            limit, dist = horizontal_scan(f["depth_m"], f["K"])
            scan = LaserScan()
            scan.header.frame_id, scan.header.stamp = "d435i_imu", stamp
            scan.angle_min, scan.angle_max = -limit, limit
            scan.angle_increment = 2 * limit / (len(dist) - 1)
            scan.range_min, scan.range_max = 0.2, 3.0
            scan.ranges = dist.tolist()
            self.scan.publish(scan)

    def close(self):
        self.node.destroy_node()


def replay(b, folder):
    import rclpy

    frames = {}
    for file in sorted(folder.glob("frame_*.npz")):
        with np.load(file) as z:
            frames[float(z["time_s"])] = dict(z)
    with np.load(folder / "odometry_imu.npz") as z:
        series = dict(z)
    start = time.monotonic()
    for i, t in enumerate(series["time_s"]):
        f = frames.get(float(t)) or {k: v[i] for k, v in series.items()}
        b.send(f)
        rclpy.spin_once(b.node, timeout_sec=0.0)
        time.sleep(max(0.0, start + float(t - series["time_s"][0]) - time.monotonic()))


def simulate(b, seconds):
    """Simulated controller endpoint only. Requires ROS and MuJoCo in a single Python environment."""
    import rclpy
    from ..workshop.cell import Workcell
    from .sensors import Camera

    w = Workcell("018_microphone", 0, "clean")
    prev = w.d.qvel[16:19].copy()
    with Camera(w.m) as camera:
        for i in range(round(seconds / 0.02)):
            start = time.monotonic()
            q, v = w.d.qpos, w.d.qvel
            acc = (v[16:19] - prev) / 0.02
            prev = v[16:19].copy()
            if i % 5 == 0:
                f = camera.observe(w.d.time, q, v, acc)
            else:
                f = dict(time_s=w.d.time, **kinematics(q[16:19], prev, acc))
            b.send(f)
            rclpy.spin_once(b.node, timeout_sec=0.0)
            u = b.command(w.pose[2])
            next_pose = w.pose + 0.02 * u
            if next_pose[0] < WALLS[0] or clearance(next_pose) < 0.01 or w.errors:
                u = np.zeros(3)
            w.drive(u)
            time.sleep(max(0.0, 0.02 - (time.monotonic() - start)))
    print("stop pose", w.pose, "parked", w.parked(), "errors", w.errors)


def main():
    import rclpy

    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--simulate", type=float, metavar="SECONDS")
    p.add_argument("--no-prior", action="store_true", help="omit map and map->odom for a SLAM provider")
    p.add_argument("--stamped", action="store_true", help="TwistStamped for newer controllers")
    p.add_argument("--scan", action="store_true", help="project optical depth onto a level scan")
    a = p.parse_args()
    require_isolation()
    rclpy.init(args=[])
    b = Bridge(prior=not a.no_prior, stamped=a.stamped, scan=a.scan)
    try:
        if a.replay:
            replay(b, a.replay)
        else:
            simulate(b, a.simulate)
    finally:
        b.close()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
