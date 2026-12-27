"""Exercise ROS 2 Humble DDS and request a real NavFn plan. No hardware publishers."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import numpy as np

from .ros import Bridge, NS, TF_REMAP, require_isolation
from .navigation import START, APPROACH, GRID, PADDING, clearance


def probe(folder, plan):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data, DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import PointCloud2, Imu, Image, CameraInfo
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry, OccupancyGrid
    from rosgraph_msgs.msg import Clock
    from tf2_msgs.msg import TFMessage

    with np.load(folder / "frame_00.npz") as z:
        f = dict(z)
    b = Bridge(guard=plan)
    node = rclpy.create_node("navigation_probe", namespace=NS)
    ack = {}
    sticky = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    for topic, kind, qos in [
        ("tf_static", TFMessage, sticky),
        ("tf", TFMessage, 10),
        ("clock", Clock, 10),
        ("odom", Odometry, 10),
        ("map", OccupancyGrid, sticky),
        ("prior_points", PointCloud2, sticky),
        ("imu/data_raw", Imu, qos_profile_sensor_data),
        ("camera/color/image_raw", Image, qos_profile_sensor_data),
        ("camera/depth/image_rect_raw", Image, qos_profile_sensor_data),
        ("camera/depth/points", PointCloud2, qos_profile_sensor_data),
        ("camera/color/camera_info", CameraInfo, qos_profile_sensor_data),
        ("camera/depth/camera_info", CameraInfo, qos_profile_sensor_data),
    ]:
        node.create_subscription(kind, topic, lambda m, k=topic: ack.__setitem__(k, m), qos)
    tx = node.create_publisher(Twist, "cmd_vel", 1)
    try:
        start = time.monotonic()
        expected = np.array([0.11, 0.025, 0.017])
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = expected.tolist()
        while time.monotonic() - start < 12.0:
            b.send(f)
            tx.publish(msg)
            for _ in range(24):
                rclpy.spin_once(node, timeout_sec=0.002)
            rclpy.spin_once(b.node, timeout_sec=0.01)
            if len(ack) == 12 and np.allclose(b.command(0.0), expected):
                break
        if len(ack) != 12 or not np.allclose(b.command(0.0), expected):
            raise RuntimeError(("DDS roundtrip failed", sorted(ack), b.command(0.0)))
        if ack["camera/color/image_raw"].data.tobytes() != f["rgb"].tobytes():
            raise RuntimeError("RGB changed on transport")
        if ack["camera/depth/image_rect_raw"].data.tobytes() != f["depth_m"].tobytes():
            raise RuntimeError("depth changed on transport")
        command = b.command(0.0)
        time.sleep(0.315)
        if np.any(b.command(0.0)):
            raise RuntimeError("stale command accepted")
        result = dict(
            ros_distro=os.environ.get("ROS_DISTRO"),
            local_only=True,
            rmw=rclpy.get_rmw_implementation_identifier(),
            namespace=NS,
            verified_topics=sorted(ack),
            control_topic="cmd_vel",
            test_cmd_vel=command.tolist(),
            stale_command_held=False,
            byte_exact_image=True,
            byte_exact_depth=True,
            points=ack["camera/depth/points"].width,
            prior_points=ack["prior_points"].width,
            imu_z=float(ack["imu/data_raw"].linear_acceleration.z),
        )
        print("DDS", result, flush=True)
        if plan:
            client = rclpy.create_node("planner_probe", namespace=NS)
            try:
                result["nav2"] = nav2(client, b, f)
            finally:
                client.destroy_node()
        return result
    finally:
        b.close()
        node.destroy_node()


def nav2(node, b, f):
    import rclpy
    from rclpy.action import ActionClient
    from nav2_msgs.action import ComputePathToPose
    from lifecycle_msgs.srv import ChangeState
    from lifecycle_msgs.msg import Transition
    from ament_index_python.packages import get_package_prefix

    server = Path(get_package_prefix("nav2_planner")) / "lib/nav2_planner/planner_server"
    cfg = Path(__file__).with_name("nav2.yaml")
    args = [str(server), *TF_REMAP, "-r", "__ns:=" + NS, "--params-file", str(cfg.resolve())]
    log = Path(os.environ.get("ROS_LOG_DIR", ".")) / "planner_probe.log"

    def drive_until(done, what, timeout=15.0):
        start = time.monotonic()
        while not done():
            if proc.poll() is not None or time.monotonic() - start > timeout:
                raise RuntimeError("planner stopped or timed out at " + what + "; see " + str(log))
            # Restamp the doorway pose to keep the stationary test TF available.
            b.send(
                dict(
                    time_s=node.get_clock().now().nanoseconds * 1e-9,
                    **{k: f[k] for k in ("odom", "twist", "accel_m_s2", "gyro_rad_s")},
                )
            )
            rclpy.spin_once(node, timeout_sec=0.025)

    with log.open("w") as sink:
        proc = subprocess.Popen(args, stdout=sink, stderr=subprocess.STDOUT)
        try:
            c = node.create_client(ChangeState, "planner_server/change_state")
            drive_until(c.service_is_ready, "discover planner")
            time.sleep(0.5)
            for k in [Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE]:
                request = ChangeState.Request()
                request.transition.id = k
                future = c.call_async(request)
                drive_until(future.done, "transition " + str(k))
                if not future.result().success:
                    raise RuntimeError("lifecycle transition failed")
            client = ActionClient(node, ComputePathToPose, "compute_path_to_pose")
            drive_until(client.server_is_ready, "discover action")
            goal = ComputePathToPose.Goal()
            goal.use_start = True
            goal.planner_id = "GridBased"
            for p, values in [(goal.start, START), (goal.goal, APPROACH)]:
                p.header.frame_id = "map"
                p.pose.position.x, p.pose.position.y = values[:2]
                p.pose.orientation.w = 1.0
            response = client.send_goal_async(goal)
            drive_until(response.done, "goal acceptance")
            handle = response.result()
            if not handle.accepted:
                raise RuntimeError("Nav2 goal rejected")
            result = handle.get_result_async()
            drive_until(result.done, "planning")
            poses = result.result().result.path.poses
            xy = [(p.pose.position.x, p.pose.position.y) for p in poses]
            if len(xy) < 2 or np.linalg.norm(np.array(xy[-1]) - APPROACH[:2]) > 0.08:
                raise RuntimeError("no usable Nav2 plan")
            points = np.asarray(xy)
            sampled = np.vstack([np.linspace(a, d, 8) for a, d in zip(points, points[1:])])
            margins = [clearance(p) for p in sampled]
            if min(margins) < 0.010:
                raise RuntimeError(
                    f"Nav2 proposed an unsafe path (margin {min(margins)} at {sampled[np.argmin(margins)]})"
                )
            output = dict(
                planner="nav2_navfn_planner/NavfnPlanner",
                use_astar=True,
                configuration="preinflated",
                padding_m=PADDING + GRID,
                poses=len(xy),
                frame="map",
                length_m=float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
                min_margin_m=min(margins),
                path_m=xy,
            )
            print("Nav2", len(xy), "points; min clearance", min(margins), flush=True)
            return output
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=4.0)


if __name__ == "__main__":
    import rclpy

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--nav2", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    require_isolation()
    if a.out.exists():
        p.error("choose a fresh output")
    rclpy.init(args=[])
    try:
        result = probe(a.data, a.nav2)
        a.out.write_bytes((json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf8"))
    finally:
        rclpy.shutdown()
