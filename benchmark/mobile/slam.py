"""Humble SLAM Toolbox test from rendered depth and ideal odometry only. No map prior."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import numpy as np

from .ros import Bridge, NS, TF_REMAP, require_isolation


def run(folder, out):
    import rclpy
    from ament_index_python.packages import get_package_prefix
    from nav_msgs.msg import OccupancyGrid
    from rclpy.qos import DurabilityPolicy, QoSProfile

    samples = []
    for file in sorted(folder.glob("frame_*.npz")):
        with np.load(file) as z:
            samples.append(dict(z))
    if len(samples) < 30:
        raise ValueError("re-export a dense trajectory with --frames 64")
    binary = Path(get_package_prefix("slam_toolbox")) / "lib/slam_toolbox/async_slam_toolbox_node"
    args = [str(binary), *TF_REMAP, "-r", "__ns:=" + NS]
    for topic in ("clock", "scan", "map", "map_metadata"):
        args += ["-r", "/" + topic + ":=" + NS + "/" + topic]
    for param in (
        "use_sim_time:=true",
        "base_frame:=base_link",
        "scan_topic:=" + NS + "/scan",
        "use_map_saver:=false",
        "minimum_time_interval:=0.03",
        "minimum_travel_distance:=0.04",
        "max_laser_range:=2.99",
        "min_laser_range:=0.205",
        "map_update_interval:=0.3",
        "resolution:=0.05",
        "enable_interactive_mode:=false",
    ):
        args += ["-p", param]
    log = Path(os.environ["ROS_LOG_DIR"]) / "slam_probe.log"
    bridge = Bridge(prior=False, scan=True)
    maps = []
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    bridge.node.create_subscription(OccupancyGrid, "map", maps.append, qos)
    with log.open("w") as sink:
        proc = subprocess.Popen(args, stdout=sink, stderr=subprocess.STDOUT)

        def spin(seconds):
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                if proc.poll() is not None:
                    raise RuntimeError(f"SLAM process exited, see {log}")
                rclpy.spin_once(bridge.node, timeout_sec=0.01)

        try:
            deadline = time.monotonic() + 10
            while bridge.scan.get_subscription_count() < 1:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"no SLAM scan subscriber, see {log}")
                spin(0.05)
            spin(0.5)
            for f in samples:
                bridge.send(f)
                spin(0.09)
            spin(1.0)
        finally:
            bridge.close()
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=4.0)
    if not maps:
        raise RuntimeError(f"no SLAM map, see {log}")
    m = maps[-1]
    h, w = m.info.height, m.info.width
    cells = np.asarray(m.data, dtype="i1").reshape(h, w)
    result = dict(
        package="slam_toolbox",
        node=binary.name,
        prior=False,
        depth_frames_sent=len(samples),
        odometry="ideal",
        frame=m.header.frame_id,
        last_update_s=round(m.header.stamp.sec + 1.0e-9 * m.header.stamp.nanosec, 3),
        size_wh=[w, h],
        resolution_m=round(m.info.resolution, 5),
        origin_xy=[m.info.origin.position.x, m.info.origin.position.y],
        free=int((cells == 0).sum()),
        occupied=int((cells > 0).sum()),
        unknown=int((cells < 0).sum()),
    )
    if result["last_update_s"] < float(samples[-1]["time_s"]) - 1.0:
        raise RuntimeError(("map stale", result))
    if min(result["free"], result["occupied"]) < 10:
        raise RuntimeError(("not enough cells", result))
    pixels = np.where(cells[::-1] < 0, 205, np.where(cells[::-1] == 0, 254, 0)).astype("u1")
    out.mkdir(parents=True, exist_ok=False)
    (out / "local.pgm").write_bytes(f"P5\n{w} {h}\n255\n".encode() + pixels.tobytes())
    (out / "result.json").write_bytes((json.dumps(result, indent=2) + "\n").encode("utf8"))
    print(result)


if __name__ == "__main__":
    import rclpy

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frames", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    require_isolation()
    if a.out.exists():
        p.error("choose a fresh output")
    rclpy.init(args=[])
    try:
        run(a.frames, a.out)
    finally:
        rclpy.shutdown()
