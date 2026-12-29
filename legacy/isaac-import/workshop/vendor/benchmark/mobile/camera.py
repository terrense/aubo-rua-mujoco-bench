"""D435i-style ideal pinhole camera and inertial frame, attached to the cart."""
from xml.etree.ElementTree import SubElement
import math

PITCH = math.radians(9)
CAMERA = "d435i"
MOUNT = (0.238, 0.0, 0.296)  # offset from base_link at the floor
FOV_Y = 58.0


def attach_camera(car):
    """Insert MJCF elements without changing actuator addresses, inertia, or collisions."""
    if car.find("camera[@name='d435i']") is not None:
        raise ValueError("d435i already installed")
    c, s = math.cos(PITCH), math.sin(PITCH)

    def fixed(kind, pos, size, color):
        SubElement(
            car,
            "geom",
            type=kind,
            pos=pos,
            size=size,
            rgba=color,
            contype="0",
            conaffinity="0",
            mass="0",
        )

    fixed("box", ".221 0 -.137", ".013 .052 .014", ".76 .79 .81 1")
    fixed("box", ".235 0 -.137", ".002 .048 .012", ".055 .065 .08 1")
    for y in ("-.034", ".034", "0"):
        fixed("sphere", f".236 {y} -.137", ".005", ".08 .48 .65 1")
    SubElement(
        car, "camera", name=CAMERA, pos=".238 0 -.137", xyaxes=f"0 -1 0 {s} 0 {c}", fovy=str(FOV_Y)
    )
    SubElement(car, "site", name="d435i_imu", pos=".238 0 -.137", size=".001", rgba="0 0 0 0")
