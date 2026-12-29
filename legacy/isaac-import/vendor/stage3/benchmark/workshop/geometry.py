"""One MJCF for the single-door shop, 3-DOF AGV, arms, four buttons and bidirectional tray."""
from copy import deepcopy
import numpy as np
from ..scenes import line_cell as cell, ITEMS, _bind
from .. import mobile

RETURN = ((-0.176, -0.262, 0.742), (0.265, -0.247, 0.742))
KEYS = (*cell.BTN, *RETURN)
BASE = np.array([-3.88, -1.65, 0.0])
PARK = np.array([cell.PICK, cell.CARTY, 0.0])
SKY = ".81 .87 .91 1"
IRON = ".13 .21 .30 1"
SIGNAL = ".97 .63 .11 1"
ACCENT = ".16 .69 .76 1"
GREY = ".46 .56 .66 1"


def fixture(root):
    cell.fixture(root)
    w = root.find("worldbody")
    motors = root.find("actuator")

    def solid(name, pos, half, color):
        return cell.box(w, pos, half, color, name=name, contype=1, conaffinity=7)

    def trim(pos, half, color=IRON):
        return cell.decor(w, pos, half, color)

    # Inside footprint 7 x 6 m. The only opening is x=-4, -2.45<y<-.85.
    for name, pos, h in [
        ("north", (-0.5, 3.06, 2.5), (3.62, 0.06, 2.5)),
        ("south", (-0.5, -3.06, 2.5), (3.62, 0.06, 2.5)),
        ("east", (3.06, 0, 2.5), (0.06, 3, 2.5)),
        ("west_a", (-4.06, -2.725, 2.5), (0.06, 0.275, 2.5)),
        ("west_b", (-4.06, 1.075, 2.5), (0.06, 1.925, 2.5)),
        ("lintel", (-4.06, -1.65, 3.75), (0.06, 0.8, 1.25)),
    ]:
        solid("wall_" + name, pos, h, SKY)
    for y in (-2.49, -0.81):
        trim((-3.99, y, 1.25), (0.055, 0.04, 1.25), SIGNAL)
        for k in range(6):
            trim((-3.93, y, 0.1 + 0.22 * k), (0.008, 0.04, 0.052))
    trim((-3.99, -1.65, 2.55), (0.05, 0.88, 0.05), IRON)
    trim((-3.93, -1.65, 2.54), (0.02, 0.32, 0.025), ACCENT)
    for y, h in [(-2.725, 0.275), (1.075, 1.925)]:
        trim((-3.994, y, 0.33), (0.006, h, 0.33), IRON)
        trim((-3.993, y, 0.7), (0.007, h, 0.024), ACCENT)
    for side in (-1, 1):
        trim((-0.5, side * 2.994, 0.33), (3.5, 0.006, 0.33), IRON)
        trim((-0.5, side * 2.993, 0.7), (3.5, 0.007, 0.024), ACCENT)
        for i in range(7):
            trim((-3.6 + i, side * 2.98, 2.5), (0.019, 0.018, 2.48), GREY)
    trim((2.99, 0, 0.33), (0.01, 3, 0.33), IRON)
    trim((2.99, 0, 0.7), (0.01, 3, 0.024), ACCENT)
    # A physical, collidable electrical enclosure obstructs a straight path.
    x, y, hx, hy, h = mobile.CABINET
    solid("control_cabinet", (x, y, h / 2), (hx, hy, h / 2), GREY)
    trim((x, y, h + 0.012), (hx, hy, 0.012), IRON)
    for sign in (-1, 1):
        trim((x + sign * 0.17, y, h + 0.026), (0.151, hy - 0.035, 0.003), ".26 .36 .43 1")
        for j in range(9):
            trim((x + sign * 0.17, y - 0.29 + j * 0.073, h + 0.032), (0.10, 0.018, 0.003))
        trim((x + sign * (hx + 0.005), y, 0.55), (0.005, hy - 0.045, 0.505), SKY)
        trim((x + sign * (hx + 0.014), y, 0.925), (0.012, 0.34, 0.05), IRON)
        for k in range(3):
            trim((x + sign * (hx + 0.03), y + 0.14 * k - 0.14, 0.926), (0.006, 0.028, 0.024), ACCENT)
    for k in range(13):
        trim((-3.88 + 0.24 * k, -2.46, 0.001), (0.072, 0.014, 0.001), SIGNAL)
    for y in (1.08, 1.18):
        trim((0, y, 0.001), (1.27, 0.008, 0.001), SIGNAL)
    for k in range(8):
        trim((1.36, -0.64 + k * 0.211, 0.001), (0.014, 0.066, 0.001), SIGNAL)
    car = w.find("body[@name='agv']")
    car.set("pos", cell.vec([*BASE[:2], cell.CARTZ]))
    car.find("joint").set("range", "-.25 4.5")
    cell.elem(car, "joint", name="agv_y", type="slide", axis=[0, 1, 0], range=[-1.4, 4.5], damping=14)
    cell.elem(car, "joint", name="agv_yaw", type="hinge", axis=[0, 0, 1], damping=2)
    for i, (name, kp, kv) in enumerate([("agv_y", 16500, 680), ("agv_yaw", 850, 33)]):
        motors.insert(
            17 + i, cell.ET.Element("position", name=name + "_motor", joint=name, kp=str(kp), kv=str(kv))
        )
    mobile.attach_camera(car)
    # Extra pair. Both spring-loaded cyan controls require measured finger contact.
    for i, (x, y, z) in enumerate(RETURN):
        solid("back_console" + str(i), (x, y, z - 0.088), (0.077, 0.071, 0.044), ACCENT)
        trim((x, y, 0.315), (0.038, 0.04, 0.315), IRON)
        pl = deepcopy(w.find("body[@name='push" + str(i) + "']"))
        pl.set("pos", cell.vec([x, y, z]))
        pl.set("name", "push" + str(i + 2))
        pl.find("joint").set("name", "button" + str(i + 2))
        pl.find("geom").set("name", "cap" + str(i + 2))
        pl.findall("geom")[-1].set("rgba", ".015 .52 .85 1")
        w.append(pl)
        # Separate red stack light on both consoles.
        lx = cell.BTN[i][0] + (-0.102 if i == 0 else 0.102)
        cell.elem(
            w,
            "geom",
            type="cylinder",
            name="alert" + str(i),
            pos=[lx, y, 0.893],
            size=[0.032, 0.038],
            rgba=".30 .04 .045 1",
            contype=0,
            conaffinity=0,
        )
        cell.elem(
            w,
            "geom",
            type="cylinder",
            pos=[lx, y, 0.935],
            size=[0.033, 0.006],
            rgba=IRON,
            contype=0,
            conaffinity=0,
        )
    w.find("camera[@name='wide']").set("pos", "-.77 -2.91 2.16")
    w.find("camera[@name='wide']").set("fovy", "42")
    cell.elem(w, "camera", name="shop", pos=[-0.5, 0.0, 7.38], xyaxes="1 0 0 0 1 0", fovy=48)
    cell.elem(w, "camera", name="aisle", pos=[-1.9, -0.82, 4.94], xyaxes="1 0 0 0 .994 .108", fovy=49)
    cell.elem(
        w,
        "light",
        pos=[-2.9, -1.0, 3.85],
        dir=[0.05, 0.05, -1],
        diffuse=[0.43, 0.46, 0.48],
        castshadow="false",
    )
    root.find("visual/map").set("znear", ".002")
    root.find("asset/texture[@name='floor']").set("rgb1", ".24 .31 .38")


def model(item):
    maker = _bind(cell.model_for, fixture=fixture, START=float(BASE[0]), CARTY=float(BASE[1]))
    m = maker(item if isinstance(item, dict) else ITEMS[item])
    for key, n in (
        ("agv_x", 16),
        ("agv_y", 17),
        ("agv_yaw", 18),
        ("belt_x", 19),
        ("button0", 20),
        ("button3", 23),
        ("payload_free", 24),
    ):
        if int(m.jnt_qposadr[m.joint(key).id]) != n:
            raise ValueError("unexpected workcell joint layout: " + key)
    return m
