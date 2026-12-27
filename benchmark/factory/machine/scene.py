"""MJCF for ten small industrial cells. SI units, right handed, +z vertical."""
from math import pi, sin, cos
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

DT = 0.002
SLATE = ".11 .18 .25 1"
BLUE = ".12 .43 .85 1"
GOLD = ".99 .54 .12 1"
GREY = ".67 .73 .8 1"
WHITE = ".88 .91 .95 1"
MINT = ".1 .81 .6 1"
RED = ".93 .18 .17 1"
ICE = ".42 .72 .86 .17"
Y = (0, 1, 0)
Z = (0, 0, 1)
X = (1, 0, 0)


def elem(node, tag, **kw):
    def fmt(v):
        if isinstance(v, (tuple, list)):
            return " ".join(map(str, v))
        return str(v)

    return ET.SubElement(node, tag, {k: fmt(v) for k, v in kw.items() if v is not None})


def part(node, name, pos, half, color=GREY, shape="box", **kw):
    """Only named parts participate in contact. Unnamed meshes are visual hardware."""
    if not name:
        kw.update(contype=0, conaffinity=0)
    return elem(node, "geom", name=name, pos=pos, size=half, rgba=color, type=shape, **kw)


def body(node, name, pos, mass=0.32, inertia=0.0013, gravity=False, **kw):
    b = elem(node, "body", name=name, pos=pos, gravcomp=0 if gravity else 1, **kw)
    elem(b, "inertial", pos=(0, 0, 0), mass=mass, diaginertia=(inertia,) * 3)
    return b


def joint(b, name, axis, limits, turn=False, **kw):
    kw.setdefault("damping", 0.06 if turn else 5)
    return elem(b, "joint", name=name, type="hinge" if turn else "slide", axis=axis, range=limits, **kw)


def drive(root, b, name, axis, limits, turn=False, **kw):
    joint(b, name, axis, limits, turn, **kw)
    elem(
        root.find("actuator"),
        "position",
        joint=name,
        name=name,
        kp=34 if turn else 4500,
        kv=0.37 if turn else 70,
        ctrlrange=limits,
        forcerange=(-4, 4) if turn else (-100, 100),
    )


def carriage(w, x, z, high=0.26):
    part(w, None, (x, 0.085, z), (0.016, 0.017, high / 2), SLATE)
    part(w, None, (x, 0.063, z), (0.005, 0.006, high / 2), GREY)
    part(w, None, (x, 0.083, z + high / 2), (0.023, 0.023, 0.01), BLUE)


def fixture(root, task, p):
    w = root.find("worldbody")
    r, s = p["r"], p["s"]
    if task == "M01":
        # Negative hinge angle raises the leaf at +x. A plunger presses the -x tab.
        part(w, "testpoint", (0.112, 0, 0.104), (0.037, 0.036, 0.008), MINT)
        part(w, None, (0.11, 0, 0.053), (0.06, 0.045, 0.047), SLATE)
        lid = body(w, "spring_cover", (0, 0, 0.218), inertia=0.0019)
        joint(lid, "angle", Y, (-1.47, 0.005), True, stiffness=0.095 + 0.035 * r, damping=0.048)
        part(lid, "cover", (0.064, 0, 0), (0.161, 0.05, 0.006), BLUE)
        part(lid, None, (-0.072, 0, 0.006), (0.024, 0.048, 0.001), GOLD)
        part(w, None, (0, 0, 0.218), (0.013, 0.065), SLATE, "cylinder", euler=(pi / 2, 0, 0))
        part(w, None, (0, 0.06, 0.11), (0.013, 0.008, 0.11), SLATE)
        ram = body(w, "opener", (-0.038 + (r - 0.5) * 0.003, 0, 0.263))
        drive(root, ram, "press", Z, (-0.107, 0))
        part(ram, "toe", (0, 0, 0), (0.01,), GOLD, "sphere")
        part(ram, None, (0, 0, 0.036), (0.007, 0.036), GREY, "cylinder")
        needle = body(w, "needle", (0.112, 0, 0.445))
        drive(root, needle, "probe", Z, (-0.335, 0))
        part(needle, "tip", (0, 0, 0), (0.006,), RED, "sphere")
        part(needle, None, (0, 0, 0.042), (0.005, 0.042), GOLD, "cylinder")
        carriage(w, 0.112, 0.3)
    elif task == "M02":
        part(w, None, (0, 0, 0.085), (0.258, 0.06, 0.029), SLATE)
        for i in (-1, 1):
            part(w, None, (0, i * 0.046, 0.122), (0.258, 0.007, 0.007), GREY)
        drawer = body(w, "drawer", (-0.135, 0, 0.15))
        drive(root, drawer, "drawer", X, (0, 0.281))
        part(drawer, "lug", (0.059, 0, 0.025), (0.012, 0.042, 0.02), GOLD)
        part(drawer, "rail", (0, 0, 0), (0.083, 0.049, 0.012), BLUE)
        part(drawer, "pad", (0, 0, 0.015), (0.017, 0.028, 0.003), MINT)
        bolt = body(w, "bolt", (-0.051, 0, 0.195))
        drive(root, bolt, "bolt", Z, (0, 0.09))
        part(bolt, "pin", (0, 0, 0), (0.01, 0.015, 0.028), RED)
        carriage(w, -0.051, 0.229, 0.16)
        needle = body(w, "depth_gauge", (-0.135 + p["depth"], 0, 0.277))
        drive(root, needle, "gauge", Z, (-0.108, 0))
        part(needle, "gauge", (0, 0, 0), (0.006, 0.007), GREY, "cylinder")
        part(needle, None, (0, 0, 0.036), (0.012, 0.03), GOLD, "cylinder")
        carriage(w, -0.135 + p["depth"], 0.235, 0.17)
    elif task == "M03":
        # Press the radial lug below the flange, rotate, then pull against it.
        part(w, None, (0, 0, 0.055), (0.074, 0.055), SLATE, "cylinder")
        part(w, None, (0, 0, 0.11), (0.045, 0.008), MINT, "cylinder")
        for i in (-1, 1):
            part(
                w, "ear" + str(i), (0, i * 0.066, 0.192 + (r - 0.5) * 0.004), (0.036, 0.035, 0.009), GREY
            )
            part(w, None, (0, i * 0.095, 0.092), (0.032, 0.006, 0.092), SLATE)
        plug = body(w, "plug", (0, 0, 0.255))
        drive(root, plug, "axial", Z, (-0.116, 0.008))
        drive(root, plug, "twist", Z, (-1.7, 1.7), True)
        part(plug, "lug", (0, 0, 0), (0.083, 0.011, 0.01), GOLD)
        part(plug, "spindle", (0, 0, 0.058), (0.018, 0.09), BLUE, "cylinder")
        part(plug, None, (0, 0, 0.155), (0.069, 0.014, 0.014), SLATE)
        part(plug, None, (0.055, 0, 0.166), (0.009, 0.012, 0.006), RED)
        part(w, None, (0, s * 0.107, 0.2), (0.014, 0.01, 0.008), MINT)
    elif task == "M04":
        # Workpiece on a low-friction linear guide, initially off-centre.
        part(w, None, (0, 0, 0.123), (0.25, 0.09, 0.035), SLATE)
        for j in (-1, 1):
            part(w, None, (0, j * 0.082, 0.16), (0.25, 0.009, 0.009), GREY)
        stock = body(w, "stock", (0, 0, 0.206), mass=0.41)
        joint(stock, "offset", X, (-0.119, 0.119), damping=5.2)
        part(stock, "blank", (0, 0, 0), (p["half"], 0.052, 0.04), WHITE)
        part(stock, None, (0, 0, 0.04), (0.003, 0.052, 0.003), MINT)
        for k, i, col in [("left", -1, BLUE), ("right", 1, GOLD)]:
            b = body(w, k, (i * 0.15, 0, 0.206))
            drive(root, b, k, (-i, 0, 0), (0, 0.148))
            part(b, k, (0, 0, 0), (0.012, 0.059, 0.041), col)
            part(b, None, (i * 0.035, 0, -0.022), (0.032, 0.053, 0.022), col)
        part(w, None, (0, -0.086, 0.171), (0.003, 0.012, 0.004), MINT)
    elif task == "M05":
        part(w, None, (0, 0, 0.06), (0.126, 0.08, 0.052), SLATE)
        sample = body(w, "spring_pack", (0, 0, 0.208), mass=0.23)
        joint(sample, "travel", Z, (-0.058, 0), stiffness=p["k"])
        part(sample, "cap", (0, 0, 0), (0.049, 0.009), GOLD, "cylinder")
        part(sample, None, (0, 0, -0.048), (0.009, 0.043), GREY, "cylinder")
        for j in range(5):
            part(w, None, (0, 0, 0.119 + 0.008 * j), (0.025, 0.003), MINT, "cylinder")
        ram = body(w, "ram", (0, 0, 0.281))
        drive(root, ram, "ram", Z, (-0.119, 0))
        part(ram, "anvil", (0, 0, 0), (0.036, 0.012), BLUE, "cylinder")
        part(ram, None, (0, 0, 0.052), (0.019, 0.041), GREY, "cylinder")
        for x in (-0.09, 0.09):
            carriage(w, x, 0.222, 0.28)
        part(w, None, (0, 0.044, 0.367), (0.12, 0.068, 0.016), SLATE)
    elif task == "M06":
        for x in (-0.086, 0.086):
            carriage(w, x, 0.186, 0.32)
        part(w, None, (0, 0.071, 0.135), (0.11, 0.02, 0.058), SLATE)
        cam = body(w, "cam", (0, 0, 0.135), inertia=0.003)
        drive(root, cam, "cam", Y, (-0.1, 2 * pi + 0.1), True)
        part(cam, "eccentric", (0, 0, -p["ecc"]), (0.061, 0.023), BLUE, "cylinder", euler=(pi / 2, 0, 0))
        part(cam, None, (0, 0, 0), (0.011, 0.034), GOLD, "cylinder", euler=(pi / 2, 0, 0))
        part(cam, None, (0, -0.025, -0.061), (0.004, 0.002, 0.018), WHITE)
        shoe = body(w, "follower", (0, 0, 0.135 + 0.061 - p["ecc"] + 0.009), mass=0.11, gravity=True)
        joint(shoe, "lift", Z, (-0.01, 0.086), stiffness=44)
        part(shoe, "shoe", (0, 0, 0), (0.054, 0.027, 0.009), MINT)
        part(shoe, None, (0, 0, 0.065), (0.013, 0.057), GOLD, "cylinder")
        part(w, None, (0, 0.034, 0.278), (0.074, 0.044, 0.018), SLATE)
    elif task == "M07":
        table = body(w, "platen", (0, 0, 0.122), mass=p["weight"], gravity=True)
        joint(table, "platen", Z, (-0.002, 0.196), damping=2.0)
        part(table, "slab", (0, 0, 0), (0.129, 0.068, 0.014), WHITE)
        part(table, None, (0, 0, 0.048), (0.084, 0.046, 0.034), SLATE)
        part(table, None, (0, 0, 0.063), (0.085, 0.047, 0.006), GOLD)
        for i in (-1, 1):
            part(w, "sill" + str(i), (i * 0.093, 0, 0.098), (0.046, 0.07, 0.01), SLATE)
        jack = body(w, "jack", (0, 0, 0.064))
        drive(root, jack, "jack", Z, (0, 0.214))
        part(jack, "head", (0, 0, 0), (0.04, 0.009), BLUE, "cylinder")
        part(jack, None, (0, 0, -0.101), (0.025, 0.097), GREY, "cylinder")

        for k, i in [("west", -1), ("east", 1)]:
            prop = body(w, k, (i * 0.18, 0, 0.226 + p["shelf"]))
            drive(root, prop, k, (-i, 0, 0), (0, 0.096))
            part(prop, k, (0, 0, 0), (0.024, 0.054, 0.012), GOLD)
            part(prop, None, (i * 0.071, 0, 0), (0.052, 0.03, 0.009), SLATE)
    elif task == "M08":
        part(w, None, (0, 0, 0.095), (0.22, 0.077, 0.05), SLATE)
        part(w, "strip", (0, 0, 0.152), (0.207, 0.06, 0.007), GREY)
        for i in range(9):
            part(w, None, (-0.16 + 0.04 * i, -0.068, 0.151), (0.001, 0.009, 0.007), MINT)
        part(w, None, (0, 0.094, 0.29), (0.24, 0.023, 0.022), SLATE)
        tool = body(w, "squeegee", (0, 0, 0.26), mass=0.26 + 0.1 * r)
        drive(root, tool, "sweep", X, (-0.181, 0.181))
        drive(root, tool, "down", Z, (-0.104, 0))
        part(
            tool,
            "blade",
            (0, 0, -0.041),
            (0.011, 0.045),
            GOLD,
            "capsule",
            euler=(pi / 2, 0, 0),
            priority=2,
            friction=".012 .001 .0001",
        )
        part(tool, None, (0, 0, 0.008), (0.032, 0.036, 0.04), BLUE)
        part(tool, None, (0, 0.072, 0.027), (0.041, 0.045, 0.027), BLUE)
    elif task == "M09":
        part(w, None, (0, 0, 0.079), (0.284, 0.07, 0.037), SLATE)
        part(w, None, (0, 0.069, 0.19), (0.088, 0.004, 0.072), GREY)
        part(w, None, (0, 0, 0.261), (0.093, 0.072, 0.006), ICE)
        part(w, None, (0, -0.069, 0.19), (0.088, 0.004, 0.072), ICE)
        load = body(w, "pod", (-0.205, 0, 0.154))
        joint(load, "pod", X, (-0.01, 0.464), damping=2.8)
        part(load, "pod", (0, 0, 0), (0.037, 0.036 + r * 0.013, 0.034), WHITE)
        part(load, None, (0, -0.042, 0), (0.023, 0.002, 0.014), MINT)
        for k, i, col in [("inner", -1, BLUE), ("outer", 1, GOLD)]:
            gate = body(w, k, (i * (0.075 + 0.014 * r), 0, 0.191))
            drive(root, gate, k, Z, (0, 0.128))
            part(gate, k, (0, 0, 0), (0.007, 0.064, 0.072), col)
            part(gate, None, (0, 0, 0.094), (0.012, 0.014, 0.029), SLATE)
        # A shoe constrained along a slot below the moving pod.
        finger = body(w, "shuttle", (-0.205, 0, 0.141))
        drive(root, finger, "shuttle", X, (0, 0.43))
        part(finger, "shoe", (-0.047, 0, 0), (0.009, 0.013, 0.013), RED)
        part(finger, None, (0, 0, -0.032), (0.059, 0.022, 0.012), BLUE)
        for gate in ("inner", "outer"):
            elem(root.find("contact"), "exclude", body1="shuttle", body2=gate)
    elif task == "M10":
        part(w, "pad", (0, 0, 0.061), (0.187, 0.09, 0.032), SLATE)
        load = body(w, "load", (0, 0, 0.106), mass=p["weight"], inertia=0.004, gravity=True)
        joint(load, "hoist", Z, (-0.01, 0.21), damping=2.6)
        joint(load, "roll", Y, (-0.6, 0.6), True, damping=0.035)
        part(load, "bar", (0, 0, 0), (0.153, 0.03, 0.013), GOLD)
        part(load, None, (0, 0, 0.044), (0.079, 0.029, 0.031), WHITE)
        for k, i in [("a", -1), ("b", 1)]:
            winch = body(w, "winch_" + k, (i * 0.126, 0, 0.248))
            drive(root, winch, k, Z, (0, 0.194))
            part(winch, None, (0, 0, 0.01), (0.028, 0.023, 0.029), BLUE)
            part(winch, None, (0, 0, 0.01), (0.016, 0.031), GREY, "cylinder", euler=(pi / 2, 0, 0))
            carriage(w, i * 0.126, 0.263, 0.39)
            elem(winch, "site", name=k + "1", pos=(0, 0, -0.019), size=0.005, rgba=MINT)
            elem(load, "site", name=k + "2", pos=(i * 0.126, 0, 0.014), size=0.005, rgba=MINT)
            cable = elem(
                root.find("tendon"),
                "spatial",
                name=k + "rope",
                width=0.003,
                rgba=GREY,
                stiffness=530,
                damping=4,
                springlength=(0.0, 0.116),
            )
            for a in ("1", "2"):
                elem(cable, "site", site=k + a)


def build(task, seed):
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    rng = np.random.default_rng([int(task[1:]), seed])
    r, u = map(float, rng.random(2))
    s = -1 if u < 0.5 else 1
    p = dict(
        r=r,
        s=s,
        shelf=(r - 0.5) * 0.013,
        force=7 + 5 * r,
        depth=0.17 + 0.068 * r,
        half=0.032 + 0.016 * r,
        gap=0.021 + 0.024 * u,
        k=230 + 180 * r,
        ecc=0.019 + 0.012 * r,
        weight=0.43 + 0.30 * r,
        shift=0.052 * s,
        height=0.112 + 0.045 * u,
    )
    root = ET.Element("mujoco", model=task)
    elem(root, "compiler", angle="radian")
    elem(root, "option", timestep=DT, integrator="implicitfast", gravity=(0, 0, -9.81), cone="elliptic")
    v = elem(root, "visual")
    elem(v, "global", offwidth=1600, offheight=960)
    elem(v, "headlight", ambient=".42 .42 .44", diffuse=".54 .54 .57")
    defaults = elem(root, "default")
    elem(defaults, "geom", friction=".3 .015 .001", solref=".006 1", solimp=".92 .97 .001")
    w = elem(root, "worldbody")
    elem(root, "actuator")
    elem(root, "contact")
    elem(root, "tendon")
    elem(w, "light", pos="-.45 -.48 .9", dir=".4 .43 -.65", diffuse=".46 .46 .46", specular=".2 .2 .2")
    part(w, None, (0, 0, -0.015), (0.56, 0.39, 0.015), ".18 .25 .32 1")
    part(w, None, (0, 0, -0.046), (0.56, 0.39, 0.019), SLATE)
    part(w, None, (0, -0.39, -0.046), (0.56, 0.002, 0.004), MINT)
    for i in range(6):
        part(w, None, (-0.25 + 0.1 * i, -0.155, 0.001), (0.022, 0.003, 0.0007), GOLD)
    fixture(root, task, p)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(model)
    if task == "M04":
        d.joint("offset").qpos[0] = p["shift"]
    if task == "M08":
        d.joint("sweep").qpos[0] = d.actuator("sweep").ctrl[0] = s * (0.173 + 0.007 * r)
    mj.mj_forward(model, d)
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (0, 0, 0.253 if task == "M01" else (0.224 if task == "M10" else 0.206))
    camera.azimuth = 113 if task != "M01" else 65
    camera.elevation = -21 if task != "M03" else -32
    camera.distance = 0.795 if task == "M01" else (0.729 if task == "M10" else 0.695)
    return model, d, p, camera
