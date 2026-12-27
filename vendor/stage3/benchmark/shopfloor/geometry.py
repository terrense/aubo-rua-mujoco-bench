"""Original single-door workshop with free, source-scale RoboTwin parts."""
from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from ..duopilot.station import NAMES, TINT, clip, geometry as source_mesh, info, vec
from ..scenes import _bind
from ..workshop.geometry import BASE, fixture, cell


def key(item):
    if isinstance(item, dict):
        item = item.get("object_id", item.get("id"))
    for short in NAMES:
        if item in (short, info(short)["id"]):
            return short
    raise KeyError(f"Unqualified shopfloor item {item!r}")


@lru_cache(maxsize=len(NAMES))
def resting_roll_deg(short):
    """Choose a reproducible roll frame for nearly round parts, before simulation.

    A round part's exported axes need not correspond to a stable facet. Search
    the faceted shell about its long axis, minimizing the height of the original
    bounding-box centre above a horizontal plane (a geometric COM proxy).
    Retain the source frame for gains below the 0.4 mm spawn clearance.
    """
    v, _, _ = source_mesh(short)
    width, height = np.ptp(v[:, 1:], axis=0)
    if height < 0.95 * width:
        return 0.0
    angles = np.radians(np.linspace(-45.0, 45.0, 901))
    z = np.sin(angles)[:, None] * v[:, 1] + np.cos(angles)[:, None] * v[:, 2]
    low = z.min(axis=1)
    i = int(low.argmax())
    if low[i] - v[:, 2].min() < 0.0004:
        return 0.0
    return float(np.degrees(angles[i]))


@lru_cache(maxsize=len(NAMES))
def geometry(short):
    v, f, edges = source_mesh(short)
    roll = np.radians(resting_roll_deg(short))
    if not roll:
        return v, f, edges
    s, c = np.sin(roll), np.cos(roll)
    v = v @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    v -= (v.max(0) + v.min(0)) / 2
    return v, f, edges


def asset(item):
    """Supply metadata for the legacy initializer, not contact or grasp labels."""
    short = key(item)
    v, _, edges = geometry(short)
    a = info(short)
    groups = []
    div = np.linspace(v[:, 0].min(), v[:, 0].max(), 6)
    for l, r in zip(div, div[1:]):
        y = clip(v, edges, l, r)[:, 1]
        groups.append([float(np.ptp(y)), float((y.min() + y.max()) / 2)])
    return dict(object_id=a["id"], label=a["label"], mass_kg=a["mass_kg"],
                extents=np.ptp(v, axis=0).tolist(), sections=groups, rgba=TINT[short],
                resting_roll_deg=round(resting_roll_deg(short), 2))


@lru_cache(maxsize=len(NAMES))
def _xml(short):
    # Reuse the archived 3-DOF AGV, full AUBO arms, four keys, carrier and cameras.
    # Capture the XML before compiling, so no archived object is needed.
    parser = SimpleNamespace(MjModel=SimpleNamespace(from_xml_string=ET.fromstring))
    make = _bind(cell.model_for, mj=parser, fixture=fixture, START=float(BASE[0]), CARTY=float(BASE[1]))
    root = make({**asset(short), "sections": []})
    meshes = root.find("asset")
    meshes.remove(meshes.find("mesh[@name='source']"))
    body = root.find(".//body[@name='payload']")
    ET.SubElement(root.find("option"), "flag", multiccd="enable")
    for name in ("cart", "tray", "table_B"):
        top = root.find(f".//geom[@name='{name}']")
        top.attrib.update(
            priority="1", condim="6", solref=".010 1", solimp=".88 .95 .002", friction=".85 .004 .0025"
        )
    v, f, edges = geometry(short)
    ET.SubElement(meshes, "mesh", name="surface", vertex=vec(v), face=vec(f), inertia="convex")
    body.find("geom[@name='render_item']").set("mesh", "surface")
    # Same band construction as duopilot, named for the 500 Hz workshop witness.
    bands = int(np.clip(np.ceil(np.ptp(v[:, 0]) / 0.012), 8, 22))
    div = np.linspace(v[:, 0].min(), v[:, 0].max(), bands + 1)
    for n, (l, r) in enumerate(zip(div, div[1:])):
        cloud = np.unique(clip(v, edges, l, r).round(7), axis=0)
        if len(cloud) < 4 or np.linalg.matrix_rank(cloud - cloud[0]) != 3:
            raise ValueError("degenerate shell")
        name = f"slice{n}"
        ET.SubElement(meshes, "mesh", name=name, vertex=vec(cloud), inertia="convex")
        ET.SubElement(body, "geom", name=name, type="mesh", mesh=name, density="500",
                      contype="1", conaffinity="7", group="3", rgba="0 0 0 0")
    return ET.tostring(root, encoding="unicode")


def make_model(item):
    short = key(item)
    m = mj.MjModel.from_xml_string(_xml(short))
    body = m.body("payload")
    scale = info(short)["mass_kg"] / body.mass[0]
    body.mass[:] *= scale
    body.inertia[:] *= scale
    mj.mj_setConst(m, mj.MjData(m))
    if m.neq or m.nq != 31 or m.nu != 20 or m.jnt_type[-1] != mj.mjtJoint.mjJNT_FREE:
        raise ValueError("Unexpected workshop layout or payload constraint")
    for name, index in {"agv_x": 16, "agv_y": 17, "agv_yaw": 18, "belt_x": 19,
                        "button0": 20, "button3": 23, "payload_free": 24}.items():
        if m.jnt_qposadr[m.joint(name).id] != index:
            raise ValueError(f"Unexpected joint order at {name}")
    return m


model = make_model
