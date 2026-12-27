"""MuJoCo-only pilot. Both six-axis arms and finger servos come from the archived AUBO cell.
Re-use its fixture builder without changing any of the frozen benchmark files.
"""
from __future__ import annotations
from functools import lru_cache
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from benchmark.scenes import _bind, oldcell as cell
from benchmark.factory.assets import catalog, surface_mesh

# Dimensions measured on the GLB variant from factory/assets/provenance.json,
# before the 68 mm cassette normalisation, using model_data*.json scale (or 1).
# The IDs and dimensions are the only inputs specific to this pilot besides tint.
SIZE_MM = {
    "018": (45.642643, 45.619814, 153.829589),
    "020": (28.152833, 152.489198, 111.521913),
    "079": (193.493187, 20.842627, 47.981365),
    "038": (68.640374, 121.562817, 65.311301),
    "001": (75.643547, 254.668923, 75.318736),
}
TINT = dict(
    zip(SIZE_MM, (".25 .31 .4 1", ".78 .33 .11 1", ".16 .21 .33 1", ".87 .88 .66 1", ".11 .63 .67 1"))
)
NAMES = tuple(SIZE_MM)
DT = cell.DT
Z = cell.Z
ARMS = cell.ARMS


def info(short):
    if short not in SIZE_MM:
        raise KeyError("Unqualified pilot item " + short)
    return next(a for a in catalog() if a["id"].startswith(short + "_"))


@lru_cache(None)
def geometry(short):
    v, f = surface_mesh(info(short)["id"])
    span = np.array(SIZE_MM[short]) / 1000
    v *= span / np.ptp(v, axis=0)
    order = np.eye(3)[np.argsort(-span)]
    if np.linalg.det(order) < 0:
        order[1] *= -1
    v = (v - (v.max(0) + v.min(0)) * 0.5) @ order.T
    edges = np.unique(np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    return v, f, edges


def clip(v, edges, lo, hi):
    """Exact X slab intersections, including triangles with all vertices outside."""
    a, b = v[edges[:, 0]], v[edges[:, 1]]
    pts = [v[(v[:, 0] >= lo) & (v[:, 0] <= hi)]]
    for x in (lo, hi):
        cuts = (a[:, 0] - x) * (b[:, 0] - x) < 0
        u, d = a[cuts], b[cuts] - a[cuts]
        pts.append(u + d * ((x - u[:, :1]) / d[:, :1]))
    return np.concatenate(pts)


def _xml():
    # Only extract the robot and workstation MJCF. Never compile a dummy payload.
    parser = SimpleNamespace(MjModel=SimpleNamespace(from_xml_string=ET.fromstring))
    template = dict(extents=[0.1, 0.04, 0.04], object_id="unused", sections=[], rgba="0 0 0 0")
    root = _bind(cell.model_for, mj=parser)(template)
    asset = root.find("asset")
    asset.remove(asset.find("mesh[@name='source']"))
    body = root.find(".//body[@name='payload']")
    body.remove(body.find("geom[@name='render_item']"))
    return root, asset, body


def vec(a):
    return " ".join(map(str, np.ravel(a)))


def model_for(short):
    root, asset, body = _xml()
    ET.SubElement(root.find("option"), "flag", multiccd="enable")
    # Same compliant non-slip top on the cart, staging and delivery tables.
    # Positive time constant and damping suppress contact chatter at mesh seams.
    for name in ("cart", "table_A", "table_B"):
        top = root.find(f".//geom[@name='{name}']")
        top.attrib.update(
            priority="1", condim="6", solref=".010 1", solimp=".88 .95 .002", friction=".85 .004 .0025"
        )
    v, f, edges = geometry(short)
    body.set("pos", vec([cell.PICK, 0, Z - v[:, 2].min() + 0.001]))
    ET.SubElement(asset, "mesh", name="surface", vertex=vec(v), face=vec(f), inertia="convex")
    ET.SubElement(
        body,
        "geom",
        type="mesh",
        mesh="surface",
        name="render_item",
        mass="0",
        contype="0",
        conaffinity="0",
        rgba=TINT[short],
    )
    # Non-overlapping longitudinal bands. Preserve round shoulders, tapered
    # handles, and thickness variation rather than using the silhouette AABB.
    bands = int(np.clip(np.ceil(np.ptp(v[:, 0]) / 0.012), 8, 22))
    div = np.linspace(v[:, 0].min(), v[:, 0].max(), bands + 1)
    for n, (l, r) in enumerate(zip(div, div[1:])):
        cloud = np.unique(clip(v, edges, l, r).round(7), axis=0)
        if len(cloud) < 4 or np.linalg.matrix_rank(cloud - cloud[0]) != 3:
            raise ValueError("degenerate shell")
        key = "band%d" % n
        ET.SubElement(asset, "mesh", name=key, vertex=vec(cloud), inertia="convex")
        ET.SubElement(
            body,
            "geom",
            name=key,
            type="mesh",
            mesh=key,
            density="500",
            contype="1",
            conaffinity="7",
            group="3",
            rgba="0 0 0 0",
        )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    b = m.body("payload")
    # Mass is the catalog's protocol value. Uniform density within this compound.
    factor = info(short)["mass_kg"] / b.mass[0]
    b.mass[:] *= factor
    b.inertia[:] *= factor
    mj.mj_setConst(m, mj.MjData(m))
    if m.neq or m.nq != 23 or m.nu != 16 or m.jnt_type[-1] != mj.mjtJoint.mjJNT_FREE:
        raise ValueError("Expected a free object and no equality constraints")
    return m
