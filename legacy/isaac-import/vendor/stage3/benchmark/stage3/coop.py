"""Five calibrated physical AUBO workcell layouts for the B and F work orders.

Each worker handles one rollout at a time. Rebind legacy calibration constants
only for the duration of that rollout; both forward dynamics and all inverse
kinematics receive exactly the same mount locations. No stored motions.
"""
from __future__ import annotations

from contextlib import contextmanager
from threading import RLock
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET
import json

import mujoco as mj
import numpy as np
from benchmark.scenes import _bind
from benchmark.factory.assets import mesh, surface_mesh, catalog

from benchmark.stage2 import coop as base, coop_pack as packing
from benchmark.transfer import world, assist
from benchmark.scenes import ITEMS
import oldcell as cell
import baseline

TASKS = base.TASKS
# x,y of the two bases, then source and receiving table center x in metres.
# The lowest work surface stays at 700 mm. Keep the central shared table fixed.
SETUPS = (
    (-.890, .370, .650, .300, -.455, .385),
    (-.848, .425, .632, .304, -.489, .418),
    (-.871, .375, .613, .346, -.434, .412),
    (-.843, .320, .633, .357, -.516, .395),
    (-.881, .404, .618, .282, -.471, .440),
)
_LOCK = RLock()


def layout_spec(layout, code=None):
    lx, ly, rx, ry, src, dst = SETUPS[layout]
    if code in packing.HINGES and layout == 2:
        # Clear the swept volume of the spring lever and both finger tips.
        src = -.464
    return dict(i10H_base_m=[lx, ly, cell.Z], i5H_base_m=[rx, ry, cell.Z],
                supply_bin_x_m=src, receiving_table_x_m=dst, work_surface_z_m=cell.Z)


def _uncached(scene_id, obj):
    # The old cache is indexed by scene and object only, omitting mount geometry.
    if scene_id != "bench":
        raise ValueError("unknown handoff station")
    return cell.model_for(ITEMS[obj])


@contextmanager
def calibration(spec, code, seed):
    """All legacy modules import the same oldcell servo and sampling helpers."""
    prev = []

    def override(module, name, value):
        prev.append((module, name, getattr(module, name)))
        setattr(module, name, value)

    with _LOCK:
        try:
            override(cell, "BASE", [tuple(spec["i10H_base_m"]), tuple(spec["i5H_base_m"])])
            for mod in (cell, world, baseline, packing, assist):
                if hasattr(mod, "PICK"):
                    override(mod, "PICK", spec["supply_bin_x_m"])
                if hasattr(mod, "GOAL"):
                    override(mod, "GOAL", spec["receiving_table_x_m"])
            override(world, "build_model", _uncached)
            if code in PRODUCTS:
                parts = [part(name) for name in pair(code, seed)]
                half_sizes = tuple(tuple(v["size"] / 2) for v in parts)
                override(packing, "PACK", {**packing.PACK, code: half_sizes})
                override(packing, "Packers", BandPacking)
                source = packing._pack_model
                # Insert actual geometry in the MJCF before its only compilation.
                parser = SimpleNamespace(MjModel=SimpleNamespace(
                    from_xml_string=lambda xml: install(xml, parts)))
                override(packing, "_pack_model", _bind(source, mj=parser))
            yield
        finally:
            for mod, name, value in reversed(prev):
                setattr(mod, name, value)


def model(code, layout, seed):
    with calibration(layout_spec(layout, code), code, seed):
        return base.model(code, seed)


def run(code, layout, seed):
    spec = layout_spec(layout, code)
    with calibration(spec, code, seed):
        row = base.run(code, seed)
    item = row["initial"].get("item")
    row["assets"] = [item] if item is not None and item != world.BEAM else []
    if code in PRODUCTS:
        row["assets"] = pair(code, seed)
        row["initial"]["direct_products"] = [
            dict(id=v, size_m=part(v)["size"], mass_kg=part(v)["mass_kg"],
                 collision="five longitudinal contact boxes",
                 xy_bands_m=part(v)["bands"]) for v in row["assets"]]
    elif code in packing.PACK:
        row["initial"]["procedural_half_extents_m"] = packing.PACK[code]
    row["layout_spec"] = spec
    return row


def judge(code, evidence):
    return base.judge(code, evidence)

PRODUCTS = ("F03", "F05")
POOL = ("073_rubikscube", "112_tea-box", "113_coffee-box", "081_playingcards", "038_milk-box")


def pair(code, seed):
    # Latin rotation gives each asset both a giver and a receiver role.
    n = len(POOL)
    i = seed % n
    j = (i + (1 if code == "F03" else 2)) % n
    return [POOL[i], POOL[j]]


@lru_cache(maxsize=10)
def part(name):
    sizes = json.loads(Path(__file__).with_name("sizes.json").read_bytes())
    meta = next(i for i in catalog() if i["id"] == name)
    v, f = mesh(name)
    vs, fs = surface_mesh(name)
    scale = np.asarray(sizes[name]) / np.ptp(v, axis=0)
    axes = np.eye(3)[np.argsort(-np.array(sizes[name]))]
    if np.linalg.det(axes) < 0:
        axes[1] *= -1
    origin = (v.max(axis=0) + v.min(axis=0)) / 2
    hull = ((v - origin)*scale) @ axes.T
    # AOB lengths from the original mesh. Split each carton into five
    # longitudinal bands. Preserve measured lateral widths, offsets and
    # overall height, with flat bottom/top contact as in the 1.1 station.
    from benchmark.duopilot.station import clip
    edges = np.unique(np.sort(f[:, [[0,1],[1,2],[2,0]]].reshape(-1,2), axis=1), axis=0)
    bounds = np.linspace(hull[:,0].min(), hull[:,0].max(), 6)
    bands = []
    for lo, hi in zip(bounds, bounds[1:]):
        pts = clip(hull, edges, lo, hi)
        left, right = pts[:,1].min(), pts[:,1].max()
        bands.append([lo, hi, left, right])
    visual = ((vs - origin)*scale) @ axes.T
    return dict(bands=bands, surface=visual, surface_faces=fs, size=np.ptp(hull, axis=0),
                mass_kg=meta["mass_kg"])


class BandPacking(packing.Packers):
    def sensor(self):
        if self.steps == 1:
            for i in (0,1):
                for band in range(1,5):
                    self.geoms[self.m.geom(f"part{i}_{band}").id] = i
        super().sensor()


def install(xml, products):
    """Apply a source-scale, five-section contact shell to each moving body."""
    root = ET.fromstring(xml)
    asset = root.find("asset")
    for i, p in enumerate(products):
        parent = root.find(".//body[@name='"+("payload" if i == 0 else "second")+"']")
        colour = parent.find("geom").get("rgba")
        for g in parent.findall("geom"):
            parent.remove(g)
        for j, (lo, hi, left, right) in enumerate(p["bands"]):
            cell.box(parent, [(lo+hi)/2,(left+right)/2,0],
                     [(hi-lo)/2,(right-left)/2,p["size"][2]/2], "0 0 0 0",
                     name=f"part{i}_{j}" if j else f"part{i}",
                     mass=p["mass_kg"]/5, contype=1, conaffinity=7, condim=6,
                     group=3, friction=".9 .005 .002")
        cell.elem(asset, "mesh", name=f"surface{i}", vertex=p["surface"].ravel(),
                  face=p["surface_faces"].ravel(), inertia="convex")
        cell.elem(parent, "geom", type="mesh", mesh="surface"+str(i), mass=0,
                  contype=0, conaffinity=0, rgba=colour)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
