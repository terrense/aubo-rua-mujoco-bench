"""Geometry and transport loads for the single-instance RoboTwin-OD subset."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def _records():
    return {row["id"]: row for row in json.loads((ROOT / "catalog.json").read_bytes())}


def catalog() -> list[dict]:
    """One row per category. All masses are protocol values for miniature freight."""
    return [dict(row) for row in _records().values()]


@lru_cache(maxsize=200)
def _read(object_id: str, key: str):
    if object_id not in _records():
        raise KeyError(object_id)
    with np.load(ROOT / "shapes" / (object_id + ".npz"), allow_pickle=False) as data:
        return data[key + "_v"].astype(np.float64), data[key + "_f"].astype(np.int32)


def mesh(object_id: str):
    """Centred convex proxy in metres, maximum AABB extent 0.068 m. Zero-based faces."""
    points, faces = _read(object_id, "collision")
    return points.copy(), faces.copy()


def surface_mesh(object_id: str):
    """Decimated visual shell in the same coordinate frame. Do not give it mass."""
    points, faces = _read(object_id, "surface")
    return points.copy(), faces.copy()
