"""Deterministic derivative of selected upstream rigid-body collision files. Offline by default."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

import fast_simplification as fs
import numpy as np
import scipy
import trimesh
from scipy.spatial import ConvexHull

ROOT = pathlib.Path(__file__).resolve().parent
REV = "3dc3b798668feb99ac61cc9086d84cbcc3d79186"
URL = "https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/" + REV + "/objects.zip"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def centre(points, extent):
    span = np.ptp(points, axis=0)
    if not np.isfinite(points).all() or span.min() <= 0:
        raise ValueError("degenerate surface")
    return (points - (points.min(0) + points.max(0)) / 2) * (extent / span)


def proxy(v):
    directions = trimesh.creation.icosphere(subdivisions=2).vertices
    keep = np.unique((v @ directions.T).argmax(axis=0))
    chosen = v[keep]
    hull = ConvexHull(chosen)
    faces = hull.simplices.copy()
    p, q, r = chosen[faces].transpose(1, 0, 2)
    wrong = np.sum(np.cross(q - p, r - p) * hull.equations[:, :3], axis=1) < 0
    faces[wrong] = faces[wrong, ::-1]
    used, indices = np.unique(faces.ravel(), return_inverse=True)
    return chosen[used], indices.reshape(-1, 3), hull.volume


def convert(source, out, item):
    key, variant = item["id"], item["variant"]
    glb = pathlib.Path(key, "collision", f"base{variant}.glb")
    meta = pathlib.Path(key, f"model_data{variant}.json")
    source_bytes = (source / glb).read_bytes()
    metadata = (source / meta).read_bytes()
    json.loads(metadata)
    mesh = trimesh.load(source / glb, force="scene", process=False).to_geometry()
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    raw = np.asarray(mesh.vertices, dtype=np.float64)
    scale = 0.068 / np.ptp(raw, axis=0).max()
    span = np.ptp(raw, axis=0) * scale
    v = centre(raw, span)
    p, f, volume = proxy(v)
    points = np.copy(raw)
    triangles = np.asarray(mesh.faces, dtype=np.int32).copy()
    if len(triangles) > 1400:
        points, triangles = fs.simplify(points, triangles, target_count=1400)
    surface = trimesh.Trimesh(centre(points, span), triangles, process=False)
    surface.update_faces(surface.nondegenerate_faces())
    surface.remove_unreferenced_vertices()
    sv = centre(np.asarray(surface.vertices), span)
    sf = np.asarray(surface.faces)
    if not np.allclose(np.ptp(p, axis=0), span, rtol=1e-6):
        raise ValueError("lost maximum support")
    arrays = dict(collision_v=p.astype("<f4"), collision_f=f.astype("<u2"),
                  surface_v=sv.astype("<f4"), surface_f=sf.astype("<u2"))
    output_file = out / "shapes" / (key + ".npz")
    np.savez_compressed(output_file, **arrays)
    return {
        **item, "source_glb": "objects/" + glb.as_posix(), "source_metadata": "objects/" + meta.as_posix(),
        "glb_sha256": digest(source_bytes), "metadata_sha256": digest(metadata),
        "shape_sha256": digest(b"".join(arrays[k].tobytes() for k in sorted(arrays))),
        "bounds_m": span.tolist(), "convex_volume_m3": float(volume),
        "convex_vertices": len(p), "convex_faces": len(f), "visual_faces": len(sf),
        "input_faces": len(mesh.faces)
    }


def build(source, out):
    entries = json.loads((ROOT / "catalog.json").read_bytes())
    upstream = json.loads((ROOT / "provenance.json").read_bytes())["objects"]
    if len(entries) != 100 or len(upstream) != 100:
        raise ValueError("Expected 100 entries")
    if out.exists():
        raise FileExistsError("Use a fresh output directory " + str(out))
    (out / "shapes").mkdir(parents=True)
    records = []
    for row, original in zip(entries, upstream):
        if row != {k: original[k] for k in row}:
            raise ValueError("Inconsistent catalog and snapshot")
        for kind in ("glb", "metadata"):
            path = pathlib.PurePosixPath(original["source_" + kind]).relative_to("objects")
            if digest((source / path).read_bytes()) != original[kind + "_sha256"]:
                raise ValueError(f"Different source bytes for {path}")
        records.append(convert(source, out, row))
        if records[-1]["shape_sha256"] != original["shape_sha256"]:
            raise ValueError(f"Non-identical derivative for {row['id']}. Check dependency versions.")
        print(row["id"], records[-1]["convex_vertices"], records[-1]["visual_faces"], flush=True)
    if len({r["shape_sha256"] for r in records}) != 100:
        raise ValueError("Duplicate derivative")
    manifest = {
        "dataset": "RoboTwin-OD",
        "source": URL,
        "archive_etag": "6aa56b3cf1e1064f7c809308144da36b00815f8b137fef2d7e4de856f8becf27",
        "license_card": "MIT",
        "versions": dict(numpy=np.__version__, scipy=scipy.__version__, trimesh=trimesh.__version__,
                         fast_simplification=fs.__version__),
        "objects": records
    }
    (out / "provenance.json").write_bytes(json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=pathlib.Path, required=True, help="Extracted objects directory")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="New asset output directory")
    args = parser.parse_args()
    build(args.source, args.out)
