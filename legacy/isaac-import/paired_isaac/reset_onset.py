"""First sustained separation in archived, policy-free 018 held resets.

Reads the frozen PhysX arrays, reconstructs held MuJoCo controls from the
catalog and reports descriptive thresholds only. No Kit or live task input.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from catalog import cases
from factorybench.drift_review import norm, require
from factorybench.review import summarize
from . import DT, ROOT
from .exchange import hashfile, read, write
from .mic import mj_control, normalize

# Fixed before reconstruction. No command-line overrides or fitted tolerances.
LIMITS = {"position_1mm": ("position_mm", 1.),
          "angle_1deg": ("angle_deg", 1.), "angle_10deg": ("angle_deg", 10.)}
CONSECUTIVE = 3
STEPS = 250
ASSET = "018_microphone"
MODES = ("simultaneous", "from_initial", "one_step")


def first_run(values, limit):
    """values[0] is the first post-step result. Tick zero is never counted."""
    x = np.asarray(values, dtype=float)
    require(x.ndim == 1 and np.isfinite(x).all() and (x >= 0).all(), "invalid distance")
    above = x > limit
    hits = np.flatnonzero(above)
    runs = np.flatnonzero(np.all(np.lib.stride_tricks.sliding_window_view(above, CONSECUTIVE),
                                 axis=1)) if len(x) >= CONSECUTIVE else []
    first = int(hits[0]) + 1 if len(hits) else None
    start = int(runs[0]) + 1 if len(runs) else None
    confirm = start + CONSECUTIVE - 1 if start is not None else None
    return dict(first_tick=first, first_ms=first*2 if first else None,
                onset_tick=start, onset_ms=start*2 if start else None,
                confirmed_tick=confirm, confirmed_ms=confirm*2 if confirm else None,
                samples=x[start-1:confirm].tolist() if confirm else [])


def delta(after, before):
    """World-axis incremental rotation after * inverse(before) for unit WXYZ."""
    s = (after*before).sum(axis=-1,keepdims=True)
    v = (before[..., :1]*after[..., 1:] - after[..., :1]*before[..., 1:]
         + np.cross(before[..., 1:], after[..., 1:]))
    return np.concatenate((s,v),axis=-1)


def angle(q1, q2):
    rot = delta(q1, q2)
    return np.degrees(2*np.arctan2(norm(rot[..., 1:]),np.abs(rot[..., 0])))


def compare(p, q, m, r):
    """Local positions in aligned station axes. All inputs include the actual k=0."""
    p, q, m, r = (np.asarray(x,dtype=float) for x in (p,q,m,r))
    n = len(p)
    require(n > 1 and p.shape == m.shape == (n,3) and q.shape == r.shape == (n,4)
            and np.isfinite(p).all() and np.isfinite(m).all(), "invalid or unmatched samples")
    q,r = normalize(q),normalize(r)
    gaps = (
        (p[1:]-m[1:], angle(q[1:],r[1:])),
        ((p[1:]-p[0])-(m[1:]-m[0]), angle(delta(q[1:],q[0]),delta(r[1:],r[0]))),
        (np.diff(p,axis=0)-np.diff(m,axis=0),
         angle(delta(q[1:],q[:-1]),delta(r[1:],r[:-1]))))
    return {key:dict(position_mm=1000*norm(gap), angle_deg=phi)
            for key,(gap,phi) in zip(MODES,gaps,strict=True)}


def outcomes(series):
    peaks = {k:dict(value=float(x.max()), tick=int(x.argmax())+1, end=float(x[-1]))
             for k,x in series.items()}
    events = {name:first_run(series[k],limit) for name,(k,limit) in LIMITS.items()}
    return dict(peaks=peaks,events=events)


def aligned(station, xyz, quat, mj_xyz, mj_quat):
    """Check the reset.py placement before subtracting it. No fit to observed poses."""
    require(type(station) is int and 0 <= station < 48, "invalid station ordinal")
    offset = np.array([14*(station%8),14*(station//8),0.],float)
    require(norm(np.asarray(xyz)-offset-mj_xyz) <= 1e-9, "nominal station offset mismatch")
    require(angle(normalize(quat),normalize(mj_quat)) <= 1e-5, "nominal WXYZ mismatch")
    return offset


def record(entry, i, station, tape, nominal, summary, pair):
    from factorybench.compile import build
    from factorybench.reference import canonical_sha

    key = (entry["code"], entry["layout"], entry["seed"])
    case = entry["case_id"]
    require(entry["assets"] == [ASSET] and (case,"payload") == tuple(tape["ids"][i]),
            "wrong asset or body")
    scene,_ = build(key)
    require(scene["case_id"] == case and canonical_sha(scene) == nominal, "source scene changed")
    body = next(b for b in scene["bodies"] if b["name"] == "payload")
    mass = float(body["mass"] * 1000)
    require(abs(mass-(88 if key[0] in ("F01","F02") else 62)) < 1e-6, "unexpected 018 mass")
    m,r = mj_control(*key,"payload",STEPS)
    require(norm(m[0]-body["xyz"]) < 1e-9 and
            angle(r[0],normalize(np.asarray(body["quat"]))) < 1e-5, "wrong MuJoCo initial pose")
    offset = aligned(station,tape["xyz0"][i],tape["quat0"][i],m[0],r[0])
    # The raw tensor stores world positions in single precision.
    p = tape["p"][:,i].astype(float)-offset
    q = normalize(tape["r"][:,i].astype(float))
    d0 = (p[0]-m[0])*1000
    require(abs(norm(d0)-summary["initial_mm"]) < 1e-5, "initial displacement changed")
    for engine,x,y in (("mj",m,r),("physx",p,q)):
        require(abs(1000*max(norm(x-m[0]))-pair[engine+"_mm"]) < 1e-5
                and abs(max(angle(y,r[0]))-pair[engine+"_deg"]) < 1e-5,
                engine+" peak mismatch "+case)
    series = compare(p,q,m,r)
    t0 = dict(position_mm=float(norm(d0)), angle_deg=float(angle(q[0],r[0])),
              delta_xyz_mm=d0.tolist(),
              physx_xyz_m=p[0].tolist(),physx_wxyz=q[0].tolist(),
              physx_velocity=tape["v"][0,i].astype(float).tolist(),
              mj_xyz_m=m[0].tolist(),mj_wxyz=r[0].tolist())
    return dict(case_id=case,body="payload",asset=ASSET,mass_g=round(mass,6),
                nominal_scene_sha256=nominal,archive_t0_s=scene["t0"],station=station,
                offset_m=offset.tolist(),lever_m=float(tape["lever"][i]),
                t0=t0, archive_peaks={k:pair[k] for k in ("mj_mm","mj_deg","physx_mm","physx_deg")},
                separation={k:outcomes(v) for k,v in series.items()})


def bounds(items):
    return [min(items),max(items)] if items else None


def aggregate(rows):
    modes = {}
    for key in MODES:
        events = {}
        for name in LIMITS:
            windows = [r["separation"][key]["events"][name] for r in rows]
            events[name] = dict(ever=sum(x["first_tick"] is not None for x in windows),
                                confirmed=sum(x["onset_tick"] is not None for x in windows),
                                **{k+"_range":bounds([x[k] for x in windows if x[k] is not None])
                                   for k in ("first_ms","onset_ms","confirmed_ms")})
        modes[key] = events
    return dict(count=len(rows),t0={k+"_range":bounds([x["t0"][k] for x in rows])
                                    for k in ("position_mm","angle_deg")}, separation=modes)


def reconstruct():
    import mujoco as mj

    require(DT == .002, "unsupported step")
    pins = read(ROOT/"evidence/sha256.json")
    checked = {}

    def verified(path):
        name = path.relative_to(ROOT).as_posix()
        sha = hashfile(path)
        require(pins[name] == sha, "archive checksum changed "+name)
        checked[name] = sha
        return path

    root = ROOT/"evidence"
    verified(ROOT/"catalog/data/cases.csv")
    verified(ROOT/"catalog/data/starts.jsonl")
    archive = read(verified(root/"paired.json"))
    require(archive["grade"] is None and archive["condition"] == "held reset"
            and archive["reference"] == mj.__version__, "wrong condition or replay version")
    pairs = {(r["case_id"],r["body"]):r for r in archive["measurements"]}
    require(len(pairs) == len(archive["measurements"]) == 710, "missing or duplicate pairs")
    starts = read(verified(root/"starts.json"))["starts"]
    hashes = {r["case_id"]:r["sha256"] for r in starts}
    require(len(hashes) == len(starts) == 2400, "unknown starts")
    catalog = {r["case_id"]:r for r in cases()}
    target = {case for case,row in catalog.items() if ASSET in row["assets"]
              and row["seed"] == 1000 + row["layout"]*10}
    rows,seen = [],set()
    for layout in range(5):
        folder = root/"resets"/f"L{layout}"
        meta = read(verified(folder/"backend.json"))
        summary = read(verified(folder/"summary.json"))
        trace = verified(folder/"trace.npz")
        require(meta["contact"] == "passive" and meta.get("shape","source") == "source"
                and meta["steps"] == STEPS and summary == summarize(folder),
                "wrong held reset or changed trace")
        station = {x["case_id"]:i for i,x in enumerate(meta["inputs"])}
        require(len(station) == len(meta["inputs"]) == 48, "invalid station list")
        for item in meta["inputs"]:
            case = item["case_id"]
            require(item["sha256"] == hashes[case] and catalog[case]["layout"] == layout
                    and catalog[case]["seed"] == 1000+10*layout, "wrong source or layout")
        with np.load(trace, allow_pickle=False) as data:
            tape = {k:data[k] for k in ("ids","p","r","v","xyz0","quat0","lever")}
        for i, row in enumerate(summary["measurements"]):
            pair = row["case_id"],row["body"]
            require(pair == tuple(tape["ids"][i]) and pair in pairs and pair not in seen,
                    "mismatched reset key")
            seen.add(pair)
            a = pairs[pair]
            require(a["physx_mm"] == row["peak_mm"] and a["physx_deg"] == row["peak_deg"],
                    "archived PhysX peak mismatch")
            case,body = pair
            if case in target and body == "payload":
                rows.append(record(catalog[case],i,station[case],tape,hashes[case],row,a))
    require(seen == pairs.keys() and {r["case_id"] for r in rows} == target, "incomplete cases")
    rows.sort(key=lambda x:x["case_id"])
    groups = {f"{mass}g":aggregate([r for r in rows if r["mass_g"] == mass]) for mass in (62,88)}
    return dict(kind="018_held_reset_separation", task_grade=None, policy=None,
                archive_version=archive["reference"], replay_version=mj.__version__,
                sample_period_ms=2, steps=STEPS, catalog_pairs=len(seen), selected=len(rows),
                selection="First seed per layout. Catalog asset 018 and payload. No peak filtering.",
                threshold=dict(strictly_above=LIMITS,consecutive_samples=CONSECUTIVE,
                               first_tested_tick=1,role="descriptive only"),
                alignment="k0 post world.reset vs nominal. k1..250 matched post-step indices. "
                          "Unknown warmup duration. archive_t0_s is source metadata.",
                position="3D body origins in station axes, m. PhysX world translation removed from positions only.",
                orientation="Shortest arc in degrees. Active WXYZ. World delta q_after * inverse(q_before).",
                modes=dict(simultaneous="Direct at matching k",from_initial="Motion from own k0",
                           one_step="Motion from own preceding sample"),
                limits="Held controls only. No policy, matched contact cache, solver attribution, or task grade.",
                source_sha256=checked,groups=groups,rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    report = reconstruct()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    write(args.out,report)
    print(report["selected"],"018 held resets",args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
