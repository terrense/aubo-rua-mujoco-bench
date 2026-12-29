"""Offline audit of the 24 archived Station-018 drift traces. No Kit or simulation.

The first dimension is physical sample k=0..1000. The second dimension is the
original row order, including the world tile offset assigned by drift.py.
"""
from pathlib import Path
from copy import deepcopy
import argparse
import hashlib
import json
import numpy as np
from . import ROOT
from catalog import resolve

KEYS = ("B01", "C01", "D01")
SHAPES = ("source", "grille", "tail", "round")
ROWS = [(key, shape, lever) for key in KEYS for shape in SHAPES for lever in (0., .0025)]
DT = .002
MIN_INERTIA = 8.734475868e-6


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def norm(a):
    return np.linalg.norm(a, axis=-1)


def unit(q):
    n = norm(q)
    require((np.abs(n - 1.) < 1.e-6).all(), "invalid quaternion")
    return q / n[..., None]


def rotate(q, v):
    """Active rotation by unit quaternion wxyz."""
    xyz = q[..., 1:]
    return v + 2 * np.cross(xyz, np.cross(xyz, v) + q[..., :1] * v)


def orientation(q, q0):
    return 2 * np.degrees(np.arccos(np.clip(abs((q*q0).sum(-1)), 0., 1.)))


def bounds(a):
    return [float(np.min(a)), float(np.max(a))]


def check_moments(velocity, normal, tau):
    # Reconstruct the two independent caps from the declared stationary model.
    # The logger stores the moment computed from k, applied to k -> k+1.
    w = velocity[..., 3:]
    planar = w.copy()
    planar[..., 2] = 0.
    speed = norm(planar)
    lever = np.asarray([r[2] for r in ROWS])
    load_cap = np.maximum(normal, 0.) * lever
    inertia_cap = MIN_INERTIA * speed / (2*DT)
    limit = np.minimum(load_cap, inertia_cap)
    magnitude = norm(tau)
    require(np.all(tau[..., 2] == 0.), "unexpected yaw torque")
    require(np.all(tau[:, ::2] == 0.), "active zero-lever torque")
    require(np.all(tau[normal <= 0.] == 0.), "torque without support")
    require(np.all(magnitude <= limit + 5.e-16), "resistance exceeds passive cap")
    direction = np.divide(planar, speed[..., None], out=np.zeros_like(planar),
                          where=speed[..., None] > 0.)
    expected = -direction * limit[..., None]
    require(np.allclose(tau, expected, rtol=2.e-12, atol=1.e-16), "wrong resistance model")
    power = (tau*w).sum(-1)
    require(np.all(power <= 0.), "positive sampled torque power")
    # Omit k=1000: the log contains no corresponding subsequent physical step.
    work = .5*DT * (tau[:-1] * (w[:-1]+w[1:])).sum(-1)
    net = work.sum(axis=0)
    require((net <= 0.).all(), "positive integrated trial work")
    return dict(sample_power_W=bounds(power), trapezoid_trial_J=net.tolist(),
                positive_trapezoid_steps=int((work>0).sum()),
                positive_trapezoid_total_J=float(work[work>0].sum()),
                max_trapezoid_step_J=float(work.max()),
                peak_moment_Nm=float(magnitude.max()))


def check_pose_work(q, tau):
    """Estimate work from measured world-frame angular increments.

    A finite interval does not prove instantaneous dissipation at every solver
    substep. The angular log below uses the short arc between adjacent poses.
    """
    a, b = q[:-1], q[1:]
    # b * inverse(a), in world coordinates. Pick the positive-scalar representative.
    v = a[..., :1]*b[..., 1:] - b[..., :1]*a[..., 1:] + np.cross(a[..., 1:], b[..., 1:])
    w = np.sum(a*b, axis=-1)
    v = np.where(w[..., None]<0., -v, v)
    length = norm(v)
    angle = 2*np.arctan2(length, np.abs(w))
    rotation = np.divide(v*angle[..., None], length[..., None],
                         out=np.zeros_like(v), where=length[..., None]>0.)
    work = (tau[:-1]*rotation).sum(-1)
    total = work.sum(axis=0)
    require((total <= 0.).all(), "positive net work on measured poses")
    return dict(pose_trial_J=total.tolist(), positive_pose_steps=int((work>0.).sum()),
                positive_pose_total_J=float(work[work>0].sum()),
                max_pose_step_J=float(work.max()))


def mesh_groups():
    """Reconstruct source vertices in body coordinates, using no visual mesh as collision."""
    from .compile import build
    from .microphone import refine

    signatures = []
    for key in KEYS:
        scene, mesh = build((key, 0, 1000))
        b = next(b for b in scene["bodies"] if b["name"] == "payload")
        shapes = [g for g in b["geoms"] if any(g["mask"])]
        require(len(shapes)==13 and all(g["kind"]=="mesh" for g in shapes), "source shell")
        signatures.append([(g["mesh"], g["xyz"], g["quat"]) for g in shapes])
        require(abs(b["mass"]-.062)<1.e-10 and abs(min(b["inertia"])-MIN_INERTIA)<1.e-14,
                "wrong 018 mass/inertia")
    require(signatures[0] == signatures[1] == signatures[2], "inconsistent source shell")
    vertices = [rotate(unit(np.array(g["quat"])), mesh[g["mesh"]][0].astype(float))
                + g["xyz"] for g in shapes]
    groups = [np.concatenate(vertices[:3]), np.concatenate(vertices[3:12]), vertices[12]]
    original = deepcopy(b)
    require(refine(scene, "round"), "018 shape not recognized")
    require(all(b[k] == original[k] for k in ("mass","com","inertia","axes","xyz","quat")),
            "different mass properties or reset")
    require(not any(shapes[0]["mask"]) and not any(shapes[2]["mask"]),
            "old grille facets still attached")
    require([g["kind"] for g in shapes if any(g["mask"])].count("sphere")==2, "missing balls")
    balls = [(np.array(shapes[i]["xyz"]), shapes[i]["size"][0]) for i in (1, 12)]
    return groups, balls, np.array(b["com"])


def supports(directions, groups, balls):
    """Signed plane supports in mm. Positive change means the replacement recedes."""
    n = directions.reshape(-1, 3)
    original = []
    for vertices in groups:
        # Bounded memory. Linear support is identical for vertices and their convex hull.
        lo = [np.einsum("id,jd->ij", block, vertices).min(axis=1)
              for block in np.array_split(n, 1+len(n)//192)]
        original.append(np.concatenate(lo))
    head, mid, tail = original
    h, t = [n@c-r for c, r in balls]
    low = lambda x, y: np.minimum(np.minimum(x, y), mid)
    src = low(head, tail)
    delta = dict(source=np.zeros_like(src), grille=low(h, tail)-src, tail=low(head, t)-src,
                 round=low(h, t)-src, head_alone=h-head, tail_alone=t-tail)
    return {k:(v*1000).reshape(directions.shape[:-1]) for k, v in delta.items()}


def geometry(q, p, xyz0, quat0):
    groups, balls, com = mesh_groups()
    # R^T z expressed in the microphone frame at every recorded orientation.
    normals = rotate(q * [1., -1., -1., -1.], np.array([0., 0., 1.]))
    observed = supports(normals, groups, balls)
    delta = np.stack([observed[m][:, i] for i, (_, m, _) in enumerate(ROWS)], axis=1)
    # Complete 1-degree grid over the sphere of plane normals. Not a worst-case bound.
    pitch, roll = np.meshgrid(np.deg2rad(np.arange(-90, 91)),
                              np.deg2rad(np.arange(360)), indexing="ij")
    n = np.stack((np.sin(pitch), np.cos(pitch)*np.sin(roll),
                  np.cos(pitch)*np.cos(roll)), axis=-1)
    sweep = supports(n, groups, balls)
    positions = p + rotate(q, com)
    origin = xyz0 + rotate(quat0, com)
    com_peak = 1000 * norm((positions-origin)[..., :2]).max(axis=0)
    return dict(
        mass_g=62., local_com_mm=(com*1000).tolist(),
        measured_abs_pitch_deg=float(np.max(abs(np.degrees(np.arcsin(normals[..., 0]))))),
        measured_support_mm={k:bounds(v) for k,v in observed.items()},
        pure_roll_support_mm={k:bounds(v[90]) for k,v in sweep.items()},
        grid_support_mm={k:bounds(v) for k,v in sweep.items()},
        trial_support_mm=[bounds(row) for row in delta.T],
        trial_com_horizontal_peak_mm=com_peak.tolist())


def review(folder, *, with_geometry=True, steps=1000):
    folder = Path(folder)
    rec = json.loads((folder/"summary.json").read_bytes())
    require(len(rec)==len(ROWS), "expected 24 rows")
    count = steps + 1
    require(steps>=250, "half-second window unavailable")
    channels = dict(p=(count,24,3),r=(count,24,4),v=(count,24,6),
                    xyz0=(24,3),quat0=(24,4),support=(count,24),torque=(count,24,3))
    with np.load(folder/"trace.npz", allow_pickle=False) as data:
        require(set(data.files)==set(channels), "wrong channels")
        tr = {k: data[k].astype(np.float64) for k in channels}
    for k, shape in channels.items():
        require(tr[k].shape==shape and np.isfinite(tr[k]).all(), "incomplete "+k)
    p, q, v, xyz0, quat0, normal, tau = (tr[k] for k in channels)
    q, quat0 = unit(q), unit(quat0)
    for i, (key, mode, lever) in enumerate(ROWS):
        c = resolve(key, 0, 1000)
        row = rec[i]
        require(c["assets"]==["018_microphone"], "wrong source asset")
        require((row["key"],row["shape"],row["lever_m"])==(c["case_id"],mode,lever),
                f"wrong row identity/order at {i}")
        delta = np.array([14*((i%5)-2),14*(i//5-2),0.])
        init = np.array(c["start_qpos"][-7:])
        require(np.allclose(xyz0[i], init[:3]+delta, rtol=0., atol=1.e-11) and
                np.allclose(quat0[i], unit(init[3:]), rtol=0., atol=1.e-11),
                f"source pairing at {i}")
    power = check_moments(v, normal, tau)
    power.update(check_pose_work(q, tau))
    angle = orientation(q, quat0)
    motion = norm(p[...,:2]-xyz0[:,:2])*1000
    first = norm(p[0]-xyz0)*1000.
    # The original [-250] reference spans 249 intervals (0.498 s).
    metrics = dict(peak_deg=angle.max(axis=0), horizontal_mm=motion.max(axis=0),
                   last_mm=norm(p[-1,:,:2]-p[-250,:,:2])*1000,
                   end_spin=norm(v[-1,:,3:]))
    for name, values in metrics.items():
        supplied = np.asarray([r[name] for r in rec])
        require(np.allclose(values, supplied, rtol=2.e-7, atol=1.e-8),
                "inconsistent metric "+name)
    half = 1000 * norm(p[-1,:,:2]-p[-251,:,:2])
    rows = [dict(key=r["key"],shape=r["shape"],lever_m=r["lever_m"],
                 **{k:float(vals[i]) for k,vals in metrics.items()},
                 last_500ms_mm=float(half[i]),initial_xyz_mm=float(first[i]),
                 initial_deg=float(angle[0,i])) for i,r in enumerate(rec)]
    result = dict(rows=rows, sample_count=count, dt_s=DT, resistance=power,
                  reset_xyz_error_mm=bounds(first), reset_angle_deg=bounds(angle[0]),
                  mean_load_last_half_s_N=bounds(normal[-250:].mean(axis=0)),
                  sha256={k:hashlib.sha256((folder/k).read_bytes()).hexdigest()
                          for k in ("summary.json","trace.npz")})
    if with_geometry:
        result["geometry"] = geometry(q,p,xyz0,quat0)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT/"evidence/drift")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--no-geometry", action="store_true")
    parser.add_argument("--json", action="store_true")
    args=parser.parse_args()
    result=review(args.folder,with_geometry=not args.no_geometry,steps=args.steps)
    if args.json:
        print(json.dumps(result,indent=2,allow_nan=False))
        return
    print("case          shape   lever_mm  peak_xy_mm  peak_deg  last_500ms_mm  end_rad/s")
    for row in result["rows"]:
        print("%-13s %-7s %7.1f %11.5f %10.5f %12.6f %11.6f" %
              (row["key"],row["shape"],row["lever_m"]*1000,row["horizontal_mm"],
               row["peak_deg"],row["last_500ms_mm"],row["end_spin"]))
    power=result["resistance"]
    print("Sample power [W]",power["sample_power_W"])
    print("Net work/trial [J] from pose increments",bounds(power["pose_trial_J"]),
          "positive steps",power["positive_pose_steps"],"of",args.steps*24)
    print("Net work/trial [J] from endpoint rates",bounds(power["trapezoid_trial_J"]),
          "positive steps",power["positive_trapezoid_steps"],"of",args.steps*24)
    if "geometry" in result:
        g=result["geometry"]
        print("Round support delta [mm] at observed orientations",g["measured_support_mm"]["round"])
        print("Round support delta [mm] at 1-degree grid",g["grid_support_mm"]["round"])


if __name__=="__main__":
    main()
