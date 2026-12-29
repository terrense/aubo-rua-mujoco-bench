"""Compile paired Stage 3 starts to engine-neutral SI geometry. No rollout."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from catalog import resolve, cases
from .reference import engine, CODES, canonical_sha

GEOMS = {0: "plane", 2: "sphere", 5: "cylinder", 6: "box", 7: "mesh"}
KINDS = {0: "free", 2: "linear", 3: "angular"}


def vector(a):
    return np.asarray(a, dtype=float).tolist()


def build(key):
    """Read the archived first sample, not the XML default or a new random draw."""
    case = resolve(*key)
    m = engine(key[0]).model(*key)
    q = case["start_qpos"]
    if m.nq != len(q) or m.neq or not np.isfinite(q).all():
        raise ValueError(f"incompatible reset {key}")
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_forward(m, d)
    if not np.allclose(d.qpos, q, atol=2e-8, rtol=0):
        raise ValueError("FK changed the archived state")
    bodies, meshes = [], {}
    motors = {int(p[0]): i for i, p in enumerate(m.actuator_trnid)}
    for i in range(m.nbody):
        b = m.body(i)
        body = dict(id=i, name=b.name, parent=int(m.body_parentid[i]),
                    xyz=vector(d.xpos[i]), quat=vector(d.xquat[i]), mass=float(m.body_mass[i]),
                    com=vector(m.body_ipos[i]), inertia=vector(m.body_inertia[i]),
                    axes=vector(m.body_iquat[i]), gravity=not bool(m.body_gravcomp[i]),
                    joints=[], geoms=[])
        bodies.append(body)
        for j in range(m.body_jntadr[i], m.body_jntadr[i]+m.body_jntnum[i]):
            typ = KINDS[int(m.jnt_type[j])]
            a = int(m.jnt_qposadr[j])
            u = motors.get(j)
            v = m.jnt_dofadr[j]
            joint = dict(name=m.joint(j).name, kind=typ, axis=vector(d.xaxis[j]),
                         anchor=vector(d.xanchor[j]), q=float(q[a]), q_index=a,
                         limits=vector(m.jnt_range[j]) if m.jnt_limited[j] else None,
                         kp=float(m.jnt_stiffness[j]), kd=float(m.dof_damping[v]),
                         armature=float(m.dof_armature[v]), friction=float(m.dof_frictionloss[v]),
                         target=float(m.qpos_spring[a]), motor=u)
            if u is not None:
                joint.update(kp=float(m.actuator_gainprm[u,0]),
                             kd=float(m.dof_damping[v]-m.actuator_biasprm[u,2]),
                             target=float(q[a]), force=vector(m.actuator_forcerange[u])
                             if m.actuator_forcelimited[u] else None)
            body["joints"].append(joint)
        if len(body["joints"]) > 1 and b.name != "agv":
            raise ValueError("unmapped compound joint " + b.name)
        for g in range(m.body_geomadr[i], m.body_geomadr[i]+m.body_geomnum[i]):
            geom = dict(id=int(g), name=m.geom(g).name, kind=GEOMS[int(m.geom_type[g])],
                        size=vector(m.geom_size[g]), xyz=vector(m.geom_pos[g]),
                        quat=vector(m.geom_quat[g]), rgba=vector(m.geom_rgba[g]),
                        friction=vector(m.geom_friction[g]),
                        mask=[int(m.geom_contype[g]), int(m.geom_conaffinity[g])])
            body["geoms"].append(geom)
            if geom["kind"] == "mesh":
                k = m.geom_dataid[g]
                v, f = m.mesh_vertadr[k], m.mesh_faceadr[k]
                verts = m.mesh_vert[v:v+m.mesh_vertnum[k]].copy()
                faces = m.mesh_face[f:f+m.mesh_facenum[k]].copy()
                token = hashlib.sha256(verts.tobytes()+faces.tobytes()).hexdigest()
                meshes[token] = (verts, faces)
                geom["mesh"] = token
    scene = dict(format="rua-factorybench/scene-0.2", case_id=case["case_id"],
                 record_sha256=case["record_sha256"], t0=case["t0"], qpos=q,
                 code=key[0], layout=key[1], seed=key[2], bodies=bodies)
    if sum(len(b["geoms"]) for b in bodies) != m.ngeom or not np.isfinite(d.xpos).all():
        raise ValueError(key)
    return scene, meshes


def convert(job):
    key, out = job
    s, meshes = build(key)
    if out:
        for token,(v,f) in meshes.items():
            dest = out/"meshes"/(token+".npz")
            try:
                with dest.open("xb") as stream:
                    np.savez_compressed(stream, vertices=v, faces=f)
            except FileExistsError:
                pass  # shared, content-addressed. Reader always verifies both arrays.
        path = out/(s["case_id"].replace("/", "-")+".json")
        path.write_text(json.dumps(s, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    return dict(case_id=s["case_id"], sha256=canonical_sha(s), bodies=len(s["bodies"]),
                geoms=sum(len(b["geoms"]) for b in s["bodies"]), meshes=len(meshes))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", choices=CODES, default=CODES)
    p.add_argument("--layout", type=int, choices=range(5))
    p.add_argument("--seed", type=int, choices=range(1000,1050))
    p.add_argument("--sample", choices=["one", "layouts", "all"], default="one",
                   help="one per selected task, first in each layout, or every match")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--audit-only", action="store_true", help="only write the manifest")
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if a.jobs<1 or len(set(a.tasks)) != len(a.tasks):
        p.error("invalid jobs or repeated task")
    ids = []
    for c in a.tasks:
        rows = cases(task=c, layout=a.layout, seed=a.seed)
        if a.sample=="one":
            rows=rows[:1]
        elif a.sample=="layouts":
            rows=[next(r for r in rows if r["layout"]==k) for k in sorted({r["layout"] for r in rows})]
        ids.extend((c,r["layout"],r["seed"]) for r in rows)
    if not ids:
        p.error("empty selection")
    a.out.mkdir(exist_ok=False, parents=True)
    if not a.audit_only:
        (a.out/"meshes").mkdir()
    jobs=[(key, None if a.audit_only else a.out) for key in ids]
    if a.jobs==1:
        items=list(map(convert,jobs))
    else:
        with ProcessPoolExecutor(a.jobs) as pool:
            items=list(pool.map(convert,jobs,chunksize=10))
    meta=dict(format="rua-factorybench/paired-0.2", compiler=mj.__version__,
              audit_only=a.audit_only, starts=items)
    (a.out/"manifest.json").write_text(json.dumps(meta, indent=1),encoding="utf-8")
    print(f"{len(items)} paired starts, {len(a.tasks)} tasks, no rollout")


if __name__=="__main__":
    main()
