"""SI geometry conversion from factorybench/compile.py. Run in the CPU environment."""
import hashlib
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from benchmark.catalog import resolve
from benchmark.stage3.run import engine

from . import scene_digest as canonical_sha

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



def write_scene(task, layout, seed, folder):
    """Create one independent scene pack. May be called repeatedly in the CPU runner."""
    out = Path(folder)
    (out / "meshes").mkdir(parents=True, exist_ok=False)
    manifest = convert(((task, int(layout), int(seed)), out))
    (out / "scene.json").write_text(json.dumps(manifest), encoding="utf-8")


if __name__ == "__main__":
    write_scene(*sys.argv[1:])
