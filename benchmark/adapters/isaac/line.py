"""Dynamic logistics fixtures for Stage 3 families C and D.

The station Xform carries the world offset. All physical body poses and joint
frames come from the paired scene. PhysX joint positions are displacements
from those archived poses, in metres and radians on the tensor interface.
"""
import numpy as np

_LAYOUT = {
    "agv": ("agv_x", "agv_y", "agv_yaw"),
    "carrier": ("belt_x",),
    **{f"push{k}": (f"button{k}",) for k in range(4)},
}
BODIES = frozenset(_LAYOUT)
JOINTS = tuple(name for names in _LAYOUT.values() for name in names)


def _parts(scene):
    if scene["code"][0] not in "CD":
        raise ValueError("expected a Stage 3 freight or conveyor station")
    bodies = [b for b in scene["bodies"] if b["name"] in BODIES]
    by_name = {b["name"]: b for b in bodies}
    if (len(bodies) != len(_LAYOUT) or set(by_name) != BODIES or
            len({b["id"] for b in bodies}) != len(bodies)):
        raise ValueError("incomplete or duplicated logistics equipment")
    for name, expected in _LAYOUT.items():
        b = by_name[name]
        if b["parent"] != 0 or tuple(j["name"] for j in b["joints"]) != expected:
            raise ValueError("unexpected structure for " + name)
        for j in b["joints"]:
            i = JOINTS.index(j["name"])
            if (j["kind"] != ("angular" if j["name"] == "agv_yaw" else "linear")
                    or j["q_index"] != 16 + i or j["motor"] != (16 + i if i < 4 else None)
                    or j["q"] != scene["qpos"][j["q_index"]] or not np.isfinite(j["q"])
                    or j["friction"] != 0):
                raise ValueError("unexpected logistics joint " + j["name"])
    return by_name


def ordered(scene, dof_names=JOINTS):
    """Return (source qpos indices, baseline q) in the requested tensor order.

    Use the actual articulation's dof_names after reset. Read measured positions
    as qpos[indices] = measured + baseline and qvel[indices] = measured_velocity.
    Never assume the PhysX articulation uses the MuJoCo depth-first order.
    """
    parts = _parts(scene)
    joints = {j["name"]: j for b in parts.values() for j in b["joints"]}
    names = tuple(dof_names)
    if len(names) != len(joints) or set(names) != set(joints):
        raise ValueError("unexpected PhysX logistics DOFs")
    indices = np.asarray([joints[n]["q_index"] for n in names], dtype=np.intp)
    q0 = np.asarray([joints[n]["q"] for n in names], dtype=np.float64)
    return indices, q0


def targets(ctrl, indices, baseline):
    """Map one or more full source position commands to PhysX drive targets.

    ctrl[..., 16:20] contains AGV x, y, yaw and carrier x commands. The last
    four source joints have only zero-rest spring drives. No controller can
    lower a key by sending a target via this function.
    """
    ctrl = np.asarray(ctrl)
    if ctrl.ndim < 1 or ctrl.shape[-1] != 20:
        raise ValueError("expected full 20-channel position commands")
    command = np.zeros(ctrl.shape[:-1] + (8,), dtype=ctrl.dtype)
    command[..., :4] = ctrl[..., 16:20]
    return command[..., np.asarray(indices) - 16] - baseline


def build(stage, root, scene, pack, offset):
    """Install the 8-DOF mechanism under root/Line, after station construction.

    Returns (articulation path, {original body id: USD path}, source q indices,
    q baseline). The last two are in JOINTS order. For a live articulation call
    ordered(scene, articulation.dof_names) before indexing its tensors.
    """
    from pxr import Gf, UsdGeom, UsdPhysics as P, UsdShade, PhysxSchema as X
    from .usd import geo, joint, pose, quat, vec

    parts = _parts(scene)
    offset = np.asarray(offset, dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("invalid station offset")
    root = str(root).rstrip("/")
    path = root + "/Line"
    if stage.GetPrimAtPath(path):
        raise ValueError("duplicate line articulation at " + path)
    if not stage.GetPrimAtPath(root):
        x = UsdGeom.Xform.Define(stage, root)
        x.AddTranslateOp().Set(Gf.Vec3d(*map(float, offset)))
    line = UsdGeom.Xform.Define(stage, path).GetPrim()
    P.ArticulationRootAPI.Apply(line)
    art = X.PhysxArticulationAPI.Apply(line)
    art.CreateEnabledSelfCollisionsAttr(True)
    art.CreateSolverPositionIterationCountAttr(32)
    art.CreateSolverVelocityIterationCountAttr(8)
    art.CreateSleepThresholdAttr(0.)
    art.CreateStabilizationThresholdAttr(0.)
    paths, materials = {}, {}

    def link(key, b):
        b = dict(b, path=path + "/" + key)
        x = UsdGeom.Xform.Define(stage, b["path"])
        pose(x, b)
        body = x.GetPrim()
        P.RigidBodyAPI.Apply(body)
        mass = P.MassAPI.Apply(body)
        mass.CreateMassAttr(b["mass"])
        mass.CreateCenterOfMassAttr(vec(b["com"]))
        mass.CreatePrincipalAxesAttr(quat(b["axes"]))
        mass.CreateDiagonalInertiaAttr(vec(b["inertia"]))
        dyn = X.PhysxRigidBodyAPI.Apply(body)
        dyn.CreateDisableGravityAttr(not b["gravity"])
        dyn.CreateSleepThresholdAttr(0.)
        dyn.CreateLinearDampingAttr(0.)
        dyn.CreateAngularDampingAttr(0.)
        return b

    # PhysX requires one incoming joint per link. Two unloaded 1 g slides
    # split the source AGV's planar X/Y/yaw chain. They have no contact shapes.
    helper = dict(id=-1, xyz=[0., 0., 0.], quat=[1., 0., 0., 0.], gravity=False,
                  mass=.001, com=[0.] * 3, inertia=[1.e-5] * 3, axes=[1., 0., 0., 0.])
    base = link("base", helper)
    world = dict(helper, id=0)
    joint(stage, path + "/mount", base, world, None, offset, False)
    for name in _LAYOUT:
        source = parts[name]
        parent = base
        for i, j in enumerate(source["joints"]):
            if i + 1 == len(source["joints"]):
                b = link("body_%d_%s" % (source["id"], name), source)
                paths[b["id"]] = b["path"]
            else:
                b = link("slide_%d" % i, dict(helper, xyz=source["xyz"]))
            joint(stage, path + "/" + j["name"], b, parent, j, offset, False)
            parent = b

        for g in source["geoms"]:
            prim = geo(stage, b["path"] + "/g%d" % g["id"], g, pack)
            c, a = g["mask"]
            if not (c or a):
                continue  # C: absent keys. D03/D04/D06: absent AGV.
            if (c, a) != (1, 7):
                raise ValueError("unmapped logistics contact mask")
            P.CollisionAPI.Apply(prim)
            if g["kind"] == "mesh":
                P.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            opt = X.PhysxCollisionAPI.Apply(prim)
            opt.CreateContactOffsetAttr(.0005)
            opt.CreateRestOffsetAttr(0.)
            mu = g["friction"][0]
            if mu not in materials:
                mat = UsdShade.Material.Define(stage, root + "/lineSurface%d" % len(materials))
                surface = P.MaterialAPI.Apply(mat.GetPrim())
                surface.CreateStaticFrictionAttr(mu)
                surface.CreateDynamicFrictionAttr(mu)
                surface.CreateRestitutionAttr(0.)
                X.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr("max")
                materials[mu] = mat
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                materials[mu], UsdShade.Tokens.weakerThanDescendants, "physics")
        if any(any(g["mask"]) for g in source["geoms"]):
            X.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(b["path"])).CreateThresholdAttr(0.)

    indices, q0 = ordered(scene)
    return path, paths, indices.tolist(), q0
