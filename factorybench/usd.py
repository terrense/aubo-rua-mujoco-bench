"""Stage 3 SI frames to USD. Loaded only after AppLauncher starts."""
import hashlib
import math
import re
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import UsdGeom, UsdPhysics as P, UsdShade, PhysxSchema as X, Gf, Vt

def vec(a):
    return Gf.Vec3f(*map(float,a))

def quat(a):
    return Gf.Quatf(float(a[0]), vec(a[1:]))

def rotation(b):
    return Rotation.from_quat(np.roll(b["quat"], -1)).as_matrix()

def frame(m):
    return quat(np.roll(Rotation.from_matrix(m).as_quat(),1))

def pose(x,b):
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float,b["xyz"])))
    x.AddOrientOp().Set(quat(b["quat"]))

def geo(stage,path,g,pack):
    typ = g["kind"]
    size = g["size"]
    if typ in ("plane","box"):
        x = UsdGeom.Cube.Define(stage,path)
        x.CreateSizeAttr(1.)
        if typ=="plane":
            g = {**g,"xyz":[*g["xyz"][:2],g["xyz"][2]-.025]}
            size = [6.,6.,.025]
        pose(x,g)
        x.AddScaleOp().Set(vec(np.multiply(2,size)))
    elif typ=="mesh":
        key=g["mesh"]
        if not re.fullmatch("[0-9a-f]{64}",key):
            raise ValueError("invalid mesh")
        with np.load(pack/"meshes"/(key+".npz"),allow_pickle=False) as z:
            v,f=z["vertices"],z["faces"]
        if hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest()!=key:
            raise ValueError("mesh digest")
        x=UsdGeom.Mesh.Define(stage,path)
        x.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
        x.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f),3,np.int32)))
        x.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.reshape(-1)))
        x.CreateSubdivisionSchemeAttr("none")
        pose(x,g)
    else:
        if typ=="cylinder":
            x=UsdGeom.Cylinder.Define(stage,path)
            x.CreateAxisAttr("Z")
            x.CreateHeightAttr(2*size[1])
        elif typ=="sphere":
            x=UsdGeom.Sphere.Define(stage,path)
        else:
            raise ValueError(typ)
        x.CreateRadiusAttr(size[0])
        pose(x,g)
    if g["rgba"][3]<=0:
        x.CreateVisibilityAttr("invisible")
    else:
        x.CreateDisplayColorAttr([vec(g["rgba"][:3])])
        x.CreateDisplayOpacityAttr([g["rgba"][3]])
    return x.GetPrim()


def joint(stage,path,b,parent,j,offset,passive):
    # Joint frames coincide at the archived state. USD measures deltas from this pose.
    angular = j and j["kind"]=="angular"
    if j:
        z=np.array(j["axis"])
        z/=np.linalg.norm(z)
        x=np.cross(np.eye(3)[np.argmin(abs(z))],z)
        x/=np.linalg.norm(x)
        basis=np.column_stack((x,np.cross(z,x),z))
        origin=np.asarray(j["anchor"])
        api=(P.RevoluteJoint if angular else P.PrismaticJoint).Define(stage,path)
        api.CreateAxisAttr("Z")
        scale=180/math.pi if angular else 1.
        if j["limits"]:
            lo,hi=j["limits"]
            api.CreateLowerLimitAttr((lo-j["q"])*scale)
            api.CreateUpperLimitAttr((hi-j["q"])*scale)
        opt=X.PhysxJointAPI.Apply(api.GetPrim())
        opt.CreateArmatureAttr(j["armature"])
        mode="angular" if angular else "linear"
        if passive and j["friction"]>0 and b["name"].startswith("pin") and not angular:
            # Regularized dry friction with a force limit. No position target.
            # 30 mm/s transition speed is an estimate for the sliding guide.
            drive=P.DriveAPI.Apply(api.GetPrim(),mode)
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(0.)
            drive.CreateDampingAttr(j["kd"]+j["friction"]/.030)
            drive.CreateTargetVelocityAttr(0.)
            drive.CreateMaxForceAttr(j["friction"])
        elif j["kp"] or j["kd"]:
            drive=P.DriveAPI.Apply(api.GetPrim(),mode)
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(j["kp"]/scale)
            drive.CreateDampingAttr(j["kd"]/scale)
            drive.CreateTargetPositionAttr((j["target"]-j["q"])*scale)
            if j.get("force"):
                drive.CreateMaxForceAttr(max(map(abs,j["force"])))
    else:
        origin=np.array(b["xyz"])
        basis=rotation(b)
        api=P.FixedJoint.Define(stage,path)
    if parent["id"]:
        api.CreateBody0Rel().SetTargets([parent["path"]])
    api.CreateBody1Rel().SetTargets([b["path"]])
    api.CreateCollisionEnabledAttr(False)
    for k,part in enumerate((parent,b)):
        pos=rotation(part).T@(origin-np.array(part["xyz"]))
        if not part["id"]:
            pos+=offset
        getattr(api,"CreateLocalPos%dAttr"%k)(vec(pos))
        getattr(api,"CreateLocalRot%dAttr"%k)(frame(rotation(part).T@basis))
    return api


def install(stage,root,scene,pack,offset,passive):
    station=UsdGeom.Xform.Define(stage,root)
    station.AddTranslateOp().Set(Gf.Vec3d(*map(float,offset)))
    bodies=[dict(b) for b in scene["bodies"]]
    materials,groups,arms,observed={},{},{},[]
    for b in bodies:
        n=b["name"]
        prefix=n.split("_")[0]
        arm=prefix in ("i10H","i5H")
        if arm and prefix not in arms:
            node=UsdGeom.Xform.Define(stage,root+"/"+prefix)
            arms[prefix]=node
            P.ArticulationRootAPI.Apply(node.GetPrim())
            art=X.PhysxArticulationAPI.Apply(node.GetPrim())
            art.CreateEnabledSelfCollisionsAttr(False)
            art.CreateSolverPositionIterationCountAttr(32)
            art.CreateSolverVelocityIterationCountAttr(8)
        base=root+("/"+prefix if arm else "")
        path=base+("/body_%d_"%b["id"] if b["id"] else "/static_")+re.sub("[^a-zA-Z0-9_]","_",n)
        b["path"]=path
        body=UsdGeom.Xform.Define(stage,path)
        pose(body,b)
        if b["id"]:
            prim=body.GetPrim()
            rb=P.RigidBodyAPI.Apply(prim)
            mass=P.MassAPI.Apply(prim)
            mass.CreateMassAttr(b["mass"])
            mass.CreateCenterOfMassAttr(vec(b["com"]))
            mass.CreatePrincipalAxesAttr(quat(b["axes"]))
            mass.CreateDiagonalInertiaAttr(vec(b["inertia"]))
            dyn=X.PhysxRigidBodyAPI.Apply(prim)
            dyn.CreateDisableGravityAttr(not b["gravity"])
            dyn.CreateSolverPositionIterationCountAttr(32)
            dyn.CreateSolverVelocityIterationCountAttr(8)
            dyn.CreateSleepThresholdAttr(0.)
            dyn.CreateLinearDampingAttr(0.)
            dyn.CreateAngularDampingAttr(0.)
            js=b["joints"]
            if not arm:
                observed.append((path,n,np.array(b["xyz"])+offset,b["quat"]))
            if len(js)>1:
                if n!="agv":
                    raise ValueError("compound joint")
                # Park only the mobile base in this zero-command reset test.
                rb.CreateKinematicEnabledAttr(True)
            elif not js or js[0]["kind"]!="free":
                joint(stage,base+"/joint_%d"%b["id"],b,bodies[b["parent"]],js[0] if js else None,offset,passive)
        for g in b["geoms"]:
            p=geo(stage,path+"/g%d"%g["id"],g,pack)
            c,a=g["mask"]
            if not (c or a):
                continue
            P.CollisionAPI.Apply(p)
            if g["kind"]=="mesh":
                P.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
            if not c&a:
                if c not in groups:
                    grp=P.CollisionGroup.Define(stage,root+"/filter%d"%c)
                    grp.CreateFilteredGroupsRel().SetTargets([grp.GetPath()])
                    groups[c]=grp.GetCollidersCollectionAPI().CreateIncludesRel()
                groups[c].AddTarget(p.GetPath())
            opt=X.PhysxCollisionAPI.Apply(p)
            opt.CreateContactOffsetAttr(.0005)
            opt.CreateRestOffsetAttr(0.)
            mu=g["friction"][0]
            if mu not in materials:
                mat=UsdShade.Material.Define(stage,root+"/surface%d"%len(materials))
                surface=P.MaterialAPI.Apply(mat.GetPrim())
                surface.CreateStaticFrictionAttr(mu)
                surface.CreateDynamicFrictionAttr(mu)
                surface.CreateRestitutionAttr(0.)
                X.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr("max")
                materials[mu]=mat
            UsdShade.MaterialBindingAPI.Apply(p).Bind(materials[mu],UsdShade.Tokens.weakerThanDescendants,"physics")
    return observed

