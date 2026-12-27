"""Fixed-base AUBO i10H + i5H, m/kg/s, Z-up. Inputs are radians and metres.

Each moving link is a PhysX body. Only joint drives are commanded after reset.
The OEM link inertia tensors are aggregated with the custom tool via Steiner's
theorem. Gravity compensation on the arms is idealised, as in the source rig.
"""
from pathlib import Path
from math import sin, cos, pi
from functools import lru_cache
import xml.etree.ElementTree as ET
import numpy as np

DATA = Path(__file__).resolve().parent/"rig_data"
NAMES = ("i10H","i5H")
BASES = ((-.89,.37,.70),(.65,.30,.70))
SHIFT = .083
PAD_CENTER = .1675
TIP = .176
KP = ((62000,70000,48000,9700,8800,7700),(43000,43000,28000,9200,8300,7300))
KD = ((1550,1800,760,130,100,70),(820,810,390,115,91,66))
ARMATURE = (.42,.42,.25,.07,.06,.05,.003,.003)
FACT = 180/pi
FINGER_SPEED = .36  # assumed m/s; not a manufacturer value
PAD_FRICTION = (1.5,1.2)
# Pad contact-patch model. Effective radius bounded by pad half-size.
MIN_PATCH = .006

def _xyz(element, field="xyz"):
    return np.fromstring(element.get(field),sep=" ")

def _rz(t):
    return np.array([[cos(t),-sin(t),0],[sin(t),cos(t),0],[0,0,1.]])

def _rpy(r,p,y):
    rx=np.array([[1.,0,0],[0,cos(r),-sin(r)],[0,sin(r),cos(r)]])
    ry=np.array([[cos(p),0,sin(p)],[0,1.,0],[-sin(p),0,cos(p)]])
    return _rz(y) @ ry @ rx

@lru_cache(None)
def _load(i):
    doc=ET.parse(DATA.parent/"vendor/llm/sim/aubo/urdf"/("aubo_"+NAMES[i]+".urdf")).getroot()
    by_name={l.get("name"):l for l in doc.findall("link")}
    joints={j.find("parent").get("link"):j for j in doc.findall("joint[@type='revolute']")}
    links=[by_name["base_link"]]
    chain=[]
    for k in range(6):
        j=joints[links[-1].get("name")]
        assert np.allclose(_xyz(j.find("axis")),[0,0,1])
        o=j.find("origin")
        chain.append((j.get("name"),_xyz(o),_rpy(*_xyz(o,"rpy")),j.find("limit")))
        links.append(by_name[j.find("child").get("link")])
    return links,chain

def params(i):
    """Per joint [Kp, Kd, max effort, max speed, lower, upper] in SI."""
    p=[]
    for k,(_,_,_,lim) in enumerate(_load(i)[1]):
        p.append([KP[i][k],KD[i][k]]+[float(lim.get(v)) for v in ('effort','velocity','lower','upper')])
    return np.array(p+[[2500,17,18,FINGER_SPEED,.004,.060]]*2,float)

def fk(i,q):
    """Absolute link and finger transforms, in the same order as the URDF then jaw0/1."""
    pos,R=np.array(BASES[i]),np.eye(3)
    result=[(pos,R)]
    for v,(_,offset,r,_) in zip(q,_load(i)[1]):
        pos=pos+R@offset
        R=R@r@_rz(v)
        result.append((pos,R))
    for j in (0,1):
        result.append((pos+R@np.array([(1-2*i)*SHIFT,(2*j-1)*q[6+j],0]),R))
    return result

def _box(m,c,size):
    s2=np.square(size)
    return m,np.array(c),np.diag(m/12*(s2.sum()-s2))

def _mass(i,k):
    shift=(1-2*i)*SHIFT
    if k<7:
        b=_load(i)[0][k].find('inertial')
        t=b.find('inertia')
        assert np.allclose(_xyz(b.find('origin'),'rpy'),0)
        I=np.array([[float(t.get('i'+''.join(sorted((x,y))))) for y in 'xyz'] for x in 'xyz'])
        parts=[(float(b.find('mass').get('value')),_xyz(b.find('origin')),I)]
        if k==6:
            m,r,h=.12,.032,.048
            parts.extend([(m,np.array([0,0,.024]),m/12*np.diag([3*r*r+h*h]*2+[6*r*r])),
                _box(.13,[shift/2,0,.061],[SHIFT+.034,.044,.03]),
                _box(.13,[shift,0,.085],[.03,.136,.034])])
    else:
        parts=[_box(.018,[0,0,.129],[.018,.008,.054]),_box(.012,[0,0,PAD_CENTER],[.025,.010,.023])]
    mass=sum(p[0] for p in parts)
    center=sum(p[0]*p[1] for p in parts)/mass
    inertia=np.zeros((3,3))
    for m,c,t in parts:
        d=c-center
        inertia+=t+m*((d@d)*np.eye(3)-np.outer(d,d))
    v,R=np.linalg.eigh(inertia)
    if np.linalg.det(R)<0:
        R[:,2]*=-1
    assert min(v)>0
    return mass,center,v,R

def _vec(a):
    return Gf.Vec3f(*map(float,a))

def _quat(r):
    q=Gf.Matrix3d(*map(float,r.T.flatten())).ExtractRotation().GetQuat()
    return Gf.Quatf(float(q.GetReal()),_vec(q.GetImaginary()))

def _body(stage,path,i,k,tf):
    pos,R=tf
    x=UsdGeom.Xform.Define(stage,path)
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)))
    x.AddOrientOp().Set(_quat(R))
    prim=x.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    dyn=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    dyn.CreateDisableGravityAttr(True)
    dyn.CreateAngularDampingAttr(0.)
    dyn.CreateLinearDampingAttr(0.)
    mass,c,v,axes=_mass(i,k)
    api=UsdPhysics.MassAPI.Apply(prim)
    api.CreateMassAttr(mass)
    api.CreateCenterOfMassAttr(_vec(c))
    api.CreateDiagonalInertiaAttr(_vec(v))
    api.CreatePrincipalAxesAttr(_quat(axes))
    return prim

def _connect(stage,path,parent,child,p,R0,R1):
    joint=UsdPhysics.FixedJoint.Define(stage,path)
    _frames(joint,parent,child,p,R0,R1)

def _frames(joint,parent,child,p,R0,R1):
    if parent:
        joint.CreateBody0Rel().SetTargets([parent])
    joint.CreateBody1Rel().SetTargets([child])
    joint.CreateLocalPos0Attr(_vec(p))
    joint.CreateLocalRot0Attr(_quat(R0))
    joint.CreateLocalPos1Attr(_vec((0,0,0)))
    joint.CreateLocalRot1Attr(_quat(R1))
    joint.CreateCollisionEnabledAttr(False)

def _motor(stage,path,parent,child,i,k,q):
    angular=k<6
    scale=FACT if angular else 1.
    mode='angular' if angular else 'linear'
    if angular:
        name,p,R,_=_load(i)[1][k]
        joint=UsdPhysics.RevoluteJoint.Define(stage,path+'/'+name)
        joint.CreateAxisAttr('Z')
        _frames(joint,parent,child,p,R,np.eye(3))
    else:
        j=k-6
        joint=UsdPhysics.PrismaticJoint.Define(stage,path+'/jaw'+str(j))
        joint.CreateAxisAttr('Y')
        R=_rz(pi if j==0 else 0.)
        _frames(joint,parent,child,[(1-2*i)*SHIFT,0,0],R,R)
    kp,kd,torque,velocity,lo,hi=map(float,params(i)[k])
    if not lo<=q<=hi:
        raise ValueError(f"out of range at startup: arm {i} joint {k} = {q}")
    joint.CreateLowerLimitAttr(lo*scale)
    joint.CreateUpperLimitAttr(hi*scale)
    prim=joint.GetPrim()
    api=PhysxSchema.PhysxJointAPI.Apply(prim)
    api.CreateArmatureAttr(ARMATURE[k])
    api.CreateMaxJointVelocityAttr(velocity*scale)
    drive=UsdPhysics.DriveAPI.Apply(prim,mode)
    drive.CreateTypeAttr('force')
    drive.CreateStiffnessAttr(kp/scale)
    drive.CreateDampingAttr(kd/scale)
    drive.CreateMaxForceAttr(torque)
    drive.CreateTargetPositionAttr(float(q)*scale)
    drive.CreateTargetVelocityAttr(0.)
    state=PhysxSchema.JointStateAPI.Apply(prim,mode)
    state.CreatePositionAttr(float(q)*scale)
    state.CreateVelocityAttr(0.)

def _material(stage,name,color,rough,metal):
    path='/World/AuboMaterials/'+name
    mat=UsdShade.Material.Define(stage,path)
    surf=UsdShade.Shader.Define(stage,path+'/Surface')
    surf.CreateIdAttr('UsdPreviewSurface')
    surf.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(_vec(color))
    surf.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
    surf.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(),'surface')
    return mat,color

def _palette(stage):
    table={
        'shell': ((.70,.75,.80),.31,.25),
        'mount': ((.09,.121,.154),.35,.72),
        'silver': ((.46,.50,.56),.24,.84),
        'dark': ((.035,.042,.052),.30,.48),
        'rubber': ((.013,.017,.023),.72,0.),
        'blue': ((.012,.227,.68),.30,.29),
        'orange': ((.99,.238,.018),.32,.25),
    }
    palette={n:_material(stage,n,*spec) for n,spec in table.items()}
    pad=palette['rubber'][0].GetPrim()
    physics=UsdPhysics.MaterialAPI.Apply(pad)
    physics.CreateStaticFrictionAttr(PAD_FRICTION[0])
    physics.CreateDynamicFrictionAttr(PAD_FRICTION[1])
    physics.CreateRestitutionAttr(0.)
    PhysxSchema.PhysxMaterialAPI.Apply(pad).CreateFrictionCombineModeAttr("max")
    return palette

def _bind(geo,spec):
    mat,rgb=spec
    geo.CreateDisplayColorAttr([_vec(rgb)])
    UsdShade.MaterialBindingAPI.Apply(geo.GetPrim()).Bind(mat)

def _collider(geo,pad=False):
    prim=geo.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    api=PhysxSchema.PhysxCollisionAPI.Apply(prim)
    api.CreateContactOffsetAttr(.0005)
    api.CreateRestOffsetAttr(0.)
    if pad:
        api.CreateTorsionalPatchRadiusAttr(.018)
        api.CreateMinTorsionalPatchRadiusAttr(MIN_PATCH)

def _mesh(stage,path,pts,mat=None):
    m=UsdGeom.Mesh.Define(stage,path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts[:,:3],dtype='f4')))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(pts),dtype='i4')))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(pts)//3,3,dtype='i4')))
    m.CreateSubdivisionSchemeAttr('none')
    if mat is None:
        _collider(m)
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
        m.CreateVisibilityAttr("invisible")
    else:
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts[:,3:],dtype='f4')))
        m.SetNormalsInterpolation('vertex')
        m.CreateDoubleSidedAttr(True)
        _bind(m,mat)
    return m

def _boxgeom(stage,path,pos,dims,mat,collision=True):
    geom=UsdGeom.Cube.Define(stage,path)
    geom.CreateSizeAttr(1.)
    geom.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)))
    geom.AddScaleOp().Set(_vec(dims))
    _bind(geom,mat)
    if collision:
        _collider(geom,path.endswith('/pad'))

def _cyl(stage,path,pos,r,h,mat,collision=False,axis='Z'):
    geom=UsdGeom.Cylinder.Define(stage,path)
    geom.CreateAxisAttr(axis)
    geom.CreateRadiusAttr(r)
    geom.CreateHeightAttr(h)
    geom.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)))
    _bind(geom,mat)
    if collision:
        _collider(geom)

def _tool(stage,path,i,mat,accent):
    shift=(1-2*i)*SHIFT
    _cyl(stage,path+'/flange',(0,0,.024),.032,.048,mat['mount'],True)
    _cyl(stage,path+'/adapter',(0,0,.008),.0322,.008,mat['silver'])
    _cyl(stage,path+'/gasket',(0,0,.040),.0323,.002,mat['dark'])
    _boxgeom(stage,path+'/bridge',(shift/2,0,.061),(SHIFT+.034,.044,.03),mat['mount'])
    _boxgeom(stage,path+'/palm',(shift,0,.085),(.030,.136,.034),mat[accent])
    _boxgeom(stage,path+'/slide',(shift,0,.102),(.024,.133,.002),mat['dark'],False)
    _boxgeom(stage,path+'/runner',(shift,0,.103),(.013,.131,.001),mat['silver'],False)
    for k,s in enumerate((-1,1)):
        _boxgeom(stage,path+'/end_cap'+str(k),(shift,s*.0666,.085),(.0302,.004,.0342),mat['dark'],False)
        for j,d in enumerate((-1,1)):
            _cyl(stage,path+f'/screw_{k}_{j}',(shift+d*.0152,s*.056,.085),.0025,.0008,mat['silver'],False,'X')

def build(stage,q0):
    """Build both arms under /World. Return fixed-base articulation prim paths."""
    global Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
    poses=np.asarray(q0,dtype=float).reshape(2,8)
    roots=[]
    palette=_palette(stage)
    with np.load(DATA/'links.npz',allow_pickle=False) as meshes:
        for i,arm in enumerate(NAMES):
            accent=('blue','orange')[i]
            root='/World/'+arm
            roots.append(root)
            prim=UsdGeom.Xform.Define(stage,root).GetPrim()
            UsdPhysics.ArticulationRootAPI.Apply(prim)
            art=PhysxSchema.PhysxArticulationAPI.Apply(prim)
            art.CreateEnabledSelfCollisionsAttr(True)
            art.CreateSolverPositionIterationCountAttr(24)
            art.CreateSolverVelocityIterationCountAttr(4)
            art.CreateSleepThresholdAttr(0.)
            art.CreateStabilizationThresholdAttr(0.)
            links,_=_load(i)
            bodies=[root+'/'+b.get('name') for b in links]+[root+'/jaw0',root+'/jaw1']
            for k,tf in enumerate(fk(i,poses[i])):
                path=bodies[k]
                _body(stage,path,i,k,tf)
                if k<7:
                    key=f'a{i}l{k}'
                    _mesh(stage,path+'/collision',meshes[key+'c'])
                    for j in (0,1):
                        subkey=key+'v'+str(j)
                        if subkey in meshes:
                            paint=accent if j else ('mount' if k in (0,6) else 'shell')
                            _mesh(stage,path+'/finish'+str(j),meshes[subkey],palette[paint])
                    if k==6:
                        _tool(stage,path,i,palette,accent)
                else:
                    _boxgeom(stage,path+'/stem',(0,0,.129),(.018,.008,.054),palette['silver'])
                    _boxgeom(stage,path+'/pad',(0,0,PAD_CENTER),(.025,.010,.023),palette['rubber'])
                    _boxgeom(stage,path+'/block',(0,0,.109),(.023,.012,.012),palette['mount'],False)
            joint_root=root+'/Joints'
            UsdGeom.Scope.Define(stage,joint_root)
            _connect(stage,joint_root+'/base',None,bodies[0],BASES[i],np.eye(3),np.eye(3))
            for k in range(8):
                _motor(stage,joint_root,bodies[min(k,6)],bodies[k+1],i,k,poses[i,k])
    return roots

