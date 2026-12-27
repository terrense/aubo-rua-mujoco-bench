"""Build live 1.1 workshop hardware from compiled source geometry. No motion replay."""
from pathlib import Path
import math
import numpy as np
from pxr import UsdGeom, UsdPhysics, PhysxSchema, Gf, UsdShade
import rig, scene

def v3(v): return Gf.Vec3f(*map(float,v))
def quat(q): return Gf.Quatf(*map(float,q))
I=np.eye(3)

def mechanism(stage, m):

    root=UsdGeom.Xform.Define(stage,'/Line').GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(root)
    art=PhysxSchema.PhysxArticulationAPI.Apply(root)
    art.CreateEnabledSelfCollisionsAttr(True)
    art.CreateSolverPositionIterationCountAttr(32)
    art.CreateSolverVelocityIterationCountAttr(8)
    art.CreateSleepThresholdAttr(0.)
    art.CreateStabilizationThresholdAttr(0.)
    def body(name,pos,b=None):
        path='/Line/'+name
        node=UsdGeom.Xform.Define(stage,path)
        scene._pose(node,pos)
        p=node.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(p)
        rb=PhysxSchema.PhysxRigidBodyAPI.Apply(p)
        rb.CreateDisableGravityAttr(True)
        rb.CreateLinearDampingAttr(0.)
        rb.CreateAngularDampingAttr(0.)
        mass=UsdPhysics.MassAPI.Apply(p)
        mass.CreateMassAttr(float(b.mass[0]) if b is not None else .001)
        mass.CreateCenterOfMassAttr(v3(b.ipos if b is not None else [0.]*3))
        mass.CreatePrincipalAxesAttr(quat(b.iquat if b is not None else [1.,0.,0.,0.]))
        mass.CreateDiagonalInertiaAttr(v3(b.inertia if b is not None else [1.e-5]*3))
        return path
    base=body('root',[0.,0.,0.])
    rig._connect(stage,'/Line/mount',None,base,[0.,0.,0.],I,I)
    names=['agv_x','agv_y','agv_yaw','belt_x',*['button'+str(i) for i in range(4)]]
    for n,name in enumerate(names):
        b=m.body(['agv','agv','agv','carrier','push0','push1','push2','push3'][n])
        child=body(['xslide','yslide'][n] if n<2 else b.name,b.pos,b if n>=2 else None)
        parent={1:'/Line/xslide',2:'/Line/yslide'}.get(n,base)
        rot=np.diag([1.,-1.,-1.]) if n>=4 else I
        angular=n==2
        cls=UsdPhysics.RevoluteJoint if angular else UsdPhysics.PrismaticJoint
        joint=cls.Define(stage,'/Line/'+name)
        joint.CreateAxisAttr(('X','Y','Z','X','Z','Z','Z','Z')[n])
        rig._frames(joint,parent,child,np.zeros(3) if n in [1,2] else b.pos,rot,rot)
        scale=180/math.pi if angular else 1.
        if not angular:
            lo,hi=map(float,m.joint(name).range)
            joint.CreateLowerLimitAttr(lo)
            joint.CreateUpperLimitAttr(hi)
        mode='angular' if angular else 'linear'
        drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),mode)
        drive.CreateTypeAttr('force')
        kp,kd=[(16500,694),(16500,694),(850,35),(10500,242),*[(480,9)]*4][n]
        drive.CreateStiffnessAttr(kp/scale)
        drive.CreateDampingAttr(kd/scale)
        drive.CreateTargetPositionAttr(0.)
        drive.CreateTargetVelocityAttr(0.)
    return names

def build(stage,s,render):

    m=s.m
    rig.BASES=tuple(tuple(m.body(n+'_base_link').pos) for n in rig.NAMES)
    arms=rig.build(stage,s.q[:16].reshape(2,8))
    names=mechanism(stage,m)
    mat=scene._physics_material(stage)
    scene.ORIGIN=s.d.qpos[-7:-4].copy()
    scene.YAW_DEG=math.degrees(2*math.atan2(s.d.qpos[-1],s.d.qpos[-4]))
    scene._item(stage,mat,False)
    if render:
        scene._microphone(False).commit(stage,'/Item/Appearance')
        scene.lights(stage)
    stat={}
    colors={}
    lights={}
    for k in range(m.ngeom):
        g=m.geom(k)
        b=m.body(int(g.bodyid[0])).name
        if b not in ['world','carrier','agv','push0','push1','push2','push3']:continue
        collision=bool(g.contype[0] or g.conaffinity[0])
        if not collision and not render:continue
        path=('/Workshop' if b=='world' else '/Line/'+b)+'/part'+str(k)
        t=int(g.type[0])
        if t==0:
            geo=scene._box(stage,path,(-.5,0.,-.025),(8.,7.,.05))
        elif t==6:
            geo=scene._box(stage,path,g.pos,2*g.size)
        elif t==5:
            geo=UsdGeom.Cylinder.Define(stage,path)
            geo.CreateRadiusAttr(float(g.size[0]))
            geo.CreateHeightAttr(float(g.size[1])*2)
            scene._pose(geo,g.pos)
            geo.AddOrientOp().Set(quat(g.quat))
        else:
            if collision:raise RuntimeError((g.name,t))
            continue
        if collision:
            rig._collider(geo)
            UsdShade.MaterialBindingAPI.Apply(geo.GetPrim()).Bind(mat,UsdShade.Tokens.weakerThanDescendants,'physics')
            if b=='world':stat[path]=k
        if render:
            key=tuple(g.rgba) if g.name!='floor' else (.24,.29,.32,1.)
            if key not in colors:
                rgb=np.power(np.array(key[:3]),1.65)
                paint=rig._material(stage,'fixture'+str(len(colors)),rgb,.44,.24)
                if key[3]<1.:
                    from pxr import Sdf
                    shader=UsdShade.Shader.Get(stage,paint[0].GetPath().AppendChild('Surface'))
                    shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(float(key[3]))
                colors[key]=paint
            rig._bind(geo,colors[key])
            if g.name.startswith(('lamp','alert')):lights[g.name]=geo
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
    return arms,names,stat,lights


def cpu(a):return a.detach().cpu().numpy()
class Sensors:
    def __init__(self,stage,stat,sim,s):
        self.m=s.m
        self.stat=stat
        names=[str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()) not in ('/Line/root','/Line/xslide','/Line/yslide')]
        filters=list(stat)+[p for p in names if p!='/Item']
        self.view=v=sim.create_rigid_contact_view(names,filter_patterns=[filters for p in names],
                                               max_contact_data_count=768)
        self.names=list(v.sensor_paths)
        self.filters=v.filter_paths
        if set(self.names)!=set(names) or any(set(row)!=set(filters) for row in self.filters):
            raise ValueError('Incomplete pair sensors')
        self.jaws=sim.create_rigid_body_view([n for n in names if '/jaw' in n])
        self.paths=list(self.jaws.prim_paths)
        self.rows=[]
        self.ids={}
        for p in self.names:
            if p.startswith('/World/'):
                _,_,arm,link=p.split('/')
                if link.startswith('jaw'):
                    self.ids[p]=self.m.geom(arm+'_'+link+'_pad').id
                else:
                    j=[a.get('name') for a in rig._load(rig.NAMES.index(arm))[0]].index(link)
                    self.ids[p]=self.m.geom(arm+'_link'+str(j)).id
            if p.startswith('/Line/push'):
                self.ids[p]=self.m.geom('cap'+p[-1]).id
        self.ids.update(stat)
        for p,b in [('/Line/agv','cart'),('/Line/carrier','tray'),('/Item','slice0')]:
            self.ids[p]=self.m.geom(b).id

    def sample(self,tensors):
        # One synchronized device-to-host transfer. Reinterpret the two
        # integer buffers as bytes to preserve their native 32-bit counts.
        import torch
        d=self.view.get_contact_data(1.)
        if not d[4].is_cuda:raise RuntimeError('GPU contact view required')
        arrays=[*tensors,*d,self.jaws.get_transforms()]
        widths=[a.numel()*a.element_size() for a in arrays]
        packed=cpu(torch.cat([a.contiguous().view(torch.uint8).flatten() for a in arrays]))
        data=[]
        start=0
        for a,n in zip(arrays,widths):
            dtype=np.dtype(str(a.dtype).split('.')[-1])
            data.append(np.frombuffer(packed,dtype=dtype,count=a.numel(),offset=start).reshape(a.shape))
            start+=n
        self.snap=data[-7:]
        return np.concatenate([a.ravel() for a in data[:-7]])

    def read(self,k,q):
        imp,point,normal,sep,count,start,poses=self.snap
        imp=imp.reshape(-1)
        sep=sep.reshape(-1)
        if not count.any():return []
        if count.sum()>=len(imp):raise ValueError('pair sensor saturated')
        pairs=set()

        for i,j in zip(*np.nonzero(count)):
            a,b=self.names[i],self.filters[i][j]

            ind=int(start[i,j])
            for n in range(ind,ind+int(count[i,j])):
                if n<0 or n>=len(imp):raise ValueError('missing contact')
                ids=[self.ids[a],self.ids[b]]
                extra=[]
                for ix,p in enumerate([a,b]):
                    if p in ('/Line/agv','/Line/carrier'):
                        # Body IDs group the tray floor and four walls. Require
                        # a horizontal contact at top height before scoring support.
                        car=p.endswith('agv')
                        x,y,z=point[n]
                        if car:
                            dx=x+3.88-q[16];dy=y+1.65-q[17]
                            ca,sa=math.cos(q[18]),math.sin(q[18])
                            u,v=dx*ca+dy*sa,-dx*sa+dy*ca
                            h,hw,hh,prefix=.433,.211,.165,'cart_wall_'
                        else:u,v,h,hw,hh,prefix=x+.242-q[19],y,.665,.181,.110,'rim_'
                        if not (abs(z-h)<.002 and abs(normal[n,2])>.94 and abs(u)<=hw+.001 and abs(v)<=hh+.001):
                            edge='x' if abs(u)-hw>abs(v)-hh else 'y'
                            sign='1' if (u if edge=='x' else v)>0 else '-1'
                            ids[ix]=self.m.geom(prefix+edge+sign).id
                    if p in self.paths:

                        tf=poses[self.paths.index(p)]
                        w=tf[6];r=tf[3:6]
                        delta=point[n]-tf[:3]
                        local=delta+2*np.cross(r,np.cross(r,delta)-w*delta)
                        extra=list(tf)
                        if not (abs(local[0])<=.0135 and abs(local[1])<=.006 and .155<=local[2]<=.180):
                            ids[ix]-=1 # finger stem
                self.rows.append([k,i,j,*ids,*point[n],*normal[n],sep[n],imp[n],*(extra or [0.]*7)])
                # Positive separating gaps are speculative, not touches.
                if abs(imp[n])>0 or sep[n]<=0:pairs.add(tuple(ids))
        return sorted(pairs)


