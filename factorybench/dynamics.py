"""GPU physics adapter. World-frame quaternions on the tensor interface are xyzw."""
import re
import math
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from pxr import PhysxSchema as X
from . import DT
from . import line, usd, microphone
from .contact import jaw_mapper


def cuda(x):
    return torch.as_tensor(x,dtype=torch.float32,device="cuda:0")


def host(tensors):
    """One fence for joint, rigid body and pair contact readback."""
    a=torch.cat([t.contiguous().view(torch.uint8).reshape(-1) for t in tensors]).cpu().numpy()
    i=0
    for t in tensors:
        yield np.frombuffer(a,dtype=str(t.dtype)[6:],count=t.numel(),offset=i).reshape(t.shape)
        i+=t.numel()*t.element_size()


def local(x,q):
    # inverse rotation without forming a matrix, q = xyzw
    a,b,c,w=q
    u,v,t=x
    f,g,h=2*(b*t-c*v),2*(c*u-a*t),2*(a*v-b*u)
    return (u-w*f+b*h-c*g, v-w*g+c*f-a*h, t-w*h+a*g-b*f)


class Group:
    """Convert absolute controller targets and archived zero offsets to drive coordinates."""
    def __init__(self,sim,paths):
        self.view=a=sim.create_articulation_view(list(paths))
        self.paths=list(a.prim_paths)
        if set(paths)!=set(self.paths):
            raise RuntimeError((list(paths),self.paths))
        self.ix=torch.arange(len(paths),device="cuda:0",dtype=torch.int32)
        self.units=[]
        for row,p in enumerate(self.paths):
            names=a.get_metatype(row).dof_names
            cell,typ=paths[p]
            if typ=="Line":
                order,base=line.ordered(cell.scene,names)
            else:
                ids={f'joint_{b["id"]}':j["q_index"] for b in cell.bodies if b["name"].startswith(typ)
                     for j in b["joints"]}
                order=np.array([ids[n] for n in names])
                base=cell.init[order]
            self.units.append((cell,order,base))
        self.rows=np.array([c.i for c,_,_ in self.units])[:,None]
        self.col=np.stack([j for _,j,_ in self.units])
        self.base=np.stack([b for _,_,b in self.units])
        self.controls=(self.rows,self.col)
        print("ART",len(self.paths),names,flush=True)

    def drive(self,command):
        f=command[:,self.rows,self.col].copy()
        f[0]-=self.base
        x=cuda(f)
        self.view.set_dof_position_targets(x[0],self.ix)
        self.view.set_dof_velocity_targets(x[1],self.ix)

    def receive(self,p,v):
        for i,(cell,order,base) in enumerate(self.units):
            cell.q[order]=p[i]+base
            cell.v[order]=v[i]


def resilient_press_tip(stage, root, geompath, mu):
    """Estimated local compliance at the loading edge of a rubber pressing tool."""
    from pxr import UsdPhysics, UsdShade
    mat=UsdShade.Material.Define(stage,root+"/press_tip")
    surface=UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    surface.CreateStaticFrictionAttr(mu)
    surface.CreateDynamicFrictionAttr(mu)
    surface.CreateRestitutionAttr(0.)
    model=X.PhysxMaterialAPI.Apply(mat.GetPrim())
    model.CreateFrictionCombineModeAttr("max")
    model.CreateCompliantContactAccelerationSpringAttr(False)
    model.CreateCompliantContactStiffnessAttr(20000.)
    model.CreateCompliantContactDampingAttr(20.)
    api=UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(geompath))
    api.Bind(mat,UsdShade.Tokens.weakerThanDescendants,"physics")


class Station:
    def __init__(self,stage,scene,pack,i,offset,shape,soft_tip=False):
        self.i=i
        self.offset=offset
        self.root=root=f"/World/S{i:03}"
        self.code=scene["code"]
        self.scene=scene
        self.init=np.array(scene["qpos"])
        self.q=self.init.copy()
        self.bodies=bodies=scene["bodies"]
        self.is_mic=microphone.refine(scene,shape)
        self.paths={}
        self.sensors={}
        self.static={}
        self.groups={}
        self.free=[]
        self.slides=[]
        self.kin={}
        self.geom={}
        self.roll=None
        self.prev=self.init.copy()
        self.line=self.code[0] in "CD"
        subset=[b for b in bodies if not (self.line and b["name"] in line.BODIES)]
        usd.install(stage,root,{**scene,"bodies":subset},pack,offset,True)
        if self.line:
            prefix,paths,_,_=line.build(stage,root,scene,pack,offset)
            self.paths.update(paths)
            self.groups[prefix]="Line"
        nfree=0
        motors={}
        for b in bodies:
            name=b["name"]
            prefix=name.split("_")[0]
            arm=prefix in ("i10H","i5H")
            index=b["id"]
            p=root
            if arm:
                p+="/"+prefix
                self.groups[p]=prefix
                art=X.PhysxArticulationAPI.Get(stage,p)
                art.CreateSleepThresholdAttr(0.)
                art.CreateStabilizationThresholdAttr(0.)
            if index not in self.paths:
                self.paths[index]=p+("/body_%d_"%index if index else "/static_")+re.sub("[^a-zA-Z0-9_]","_",name)
            path=self.paths[index]
            if not stage.GetPrimAtPath(path):
                raise ValueError(path)
            colliders=[g for g in b["geoms"] if any(g["mask"])]
            if colliders and index:
                X.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path)).CreateThresholdAttr(0.)
                self.sensors[path]=index
            for g in colliders:
                key=g["id"]
                self.geom[key]=g
                geompath=path+"/g%d"%key
                if not index:
                    self.static[geompath]=key
                if g["name"].endswith("_pad"):
                    opt=X.PhysxCollisionAPI.Get(stage,geompath)
                    opt.CreateTorsionalPatchRadiusAttr(.018)
                    opt.CreateMinTorsionalPatchRadiusAttr(.006)
                    if soft_tip and self.code in ("F01","F02") and prefix=="i10H":
                        resilient_press_tip(stage,root,geompath,g["friction"][0])
            if len(colliders)>1:
                self.kin[index]=self.mapper(colliders,b)
            elif colliders:
                self.kin[index]=colliders[0]["id"]
            for j in b["joints"]:
                a=j["q_index"]
                if j["motor"] is not None:
                    motors[j["motor"]]=j
                if j["kind"]=="free":
                    self.free.append((index,a,a-nfree,np.array(b["com"])))
                    if (self.is_mic or self.line or self.code=="B02") and name=="payload":
                        self.roll=(index,min(b["inertia"]))
                    nfree+=1
                elif not arm and not self.line:
                    self.slides.append((index,a,a-nfree,np.array(b["xyz"]),np.array(j["axis"]),
                                        j["kind"],Rotation.from_quat(np.roll(b["quat"],-1)).inv()))
        self.nu=len(motors)
        self.kv=np.array([motors[i]["kd"]/motors[i]["kp"] for i in range(self.nu)])
        if self.line:self.kv[19]=0.
        self.v=np.zeros(len(self.q)-nfree)
        self.last=self.init[:self.nu].copy()

    def mapper(self,geoms,body):
        if body["name"].endswith(("jaw0","jaw1")):
            return jaw_mapper(geoms)
        if all(g["kind"]=="mesh" or g["kind"]=="sphere" for g in geoms):
            bands=[(g["xyz"][0],g["id"]) for g in geoms]
            return lambda pt:min(bands,key=lambda p:abs(p[0]-pt[0]))[1]
        entries=[]
        for g in geoms:
            entries.append((g["id"],g["xyz"],np.roll(g["quat"],-1).tolist(),g["size"],g["kind"]))
        def closest(point):
            best=(math.inf,-1)
            for i,pos,rot,size,kind in entries:
                a,b,c=local((point[0]-pos[0],point[1]-pos[1],point[2]-pos[2]),rot)
                if kind=="box":
                    d=max(abs(a)-size[0],abs(b)-size[1],abs(c)-size[2])
                elif kind=="cylinder":
                    d=max(math.hypot(a,b)-size[0],abs(c)-size[1])
                else:
                    d=math.sqrt(a*a+b*b+c*c)-size[0]
                best=min(best,(abs(d),i))
            return best[1]
        return closest

    def accelerate(self,x,command):
        # Position lead in the archived controller includes Kd/Kp. Split it
        # into explicit position and velocity commands for the PhysX servo.
        speed=(x-self.last)/(DT+self.kv)
        self.last=x-self.kv*speed
        command[0,self.i,:self.nu]=self.last
        command[1,self.i,:self.nu]=speed
        if self.line:command[1,self.i,19]=0.

    def read(self,tf,velocity,contacts,tf_start):
        off=self.offset
        for body,j,k,com in self.free:
            i=self.rigid[body]
            self.q[j:j+3]=tf[i,:3]-off
            self.q[j+3]=tf[i,6]
            self.q[j+4:j+7]=tf[i,3:6]
            # PhysX linear velocities are at COM; MuJoCo free velocities
            # refer to the body origin. Angular velocities there are local.
            w=local(velocity[i,3:],tf[i,3:])
            self.v[k+3:k+6]=w
            a,b,c=w
            x,y,z=com
            cross=(b*z-c*y,c*x-a*z,a*y-b*x)
            self.v[k:k+3]=velocity[i,:3]-local(cross,(*tf[i,3:6],-tf[i,6]))
        for body,j,k,xyz,axis,typ,inv in self.slides:
            i=self.rigid[body]
            if typ=="linear":
                self.q[j]=self.init[j]+(tf[i,:3]-off-xyz)@axis
                self.v[k]=velocity[i,:3]@axis
            else:
                self.q[j]=self.init[j]+(Rotation.from_quat(tf[i,3:])*inv).as_rotvec()@axis
                self.v[k]=velocity[i,3:]@axis
        force,point,normal,sep,count,start=contacts
        if count.sum()>=len(force):
            raise RuntimeError("contact buffer full")
        pairs=[]
        details=[]
        load=0.
        held=False
        def identify(n,pt,sensor=False):
            if n<0:return -n-1
            key=self.kin[n]
            if isinstance(key,int):return key
            pose=tf_start[self.rigid[n]]
            p_local=local(pt-pose[:3],pose[3:])
            if sensor and distance>0 and hasattr(key,"sensor"):
                return key.sensor(p_local,local(normal[u],pose[3:]),distance)
            return key(p_local)
        for r,c in zip(*np.nonzero(count)):
            a=self.ids[r]
            b=self.filters[r][c]
            if b is None:raise RuntimeError("cross-station contact")
            if b>=0 and a>=b:continue
            begin=int(start[r,c])
            for u in range(begin,begin+count[r,c]):
                f=abs(float(force[u,0]))
                distance=float(sep[u,0])
                if not f and distance>0:continue
                pt=point[u]
                ia,ib=identify(a,pt,True),identify(b,pt)
                p=pt-off
                pairs.append((ia,ib,f,*p))
                details.append((*normal[u],distance,a,b))
                if self.roll:
                    body=self.roll[0]
                    other=ib if a==body else ia if b==body else None
                    if other is not None and self.geom[other]["name"].endswith("_pad"):held=True
                    if other is not None and self.geom[other]["name"] in ("cart","table_A","table_B","tray") and abs(normal[u,2])>.94:
                        load+=f*abs(float(normal[u,2]))
        return pairs,details,0. if held else load


class ContactBatch:
    """Single GPU readback. Filter padding names other isolated bodies and must carry no contacts."""
    def __init__(self,sim,stations,paths):
        keys=[list(t.static)+list(t.sensors) for t in stations]
        width=max(map(len,keys))
        biggest=max(keys,key=len)
        owners={}
        filters=[]
        for t,local in zip(stations,keys):
            t.rigid={i:paths[p] for i,p in t.paths.items() if p in paths}
            index=local+[p for p in biggest if p not in local][:width-len(local)]
            for p in t.sensors:
                owners[p]=t
                filters.append(index)
        self.view=sim.create_rigid_contact_view(list(owners),filter_patterns=filters,
                                               max_contact_data_count=160*len(stations))
        sensors=self.view.sensor_paths
        rows=self.view.filter_paths
        if len(sensors)!=len(owners) or set(sensors)!=set(owners):
            raise RuntimeError("missing GPU sensor")
        for t,expected in zip(stations,keys):
            ids=[i for i,p in enumerate(sensors) if owners[p] is t]
            t.sensor_rows=slice(min(ids),max(ids)+1) if ids==list(range(min(ids),max(ids)+1)) else ids
            t.ids=[t.sensors[sensors[i]] for i in ids]
            t.filters=[]
            for i in ids:
                row=rows[i]
                if len(row)!=width or not set(expected).issubset(row):
                    raise ValueError("missing GPU filter")
                t.filters.append([t.sensors[p] if p in t.sensors else -1-t.static[p] if p in t.static else None for p in row])

    def unpack(self,arrays):
        force,point,normal,sep,count,start=arrays
        if count.sum()>=len(force):raise RuntimeError("contact buffer saturated")
        self.data=(force,point,normal,sep)
        self.count,self.start=count,start

    def select(self,t):
        r=t.sensor_rows
        return (*self.data,self.count[r],self.start[r])
