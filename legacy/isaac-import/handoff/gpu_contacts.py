"""Native GPU contact pairs; identify pads using points in the actual jaw frame."""
import numpy as np

class PairSensors:
    def __init__(self,stage):
        from pxr import UsdPhysics
        from isaacsim.core.simulation_manager import SimulationManager
        sensors=[str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        filters=[str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)
                 and str(p.GetPath()).startswith('/Bench/')] + [p for p in sensors if p!='/Item']
        sim=SimulationManager.get_physics_sim_view()
        self.view=v=sim.create_rigid_contact_view(sensors,filter_patterns=[filters for name in sensors],max_contact_data_count=512)
        if len(sensors)!=v.sensor_count or len(filters)!=v.filter_count or set(v.sensor_paths)!=set(sensors):
            raise RuntimeError("Incomplete contact sensor coverage")
        self.sensors=v.sensor_paths
        self.filters=v.filter_paths
        if not all(set(r)==set(filters) for r in self.filters):raise RuntimeError("Incomplete filter coverage")
        self.jaws=sim.create_rigid_body_view([p for p in sensors if '/jaw' in p])
        self.paths=self.jaws.prim_paths
        if len(self.paths)!=4: raise RuntimeError(self.paths)
        self.rows=[]
        self.counts=[]
        self.seen=set()
        print('PAIR_SENSORS',len(sensors),len(filters),self.paths,flush=True)
    def read(self,k):
        force,pt,normal,separation,count,starts=self.view.get_contact_data(1.)
        if not count.is_cuda:raise RuntimeError('Non-GPU contact data')
        n=count.cpu().numpy()
        item_row=self.sensors.index('/Item')
        self.counts.append([int(n[item_row,self.filters[item_row].index(p)]) for p in self.paths])
        if not n.any(): return
        start=starts.cpu().numpy()
        impulses=force.cpu().numpy().reshape(-1)
        if n.sum()>=len(impulses):raise RuntimeError('contact buffer full')
        poses=points=None
        for i,j in zip(*np.nonzero(n)):
            offset=int(start[i,j])
            size=int(n[i,j])
            if offset<0 or size<=0 or offset+size>len(impulses):raise RuntimeError('bad contact span')
            a,b=self.sensors[i],self.filters[i][j]
            if a=='/Item' and '/jaw' in b:
                if poses is None:
                    poses=self.jaws.get_transforms().cpu().numpy()
                    points=pt.cpu().numpy()
                index=self.paths.index(b)
                pose=poses[index]
                r=pose[3:6]
                w=pose[6]
                for u in range(offset,offset+size):
                    p=points[u]-pose[:3]
                    local=p+2*np.cross(r,np.cross(r,p)-w*p)
                    if index not in self.seen:
                        print('PAD',k,b,local,points[u],flush=True)
                        self.seen.add(index)
                    pad=abs(local[0])<=.0135 and abs(local[1])<=.006 and .157<=local[2]<=.180
                    sub='/pad' if pad else '/stem'
                    self.rows.append([k,index,*points[u],*pose,abs(impulses[u])])
                    yield a+'|'+b+sub,float(abs(impulses[u]))
            else:
                yield '|'.join(sorted((a,b))),float(np.abs(impulses[offset:offset+size]).sum())
