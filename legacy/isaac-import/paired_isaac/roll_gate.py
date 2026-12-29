"""Causal exclusion of the external rolling torque near the 62 g microphone.

The test sees only rigid transforms at step start. For each collision band,
a separating payload-frame axis certifies that a pad cannot touch this step.
Intersecting rectangular bounds are deliberately treated as possible contact.
"""
import numpy as np

VERSION = "018-pad-bounds-v1"
JAW_NAMES = tuple(arm+"_jaw"+str(k) for arm in ("i10H","i5H") for k in (0,1))
# The USD contact offset is .5 mm on each of two shapes. The extra 10 microns
# cover float32 world-transform roundoff at the development station offsets.
MARGIN = 2*.0005 + .000010


def rotation(q):
    """Batched active WXYZ rotations."""
    q=np.asarray(q,dtype=float)
    n=np.sum(q*q,axis=-1,keepdims=True)
    if not (np.abs(n-1.)<5e-5).all():
        raise ValueError("invalid rolling gate rotation")
    w,x,y,z=np.moveaxis(q/np.sqrt(n),-1,0)
    return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                     2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                     2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],axis=-1).reshape(q.shape[:-1]+(3,3))


def active_names(scene):
    names={g["name"] for b in scene["bodies"] for g in b["geoms"] if any(g["mask"])}
    return tuple(k for k in JAW_NAMES if k+"_pad" in names)


def bounds(scene):
    """Scene must already contain the actual collision proxies used by Station."""
    bodies={b["name"]:b for b in scene["bodies"]}
    tool=bodies["payload"]
    band=[]
    for g in tool["geoms"]:
        if not any(g["mask"]):
            continue
        if g["kind"]=="sphere":
            half=np.full(3,g["size"][0])
        elif g["kind"]=="mesh":
            half=abs(rotation(g["quat"]))@g["size"]
        else:
            raise ValueError("unexpected 018 collision type")
        band.append([g["xyz"],half])
    pad=[]
    for name in active_names(scene):
        g=next(g for g in bodies[name]["geoms"] if g["name"]==name+"_pad")
        if g["kind"]!="box" or g["quat"]!=[1.,0.,0.,0.] or not any(g["mask"]):
            raise ValueError("unexpected finger geometry")
        pad.append([g["xyz"],g["size"]])
    if len(pad) not in (2,4) or len(band) not in (11,13) or abs(tool["mass"]-.062)>1e-8:
        raise ValueError("unknown microphone")
    return np.array(band),np.array(pad)


def clearance(payload, jaws, band, pad):
    """Lower bound on separation, in metres; a negative value is not penetration."""
    R=rotation(np.concatenate([payload[None,3:],jaws[:,3:]]))
    t=R[0].T
    rel=t@R[1:]
    centers=(jaws[:,:3]-payload[:3])@R[0]+(rel@pad[:,0,:,None])[...,0]
    span=(abs(rel)@pad[:,1,:,None])[...,0]
    gap=abs(centers[:,None,:]-band[None,:,0,:])-span[:,None,:]-band[None,:,1,:]
    return float(gap.max(axis=-1).min())


class Approach:
    """One instance per eligible physical station, with no policy callbacks."""
    def __init__(self,t):
        self.band,self.pad=bounds(t.scene)
        ids={b["name"]:b["id"] for b in t.scene["bodies"]}
        self.rows=np.array([t.rigid[ids[k]] for k in ("payload",*active_names(t.scene))])
        self.offset=np.array(t.offset,dtype=float)
        self.frames=[]
        self.clearances=[]

    def measure(self,tf_start):
        # PhysX tensors are XYZ XYZW. Match Station.read's local XYZ WXYZ.
        pose=tf_start[self.rows][:,[0,1,2,6,3,4,5]].astype(float)
        pose[:,:3]-=self.offset
        gap=clearance(pose[0],pose[1:],self.band,self.pad)
        if not np.isfinite(gap):
            raise ValueError("nonfinite microphone clearance")
        return pose[1:].copy(),gap

    def commit(self,measurement,torque):
        frame,gap=measurement
        self.frames.append(frame)
        self.clearances.append(gap)
        if gap<=MARGIN:
            torque.fill(0.)

    def before_step(self,tf_start,torque):
        self.commit(self.measure(tf_start),torque)

    def arrays(self):
        gap=np.asarray(self.clearances)
        return dict(roll_clearance_m=gap,roll_blocked=gap<=MARGIN,roll_jaws=np.asarray(self.frames))
