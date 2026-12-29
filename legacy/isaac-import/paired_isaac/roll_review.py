"""Independent verification of the 018 pre-step torque exclusion, on the CPU.

Never read an expert transcript or reuse the online distance predicate. Rebuild
the pad bounds from all eight vertices, and cross-check link poses with FK.
"""
from copy import deepcopy
from itertools import product
import numpy as np
from factorybench.drift_review import require, rotate, norm

CHANNELS = ("roll_clearance_m","roll_blocked","roll_jaws")
SCHEMA = "018-pad-bounds-v1"
LIMIT_M = .001010
SIGNS = np.array(list(product((-1.,1.),repeat=3)))


def _projected_distance(parts, pads, payload, jaws):
    """Separating axis gap in the object frame using transformed box vertices."""
    q=payload[:,3:]/norm(payload[:,3:])[:,None]
    inv=q*np.array([1.,-1.,-1.,-1.])
    centers=jaws[:,:,:3]-payload[:,None,:3]
    jq=jaws[:,:,3:]/norm(jaws[:,:,3:])[...,None]
    lo=np.empty_like(centers)
    hi=np.empty_like(centers)
    for i,g in enumerate(pads):
        require(g["kind"]=="box" and g["quat"]==[1.,0.,0.,0.],"invalid pad box")
        corners=SIGNS*g["size"]+g["xyz"]
        world=rotate(jq[:,i,None,:],corners)+centers[:,i,None,:]
        local=rotate(inv[:,None,:],world)
        lo[:,i]=local.min(axis=1)
        hi[:,i]=local.max(axis=1)
    gap=np.full(lo.shape[:2],np.inf)
    for g in parts:
        origin=np.asarray(g["xyz"])
        if g["kind"]=="mesh":
            points=rotate(np.array(g["quat"]),SIGNS*g["size"])+origin
            bottom,top=points.min(axis=0),points.max(axis=0)
        else:
            require(g["kind"]=="sphere","unrecognized tool proxy")
            bottom,top=origin-g["size"][0],origin+g["size"][0]
        gap=np.minimum(gap,np.maximum(lo-top,bottom-hi).max(axis=-1))
    return gap.min(axis=1)


def fk(scene, qpos, names):
    """Return each actual finger link's frame at the recorded sample, not a drive target."""
    import mujoco as mj
    from factorybench.reference import engine
    code=scene["code"]
    m=engine(code).model(code,scene["layout"],scene["seed"])
    d=mj.MjData(m)
    ids=[m.body(name).id for name in names]
    result=np.empty((len(qpos),len(names),7))
    for k,row in enumerate(qpos):
        d.qpos[:]=row
        mj.mj_kinematics(m,d)
        result[k,:,:3]=d.xpos[ids]
        result[k,:,3:]=d.xquat[ids]
    return result


def review_gate(scene,spec,z,qpos,touching,version):
    from factorybench.microphone import refine
    channels=set(CHANNELS)&set(z)
    if version is None:
        require(not channels,"unversioned pre-step interlock")
        return None,dict(version="legacy_previous_load",prestep_verified=False)
    require(version==SCHEMA and len(channels)==len(CHANNELS),"unknown or incomplete torque gate")
    n=len(touching)
    body=deepcopy(scene)
    require(refine(body,spec["shape"]),"missing microphone geometry")
    bodies={b["name"]:b for b in body["bodies"]}
    names=[f"{arm}_jaw{i}" for arm in ("i10H","i5H") for i in (0,1)]
    pads=[next(g for g in bodies[name]["geoms"] if g["name"]==name+"_pad") for name in names]
    active=[i for i,g in enumerate(pads) if any(g["mask"])]
    parts=[g for g in bodies["payload"]["geoms"] if any(g["mask"])]
    clear,blocked,jaws=(z[k] for k in CHANNELS)
    require(clear.shape==blocked.shape==(n,) and blocked.dtype.kind=="b" and
            jaws.shape==(n,len(active),7) and np.isfinite(jaws).all() and np.isfinite(clear).all()
            and (abs(norm(jaws[...,3:])-1.)<2e-5).all(),"invalid pre-step signals")
    # q0 and q[k-1] are the only robot states available before step k.
    pre=qpos[:-1]
    expected=fk(scene,pre,[names[i] for i in active])
    position_error=norm(jaws[:,:,:3]-expected[:,:,:3])
    jq=jaws[:,:,3:]/norm(jaws[:,:,3:])[...,None]
    dot=abs((jq*expected[:,:,3:]).sum(axis=-1))
    angle_error=2*np.degrees(np.arccos(np.clip(dot,0.,1.)))
    require(position_error.max()<=.0001 and angle_error.max()<=.01,"pre-step jaw pose inconsistent with FK")
    measured=_projected_distance(parts,[pads[i] for i in active],pre[:,-7:],jaws)
    require(np.allclose(measured,clear,atol=1e-10,rtol=0.),"pre-step clearance mismatch")
    require(np.array_equal(blocked,clear<=LIMIT_M),"incorrect roll exclusion state")
    require(not (touching&~blocked).any(),"pad contact outside pre-step bound")
    require(not z["roll"][blocked,1:4].any(),"applied torque inside pad exclusion")
    first=np.flatnonzero(touching)
    onset=np.flatnonzero(touching&~np.r_[False,touching[:-1]])
    return blocked,dict(version=version,prestep_verified=True,margin_mm=LIMIT_M*1000.,
        jaw_fk_peak_error_mm=float(position_error.max()*1000),jaw_fk_peak_error_deg=float(angle_error.max()),
        total_excluded_ticks=int(blocked.sum()),excluded_without_pad_ticks=int((blocked&~touching).sum()),
        pad_contact_onsets=len(onset),first_pad_tick=int(first[0]) if len(first) else None,
        peak_separation_at_contact_mm=float(clear[touching].max()*1000.) if len(first) else None,
        torque_at_onset_ticks=int(np.count_nonzero(norm(z["roll"][onset,1:4]))))
