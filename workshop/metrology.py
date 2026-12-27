"""Cross-engine settling and braking measurements.

Compares sensor samples after exactly 160 ms at the two archival rates.
The migration thresholds are diagnostics only. This module has no influence
on judge.grade, the controller or physics.
"""
from pathlib import Path
import hashlib,json,math
import numpy as np

def require(value,msg):
    if not value:raise ValueError(msg)

def degrees(a,b):
    s=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.rad2deg(2*np.arccos(np.clip(abs(a@b/s),0,1))))

def trace(folder,gpu):
    case=json.loads((folder/'case.json').read_bytes())
    path=folder/('physics.npz' if gpu else 'motion.npz')
    with np.load(path,allow_pickle=False) as z:
        q=z['q' if gpu else 'qpos']
        v=z['v' if gpu else 'qvel']
        flag=z['flags']
        t=.002*np.arange(1,len(q)+1) if gpu else z['time']
    period=.002 if gpu else .02
    require(np.max(np.abs(t-period*np.arange(1,len(q)+1)))<1.e-7,'sample timing')
    require(len(t)==len(q)==len(v)==len(flag) and len(q)>8,'channel count')
    require(abs(t[-1]-case['sim_s'])<=period+.00001,'incomplete sampling')
    initial=case['initial']
    t0=initial['time']
    sel=np.flatnonzero(abs(t-t0)<1.e-7)
    require(t0==.16 and len(sel)==1,'settling time')
    index=sel.item()
    reset=q[index]
    require(np.max(np.abs(reset[-7:-4]-initial['xyz_m']))<1.e-7,'initial XYZ')
    require(np.max(np.abs(reset[-4]-initial['qw']))<1.e-7,'initial orientation')
    state=np.r_[q[index],v[index],flag[index,:8]].astype('<f8')
    ev=case['final']['events']
    measured=dict(sample_hz=round(1/period),reset_time_s=t0,reset_wxyz=reset[-4:].tolist(),
             reset_q=reset.tolist(), reset_v=v[index].tolist(),reset_flags=flag[index,:8].tolist(),
             reset_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
             decision_to_stop_s=None,stop_margin_mm=None,stationary_speed_mm_s=None,
             carried_peak_mm_s=None,placement_drift_mm=None,placement_angle_deg=None,
             new_trigger='signal' if 'signal' in ev else 'camera_query' if 'camera_query' in ev else None)
    stopped=next((s['truth'] for s in case['steps'] if s['result'].get('skill')=='check_stop'
                          and s['result'].get('stopped')),None)
    if 'camera_seen' in ev and 'forward_stop' in ev:
        measured['decision_to_stop_s']=round(ev['forward_stop']-ev['camera_seen'],6)
    if stopped:
        x=stopped['tray_m']
        measured['stop_margin_mm']=round(min(x-.253,.405-x)*1000,6)
        measured['stationary_speed_mm_s']=abs(stopped['belt_mps'])*1000.
    moving=(flag[:,3]==1)&(flag[:,2]==2)
    if np.any(moving):
        measured['carried_peak_mm_s']=float(np.max(np.linalg.norm(v[moving,-6:-3],axis=1))*1000.)
    if 'placed' in ev:
        settled=q[t>=ev['placed']-1.e-7]
        if len(settled):
            ref=settled[0]
            measured['placement_drift_mm']=float(np.max(np.linalg.norm(settled[:,-7:-4]-ref[-7:-4],axis=1))*1000)
            measured['placement_angle_deg']=max(degrees(qi[-4:],ref[-4:]) for qi in settled)
    return measured,case

def pair(gpu,cpu):
    a,p=trace(gpu,True)
    b,m=trace(cpu,False)
    for k in ('condition','seed','item'):
        require(m[k]==p[k],'paired identity '+k)
    u,v=np.asarray(a['reset_q']),np.asarray(b['reset_q'])
    position=float(np.linalg.norm(u[-7:-4]-v[-7:-4])*1000)
    orientation=degrees(u[-4:],v[-4:])
    arms=float(np.rad2deg(np.max(np.abs((u-v)[[0,1,2,3,4,5,8,9,10,11,12,13]]))))
    fingers=float(np.max(np.abs((u-v)[[6,7,14,15]]))*1000)
    support=all(p['initial'][k]==m['initial'][k] for k in
            ('surface','drive','two_fingers','touching','presses','alarm','optical','parked'))
    return dict(physx=a,mujoco=b,position_mm=position,orientation_deg=orientation,
             arm_deg=arms,slider_mm=fingers,support_equal=support,
             aligned=(position<=2 and orientation<=1 and arms<=.5 and support),
             same_calls=[s['capability'] for s in m['steps']]==[s['capability'] for s in p['steps']],
             same_faults=p['faults']==m['faults'])


def grip_evidence(folder):
    """Physical, unsupported two-pad transport. Diagnostic, never a success criterion."""
    c=np.load(folder/'contacts.npy',mmap_mode='r')
    names=json.loads((folder/'ids.json').read_bytes())['geom']
    with np.load(folder/'physics.npz') as z:
        q=z['q']
        f=z['flags']
    item=names.index('slice0')
    ans={}
    for i,arm in enumerate(('i10H','i5H')):
        # At a tick both jaw pads must touch the same payload, unsupported.
        mask=f[:,i].astype(bool)&(f[:,2]==0)
        if not np.any(mask):
            ans[arm]=None
            continue
        runs=np.split(np.flatnonzero(mask),np.flatnonzero(np.diff(np.flatnonzero(mask))!=1)+1)
        ticks=max(runs,key=len)
        origin=[]
        forces=[]
        for jaw in range(2):
            geom=names.index(arm+'_jaw'+str(jaw)+'_pad')
            rows=c[(c[:,3]==item)&(c[:,4]==geom)&((c[:,12]!=0)|(c[:,11]<=0))]
            step=rows[:,0].astype(int)-1
            tab=np.full((len(q),7),np.nan)
            tab[step]=rows[:,13:20]
            tf=tab[ticks]
            require(np.isfinite(tf).all(),'grip pose missing '+arm)
            origin.append(tf[:,:3])
            if jaw==0:quat=tf[:,3:]
            forces.append(np.bincount(step,np.abs(rows[:,12]),minlength=len(q))[ticks]/.002)
        # Midpoint removes jaw-opening changes; inverse of the first jaw's
        # measured rotation expresses payload motion in the tool coordinate frame.
        vec=quat[:,:3]
        delta=q[ticks,-7:-4]-(origin[0]+origin[1])*.5
        local=delta+2*np.cross(vec,np.cross(vec,delta)-quat[:,3:]*delta)
        slip=np.linalg.norm(local-local[0],axis=1)
        ans[arm]=dict(start_s=float((ticks[0]+1)*.002),end_s=float((ticks[-1]+1)*.002),
            samples=len(ticks),runs=len(runs),max_relative_mm=float(max(slip)*1000),
            jaw_median_N=np.median(forces,axis=1).tolist())
    return ans

