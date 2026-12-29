"""PhysX rolling resistance from factorybench/passive.py."""
import numpy as np


def resist(omega, normal, lever, inertia_min, dt):
    """Bound the opposing torque by the support load and a fraction of angular momentum."""
    w=np.array(omega,dtype=float,copy=True)
    w[:,2]=0.
    speed=np.linalg.norm(w,axis=1)
    cap=lever*np.maximum(0.,normal)
    factor=np.minimum(cap/np.maximum(speed,1e-12),.5*inertia_min/dt)
    return -w*factor[:,None]
