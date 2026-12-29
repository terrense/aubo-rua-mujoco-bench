"""Dissipative terms for the unloaded Stage 3 cart and guide reset check."""
import numpy as np


def cart_lever(scene):
    """Only for a single 018 tool resting on the source cart, never during manipulation."""
    from catalog import resolve
    code=scene["code"]
    if code!="B01" and code[0] not in "CD":
        return 0.
    if resolve(code,scene["layout"],scene["seed"])["assets"]!=["018_microphone"]:
        return 0.
    # These source fixtures declare condim=6 and priority=1 on the cart.
    tray=[g for b in scene["bodies"] for g in b["geoms"] if g["name"]=="cart"]
    if len(tray)!=1 or tray[0]["friction"][2]!=.0025:
        raise ValueError("revalidate cart contact model")
    return tray[0]["friction"][2]


def resist(omega, normal, lever, inertia_min, dt):
    """Bound the opposing torque by the support load and a fraction of angular momentum."""
    w=np.array(omega,dtype=float,copy=True)
    w[:,2]=0.
    speed=np.linalg.norm(w,axis=1)
    cap=lever*np.maximum(0.,normal)
    factor=np.minimum(cap/np.maximum(speed,1e-12),.5*inertia_min/dt)
    return -w*factor[:,None]
