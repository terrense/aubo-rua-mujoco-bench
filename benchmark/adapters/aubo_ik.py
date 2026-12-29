"""Pure AUBO IK extracted from llm/sim/oldcell.py (blob 3747e5d6a6218138d1d9c9a30259019a7173bba3).

Use the public fixed mounts, with no import of simulator modules or their inventories.
The original function body is retained for the common CPU motion compiler.
"""
import numpy as np

from benchmark.adapters.aubo import TCP_OFFSET_M


BASE = ((-0.89, 0.37, 0.7), (0.65, 0.3, 0.7))
SHIFT, _, REACH = TCP_OFFSET_M["i10H"]
OPEN = 0.054


def ik(i,p,angle=0.):
    """TCP IK for the official H models. angle = world yaw (radians)."""
    dx,dy,dz=(p-np.array(BASE[i])).T
    h,d,L,M=[(.1632,.2013,.647,.6005),(.122,.1215,.408,.376)][i]
    # Rz(angle) acts on both the lateral tool offset and the grasp axis.
    dx=dx+SHIFT*(2*i-1)*np.cos(angle)
    dy=dy+SHIFT*(2*i-1)*np.sin(angle)
    r=np.hypot(dx,dy)
    yaw=np.arctan2(dy,dx)+np.pi-np.arcsin(d/r)
    reach=np.sqrt(r*r-d*d)-.1025
    rise=dz+REACH+.094-h
    R=np.hypot(reach,rise)
    if not np.all((R< L+M)&(R>abs(L-M))&(r>d)):
        raise ValueError('unreachable pose')
    q2=np.arctan2(reach,rise)-np.arccos((L*L+R*R-M*M)/(2*L*R))
    q3=-np.arccos((R*R-L*L-M*M)/(2*L*M))
    return np.stack([yaw,q2,q3,np.pi/2-q2+q3,0*yaw-np.pi/2,yaw-np.pi/2-angle],axis=-1)
