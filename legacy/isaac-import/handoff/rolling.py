"""Passive projection of rolling resistance. Contact model only, SI units.

For a cylinder rolling about horizontal shaft u, t = Z cross u and
v_cm = -R t * omega. Project the 6D velocity onto this mode in the
mass/inertia metric. With the conjugate wrench the instantaneous power
is -M |omega_roll|. There is no goal orientation, position or velocity servo.
"""
import numpy as np
LEVER_M=1e-4      # Assumed centre of normal pressure offset; not calibrated.
R=.0228
M=.088
I=1.65464025486e-5
J=I+M*R*R
COM=-.01949994266

def wrench(tf,velocity,normal,dt,lever=LEVER_M):
    tf=np.asarray(tf,dtype=float).reshape(-1,7)
    velocity=np.asarray(velocity,dtype=float).reshape(-1,6)
    x,y,z,s=tf[:,3:].T
    axis=np.column_stack((1-2*(y*y+z*z),2*(x*y+s*z),2*(x*z-s*y)))
    u=axis.copy();u[:,2]=0.
    t=np.column_stack((-u[:,1],u[:,0],u[:,2]))
    vel=(I*np.sum(velocity[:,3:]*u,axis=1)-M*R*np.sum(velocity[:,:3]*t,axis=1))/J
    normal=np.asarray(normal,dtype=float).reshape(-1)
    cap=np.maximum(0.,normal)*np.asarray(lever)
    moment=np.sign(vel)*np.minimum(cap,.5*J*np.abs(vel)/dt)
    f=t*(moment*M*R/J)[:,None]
    tau=-u*(moment*I/J)[:,None]
    com=tf[:,:3]+COM*axis
    return tuple(a.astype('f4') for a in (f,tau,com))
