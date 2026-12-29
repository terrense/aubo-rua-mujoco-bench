"""Seed-47 AUBO dual-arm reference, reconstructed from the archived Cartesian ramps.

Drives receive joint targets (radians / metres) and reference velocities. No
simulation state is read or overwritten. The target velocities are supplied
separately to the PhysX servo, so the old MuJoCo lead term must NOT be added.
The original SI calibration comes from llm/sim/oldcell.py and bench_direct.npz
in terrense/aubo-rua-mujoco-bench @ 3a0ea6003c8d2487e0b31c519880aedf611036a4.
"""
import numpy as np

DT = .002
N = 8293
DURATION = N * DT
MIC_POS = np.array([-.4339627804890087, -.01912795980893367, .7228071335895673])
MIC_QUAT = np.array([.9860617854586069, 2.2775455934751424e-9, 3.8428823902704984e-10, .16637955180305122])
BASE = np.array([[-.89, .37, .70], [.65, .30, .70]])
# shoulder offset, shoulder lateral distance, upper and forearm lengths
LINKS = np.array([[.1632, .2013, .647, .6005], [.122, .1215, .408, .376]])
LIMITS = np.array([[3.106686, 3.106686, 3.892084, 4.13643, 4.13643, 4.13643],
                   [3.892084, 3.892084, 3.892084, 4.13643, 4.13643, 4.13643]])
L = .1538295888900757
OFFSET = (-.24*L, .24*L)
PAD_Y = (-6.576498650257695e-7, -9.401357036623384e-7)
OPEN = .054


def ik(i, cart):
    """Tool tip midway between pads. Input (x, y, z, yaw) in world units."""
    x, y, z, yaw = np.moveaxis(np.asarray(cart), -1, 0)
    h, d, l1, l2 = LINKS[i]
    x = x - BASE[i, 0] + .083*(2*i-1)*np.cos(yaw)
    y = y - BASE[i, 1] + .083*(2*i-1)*np.sin(yaw)
    r = np.hypot(x, y)
    reach = np.sqrt(r*r-d*d) - .1025
    rise = z - BASE[i, 2] + .176 + .094 - h
    R = np.hypot(reach, rise)
    if not np.all((r > d) & (abs(l1-l2) < R) & (R < l1+l2)):
        raise ValueError("TCP outside calibrated workspace")
    az = np.arctan2(y, x) + np.pi - np.arcsin(d/r)
    shoulder = np.arctan2(reach, rise) - np.arccos((l1*l1+R*R-l2*l2)/(2*l1*R))
    elbow = -np.arccos((R*R-l1*l1-l2*l2)/(2*l1*l2))
    return np.stack([az, shoulder, elbow, np.pi/2-shoulder+elbow,
                     np.zeros_like(az)-np.pi/2, az-np.pi/2-yaw], axis=-1)


def fk(i, q):
    """Inverse of ik on the top-down motion manifold. Not general 6R FK."""
    az, shoulder, elbow, _, _, roll = np.moveaxis(np.asarray(q)[..., :6], -1, 0)
    h, d, l1, l2 = LINKS[i]
    angle = az - np.pi
    yaw = az - np.pi/2 - roll
    r = l1*np.sin(shoulder)+l2*np.sin(shoulder-elbow)+.1025
    z = l1*np.cos(shoulder)+l2*np.cos(shoulder-elbow)+h-.094-.176+BASE[i, 2]
    x = BASE[i, 0]+r*np.cos(angle)-d*np.sin(angle)+.083*(1-2*i)*np.cos(yaw)
    y = BASE[i, 1]+r*np.sin(angle)+d*np.cos(angle)+.083*(1-2*i)*np.sin(yaw)
    return np.stack([x, y, z, yaw], axis=-1)


def _ramp(x, start, end, dest):
    a = np.linspace(0., 1., end-start+1)[:, None]
    f = a**3 * (10. + a*(-15.+6.*a))
    x[start:end+1] = x[start] + (np.asarray(dest)-x[start]) * f
    x[end:] = dest


class Reference:
    """Cartesian calibration offsets in m,rad, bias in rad, gaps in m per finger."""
    def __init__(self, *, pick=(0,0,0,0), handoff=(0,0,0,0), receive=(0,0,0,0),
                 place=(0,0,0,0), bias=None, gaps=(.018191008914103607,.01046234572508048)):
        self.cart = np.empty((N+1,2,4))
        q = np.empty((N+1,2,8))
        a,b = self.cart[:,0], self.cart[:,1]
        a[:] = home = np.array([-.455+OFFSET[0],0.,.948,0.])
        b[:] = [.335,0.,.938,0.]
        pickup = np.array([-.4688653106307662,-.03114208212518116,.723,np.deg2rad(19.2)]) + pick
        give = np.array([OFFSET[0], PAD_Y[0], .844809907197952, 0.]) + handoff
        take = np.array([OFFSET[1], PAD_Y[1], .844, 0.]) + receive
        goal = np.array([.385+OFFSET[1], PAD_Y[1], .722809907197952, 0.]) + place
        def above(p, h):
            return [p[0],p[1],h,p[3]]
        _ramp(a,125,383,above(pickup,.870))
        _ramp(a,383,733,pickup)
        _ramp(a,1113,1490,above(pickup,.904))
        _ramp(a,1490,2392,above(give,.904))
        _ramp(a,2392,2642,give)
        _ramp(b,2877,3498,above(take,.941))
        _ramp(b,3498,3848,take)
        _ramp(a,4408,4644,above(give,.958))
        _ramp(a,4644,5592,home)
        _ramp(b,5592,5802,above(take,.907))
        _ramp(b,5802,6604,above(goal,.907))
        _ramp(b,6604,7104,goal)
        _ramp(b,7354,7823,above(goal,.948))
        for i,cart in enumerate((a,b)):
            q[:,i,:6] = ik(i,cart)
            if not np.allclose(fk(i,q[:,i]),cart,rtol=0,atol=1e-10):
                raise ValueError("FK/IK mismatch")
        if bias is not None:
            q[:,:,:6] += np.asarray(bias,float).reshape(2,6)
        q[:,:,6:] = OPEN
        _ramp(q[:,0,6:],773,923,gaps[0])
        _ramp(q[:,1,6:],3888,4038,gaps[1])
        _ramp(q[:,0,6:],4228,4348,OPEN)
        _ramp(q[:,1,6:],7174,7294,OPEN)
        v = np.diff(q,axis=0,prepend=q[:1])/DT
        if not np.isfinite(q).all() or np.any(np.abs(v[:,:,:6])>LIMITS):
            raise ValueError("Nonfinite reference or actuator speed limit exceeded")
        if q[:,:,6:].min()<.004 or q[:,:,6:].max()>.06:
            raise ValueError("Jaw gap out of range")
        self.q = q.astype(np.float32)
        self.v = v.astype(np.float32)
        self.q0 = self.q[0].copy()

    def targets(self, t):
        """t is elapsed time since settling. Returns a pair of (2,8) arrays."""
        k = min(N, max(0, round(t/DT)))
        return self.q[k].copy(), self.v[k].copy()


default = Reference()
targets = default.targets
q0 = default.q0
