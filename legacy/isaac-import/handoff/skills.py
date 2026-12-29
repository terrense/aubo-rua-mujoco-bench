"""Shared hand-eye correction and seven trajectory primitives, SI, no object state."""
from interface import *
import control
ROOT=Path(__file__).resolve().parent

def decode(buf):
    try:
        from PIL import Image
        import io
        with Image.open(io.BytesIO(buf)) as x:return np.asarray(x).astype('f8')
    except ImportError:
        import cv2
        return cv2.imdecode(np.frombuffer(buf,'u1'),cv2.IMREAD_UNCHANGED).astype('f8')

def component(buf):
    z=decode(buf)
    if z.shape!=(480,640):raise ValueError('invalid_depth')
    roi=z[244:316,239:271]
    plane=float(np.median(roi))
    if abs(plane-2300)>3 or np.mean(roi>0)<.95:raise ValueError('tray_missing')
    h=plane-roi
    pool=set(zip(*np.where((h>=12)&(h<=60))))
    parts=[]
    while pool:
        pixels=[pool.pop()]
        for y,x in pixels:
            for i in range(-1,2):
                for j in range(-1,2):
                    point=(y+i,x+j)
                    if point in pool:
                        pool.remove(point);pixels.append(point)
        if len(pixels)>=115:
            y,x=np.asarray(sorted(pixels)).T
            if np.ptp(y)>=6:parts.append((y,x))
    if len(parts)!=1 or len(parts[0][0])>300:raise ValueError('no_unique_body')
    y,x=parts[0]
    a=np.zeros_like(roi);a[y,x]=h[y,x]
    return a,float(np.average(y,weights=h[y,x])),float(np.median(roi[y,x])),len(y)

def locate(kind,camera):
    # Only the training tray's known zero-offset depth image and the current
    # observed depth image. No evaluation initialization parameters.
    template=ROOT/'rig_data'/(kind+'-depth.png')
    r,r0,z0,_=component(template.read_bytes())
    a,c,z,n=component(camera[1])
    dy=c-r0
    if abs(dy)>13:raise ValueError('shift_outside_calibration')
    scores=[]
    for u in range(-14,15):
        s=np.roll(r,u,axis=0)
        scores.append(float(np.sum(s*a)/(np.linalg.norm(s)*np.linalg.norm(a))))
    i=int(np.argmax(scores))
    if not 0<i<len(scores)-1 or scores[i]<.80:raise ValueError('ambiguous_depth')
    l,m,h=scores[i-1:i+2]
    if m<=max(l,h):raise ValueError('ambiguous_peak')
    corr=i-14+.5*(l-h)/(l-2*m+h)
    if abs(dy-corr)>=1:raise ValueError('centroid_disagrees')
    delta=-(dy*.6+corr*.4)*.001*z/float(camera[2][1][1])
    if abs(delta)>.06:raise ValueError('out_of_bounds')
    # Stable wire values across NumPy/BLAS builds, far below camera resolution.
    return dict(y_m=round(delta,10),pixels=n,depth_correlation=round(m,10),
                centroid_delta_px=round(dy,10),match_delta_px=round(corr,10))

class Library:
    """No planner. Map only the selected primitive to a continuous target tape."""
    def __init__(self,kind):
        self.kind=kind
        self.reference=None
        self.measurement=None
        self.stop=0
        self.history=[]
        self.last=control.q0.copy()
        self.retry_tick=None
        self.retry_arm=None
        self.retrying=False
    def choose(self,action,k,camera,guard):
        if action not in ACTIONS:return 'invalid_action'
        if action=='abort':return 'policy_abort'
        if self.reference is None:
            if action!='pick':return 'start_configuration_mismatch'
            try:self.measurement=locate(self.kind,camera)
            except ValueError as e:return 'localization_'+str(e)
            self.reference=control.Reference(gaps=[.0231,.0126],pick=[0.,self.measurement['y_m'],0.,0.])
        last=self.history[-1] if self.history else None
        repeat=last==action and action in ('pick','close_receiver')
        self.retrying=False
        if last in ('pick','close_receiver'):
            arm=int(last=='close_receiver')
            q,v,cmd,rate,load=map(np.stack,zip(*list(guard._history)[-20:]))
            empty=(len(q)==20 and (load[:,arm]<.2).all() and
                (q[:,arm,6:]>guard.nominal[arm]+.004).all() and
                np.max(abs(q[:,arm,6:]-cmd[:,arm,6:]))<.0005 and
                np.max(abs(v[:,arm,6:]))<.04 and not rate[:,arm].any() and
                np.max(abs(v[:,:,:6]))<.03 and
                np.max(abs(q[:,:,:6]-cmd[:,:,:6]))<.002)
            if arm and not (load[:,0]>=guard.threshold).all():return 'unstable_giver'
            if repeat:
                if self.retry_tick is not None:return 'retry_exhausted'
                if not empty:return 'retry_requires_confirmed_miss'
                self.retry_tick=k;self.retry_arm=arm
                self.retrying=True
                self.start=k;self.stop=k+120
                steps=(60,90)[arm]
                start=float(self.last[arm,6])
                dest=float(self.reference.q[k,arm,6])
                self.gap=np.full((121,1),start)
                control._ramp(self.gap,0,steps,dest)
                self.speed=np.diff(self.gap,axis=0,prepend=self.gap[:1])/control.DT
                if np.max(abs(self.speed))>.36:raise ValueError('unsafe reclose speed')
                self.history.append(action)
                return ''
            if empty:return 'empty_receiver' if arm else 'empty_giver'
        a,b=SEGMENTS[action]
        if not np.array_equal(self.last,self.reference.q[a]):return 'start_configuration_mismatch'
        if k>=b or len(self.history)>=8:return 'motion_budget_exceeded'
        # A reclose consumes 120 ticks of a stationary interval. No deadline extension.
        if k!=a and not (k==self.retry_tick+120 if self.retry_tick is not None else False):
            return 'inconsistent_schedule'
        if k!=a and not np.all(self.reference.q[a:k+1]==self.last):return 'nonstationary_resume'
        self.history.append(action)
        self.start=k;self.stop=b
        return ''
    def sample(self,k):
        if not self.start<k<=self.stop:raise ValueError('outside primitive')
        q=self.reference.q[k].copy();v=self.reference.v[k].copy()
        if self.retrying:
            i=self.retry_arm
            q[i,6:]=self.gap[k-self.start]
            v[i,6:]=self.speed[k-self.start]
        self.last=q.copy()
        return q,v
