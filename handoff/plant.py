"""Evaluator-side plant. Never part of a policy or skill implementation."""
import numpy as np
class Disturbance:
    def __init__(self,params):
        self.mode=params['fault']
        self.p=params['settings']
        self.event=None
        self.count=0
        self.weak=False
        self.request=None
        self.arm={'miss':1,'retry':0}.get(self.mode)
    def step(self,k,trial):
        q,v=trial.targets(k)
        self.request=(q.copy(),v.copy())
        # Incomplete stroke on the first closing command only. Attenuate travel
        # and velocity together at the actuator input, without editing states.
        i=self.arm
        if i is not None and trial.stop is None:
            if self.event is None and v[i,6]<0:
                self.event=k
            if self.event is not None and trial.lib.retry_tick is None:
                nominal=(.0231,.0126)[i]
                fraction=(.054-self.p['gap_m'])/(.054-nominal)
                q[i,6:]=(.054+(q[i,6:].astype(float)-.054)*fraction).astype('f4')
                v[i,6:]*=fraction
                trial.lib.last=q.copy()
        # A sustained receiver drive failure only after verified solo load.
        if self.mode=='slip' and not self.weak and trial.stop is None:
            g=trial.guard
            solo=False
            if g.phase=='carry' and g._history:
                observed,_,_,_,load=g._history[-1]
                solo=bool(np.all(abs(observed[0,6:]-.054)<.0002) and
                          np.all(load[0]<.2) and np.all(load[1]>=2.))
            self.count=self.count+1 if solo else 0
            if self.count>=self.p['solo_samples']:
                self.event=k
                self.weak=True
        return q,v
    def cap(self,normal):
        return np.full(2,self.p['cap_N'],dtype='f4') if self.weak else normal.copy()
