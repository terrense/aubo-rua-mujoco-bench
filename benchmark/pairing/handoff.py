"""Split the old geometry planner into independent requested operations."""
import numpy as np
from ..stage3 import coop
from ..duopilot.episode import Run,Stop,proposals,solve,grasps,cell,Z


class Device(Run):
    deadline=18000
    def observe(self):
        super().observe()
        self.vel.append(self.d.qvel[-6:].copy())
        if len(self.signals)>=self.deadline:
            raise TimeoutError("physical deadline")


class Env:
    def __init__(self,case):
        self.case=case
        self.deadline=18000
        with self.calibrate():
            self.robot=Device("018","direct",seed=case["seed"])
        r=self.robot
        r.vel=[]
        r.begin("reset")
        self.m,self.d=r.m,r.d
        self.plan=None

    def calibrate(self):
        c=self.case
        return coop.calibration(coop.layout_spec(c["layout"],"B01"),"B01",c["seed"])

    @property
    def tick(self):
        return len(self.robot.signals)

    def advance(self,ticks):
        if ticks:
            self.robot.deadline=self.deadline
            self.robot.wait(ticks*.002)

    def observe(self):
        s=self.robot.signals
        return dict(pad_load=[False,False] if not s else list(map(bool,s[-1][:2])),
                    table_switch=bool(s and s[-1][4]==3),registered=self.plan is not None)

    def act(self,skill,args):
        r=self.robot
        r.begin(skill)
        r.deadline=self.deadline
        try:
            with self.calibrate():
                if skill=="register":
                    r.wait(.45)
                    a,b=proposals("018",self.m,self.d,"direct")[0]
                    dest,angle,_=solve("018",self.m,self.d,"direct",(a,b))
                    self.plan=a,b,dest,angle
                elif skill=="dwell":
                    self.advance(args["ticks"])
                elif self.plan is None:
                    raise Stop("registration")
                else:
                    a,b,dest,angle=self.plan
                    if skill=="grip_left":
                        r.pick(0,a)
                    elif skill=="present":
                        r.check(0)
                        r.bring(0,dest,angle,False)
                        r.wait(.18)
                    elif skill=="grip_right":
                        r.check(0)
                        new=min(grasps("018",self.m,self.d),key=lambda g:abs(g.x-b.x)+.1*g.quality_cost)
                        if new.x-a.x<.042:raise Stop("clearance")
                        r.pick(1,new)
                    elif skill=="release_left":
                        r.check(0)
                        r.wait(.16)
                        r.check(1)
                        r.release(0)
                    elif skill=="place_right":
                        r.check(1)
                        r.bring(1,np.array([cell.GOAL,0.,Z]),0.,True)
                    else:
                        raise Stop("unsupported")
            return {"status":"completed"}
        except (Stop, ValueError, IndexError):
            return {"status":"blocked","error":"unavailable_or_unstable"}

    def evidence(self):
        r=self.robot
        return dict(rows=[dict(tick=i,signal=list(map(int,s))) for i,s in enumerate(r.signals)],
                    pad_forces_N=r.forces,qpos=np.asarray(r.positions).tolist(),
                    object_velocity=np.asarray(r.vel).tolist(),table_x_m=coop.layout_spec(self.case["layout"])["receiving_table_x_m"],
                    grasp_plans=r.measured)
