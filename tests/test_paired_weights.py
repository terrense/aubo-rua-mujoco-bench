"""Each C04/H02 branch uses only public commands in native MuJoCo."""
import unittest

from benchmark.pairing.weights import Env
from benchmark.pairing.shared import weigh as w


def trial(task,variant):
    case=dict(task=task,variant=variant,layout=0,seed=1000)
    env=Env(case)
    history=[]
    for _ in range(8):
        obs=dict(goal=w.GOALS[task],sensors=env.observe(),tools=w.TOOLS[task],sample_tick=env.tick)
        req=w.policy(obs,history,"rule")
        if req["op"]=="finish":
            history.append(dict(request=req,obs=obs,end_tick=env.tick))
            break
        reply=env.act(req["skill"],req["args"])
        history.append(dict(request=req,reply=reply,end_tick=env.tick,obs=obs))
    return case,env.evidence(),history


class Weights(unittest.TestCase):
    def check_pair(self,task):
        pairs=[trial(task,v) for v in ("low","high")]
        (_,left,h),(_,right,k)=pairs
        n=4 if task=="C04" else 1
        self.assertEqual(h[:n],k[:n])
        self.assertEqual(w.mask(h[n]["obs"]),w.mask(k[n]["obs"]))
        self.assertNotEqual(h[n]["obs"],k[n]["obs"])
        self.assertNotEqual(left["init"]["mass_kg"],right["init"]["mass_kg"])
        self.assertNotEqual(left["init"]["inertia_kg_m2"],right["init"]["inertia_kg_m2"])
        answers=[]
        for case,ev,hist in pairs:
            verdict=w.judge(case,ev,hist,"delivered")
            self.assertTrue(verdict["passed"],verdict)
            answers.append(verdict["choice"])
            self.assertFalse(w.judge(case,ev,hist,"incomplete")["passed"])
            self.assertFalse(w.judge(case,{},hist,"delivered")["passed"])
            rows=ev["samples"]
            rows[-1][0]-=1
            self.assertEqual(w.judge(case,ev,hist,"delivered")["reason"],"insufficient_evidence")
            rows[-1][0]+=1
            if task=="C04":
                # 99 samples or excessive metrology error must fail independently.
                for i,row in enumerate(r for r in rows if r[1]):
                    row[1]=int(i<99)
                self.assertFalse(w.judge(case,ev,hist,"delivered")["checks"]["valid_weighing"])
            else:
                for row in rows:
                    if row[1]:
                        row[2:4]=[.5,.9]
                self.assertFalse(w.judge(case,ev,hist,"delivered")["passed"])
        self.assertNotEqual(*answers)

    def test_h02(self):
        self.check_pair("H02")

    def test_c04(self):
        self.check_pair("C04")

    def test_open_and_masked(self):
        for task,n in (("C04",4),("H02",1)):
            a=dict(goal=w.GOALS[task],sensors={"scale_N":[.7,1.5],"scale_kg":.045})
            b=dict(goal=w.GOALS[task],sensors={"scale_N":[1.5,.7],"scale_kg":.075})
            self.assertEqual(w.mask(a),w.mask(b))
            for mode in ("open","masked"):
                self.assertEqual(w.policy(a,[{}]*n,mode),w.policy(b,[{}]*n,mode))
            self.assertNotEqual(w.policy(a,[{}]*n,"rule"),w.policy(b,[{}]*n,"rule"))


if __name__=="__main__":
    unittest.main()