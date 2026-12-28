from .intervals import evaluate
from math import isfinite

TOOLS=["register","grip_left","present","grip_right","release_left","place_right","dwell"]
GOAL="将来料由左臂举起，空中交接给右臂，右臂送至 B 台后释放并放稳。"


def policy(obs,history,mode):
    sequence=["register","grip_left","present","grip_right","release_left","place_right","dwell"]
    if mode!="open" and history and history[-1]["reply"].get("status")=="blocked":
        return dict(op="abort",reason="blocked")
    if len(history)>=len(sequence):
        return dict(op="finish",claim="delivered")
    skill=sequence[len(history)]
    return dict(op="act",skill=skill,args={"ticks":325} if skill=="dwell" else {})


def judge(case,evidence,history,claim):
    rows=evidence["rows"]
    if not rows or any(len(evidence[k])!=len(rows) for k in ("qpos","pad_forces_N","object_velocity")):
        raise ValueError("insufficient_evidence")
    for row,p,f,v in zip(rows,evidence["qpos"],evidence["pad_forces_N"],evidence["object_velocity"]):
        x,y,z=p[-7:-4]
        s=row["signal"]
        if len(f)!=4 or len(v)!=6 or not all(map(isfinite,p+f+v)):
            raise ValueError("insufficient_evidence")
        # Force corresponds to the contact solve. Velocities and pose are post-step.
        measured=[min(f[:2])>.1,min(f[2:])>.1,z>.77,
                  sum(a*a for a in v[:3])<.015**2 and sum(a*a for a in v[3:])<.13**2,
                  abs(x-evidence["table_x_m"])<.026 and abs(y)<.022,z<.65]
        if measured!=[s[j] for j in [0,1,5,6,7,9]]:
            raise ValueError("contradictory evidence")
    result=evaluate("B01",{"rows":rows})
    result["delivered"]=result["passed"]
    result["checks"]["declaration"]=claim=="delivered"
    if claim!="delivered":
        result["passed"]=False
        result["reason"]=result.get("reason") or "declaration"
    return result
