"""只读检查小车场景存档。直接运行 python -B base_audit.py run/base 即可。

本文件仅需 NumPy 和 base_expert。逐步复现专家并检查可见信号。
50 Hz 物理采样可用于独立复核双指接触和支撑，不代表重跑 500 Hz 仿真。
"""
from collections import Counter, defaultdict
from pathlib import Path
from itertools import groupby
import argparse
import json
import numpy as np
from base_expert import Expert


def check(value, why):
    if not value:
        raise ValueError(why)


def yaw(q):
    w,x,y,z = q[-4:]
    return np.degrees(np.arctan2(2*(w*z+x*y), 1-2*(z*z+y*y)))


def physics(r, data):
    t, q, v, f, u = (data[k] for k in ("time","qpos","qvel","flags","ctrl"))
    check(np.allclose(t, np.arange(1,len(t)+1)/50, atol=1e-7, rtol=0), "时间轴错误")
    check(-1e-7 <= r["sim_s"]-t[-1] < .0200001, "轨迹截断")
    check(all(np.isfinite(x).all() and x.shape==(len(t),n) for x,n in
              [(q,23),(v,22),(f,4),(u,16)]), "轨迹维数或数值错误")
    check(np.allclose(r["initial_pose"], [*q[8,-7:-5], yaw(q[8])], atol=1e-5, rtol=0), "初态错配")
    check(np.allclose(r["final_xyz_m"], q[-1,-7:-4], atol=3e-5, rtol=0), "终点错配")
    check(abs(yaw(q[-1])-r["final_yaw_deg"]) < .01, "终点朝向错配")
    check(np.array_equal(np.round(q[8],5),data["initial"]), "起始关节快照不一致")
    if not r["success"]:
        return
    direct = r["route"]=="direct"
    a,b,s = f[:,0].astype(bool),f[:,1].astype(bool),f[:,2]
    supports = [int(k) for k,_ in groupby(s[s!=0])]
    check(supports==([1,3] if direct else [1,2,3]), "支撑顺序错误")
    if not direct:
        check(not (a&b).any(), "中转路线出现双臂共持")
    x,y,z = q[:,-7:-4].T
    z0 = z[8]
    check(not np.any((z>z0+.01)&(s==0)&~a&~b), "失去支撑")
    still = (np.linalg.norm(v[:,-6:-3],axis=1)<.015)&(np.linalg.norm(v[:,-3:],axis=1)<.13)
    high = (z>z0+.035)&(s==0)
    on_a = ~a&~b&(s==2)&still&(abs(x)<.034)&(abs(y)<.024)
    on_b = ~a&~b&(s==3)&still&(abs(x-.385)<.026)&(abs(y)<.022)&(abs(z-z0)<.006)
    on_b &= abs(q[:,-4])>np.cos(np.deg2rad(1.5))
    checks = [("giver",high&a&~b,5), ("both",high&a&b,4) if direct else ("on_A",on_a,12),
              ("receiver",high&~a&b,5), ("placed",on_b,25)]
    prev = 0
    for name,mask,n in checks:
        hits = np.flatnonzero(np.convolve(mask.astype(int),np.ones(n),"valid")==n)
        check(len(hits)>0, "缺少持续接触事件 "+name)
        when = t[hits[0]+n-1]
        check(when>prev and abs(when-r["events"][name])<.05,"持续时间或事件顺序错误 "+name)
        prev = when
    check(on_b[-25:].all() and (q[-25:,[6,7,14,15]]>.05).all(),"末段未稳定放开")
    check(np.array_equal(f[:,3],sum(t>=s-1e-7 for s in r["events"].values())),"阶段编号错误")


def replay(r, log, data):
    direct = r["route"]=="direct"
    instruction = ("从小车料筐取出"+r["label"]+("，在空中直接交接" if direct else "，经桌面 A 放下再抓取")+"，放稳到桌面 B。")
    expert = Expert(r["route"],r["object_id"])
    last, time, triggers, receiver = None, .18, [], []
    check(len(log)==r["steps"],"步数错误")
    for j,e in enumerate(log):
        obs,act,res = e["observation"],e["action"],e["result"]
        check(e["step"]==j+1 and e["t0"]==time and e["t1"]>=time,"步骤时间错误")
        time=e["t1"]
        check(obs=={"instruction":instruction,"last_result":last}, "混入非公开信息")
        check(expert.decide(obs)==act, f"第 {j+1} 步专家重放失败")
        arm, skill = act["arm"],act["skill"]
        check(res.get("skill")==skill and res.get("arm")==arm,"技能回执错配")
        if arm=="i5H":
            receiver.append((skill,res))
        fields={"observe":{"camera","visible","estimated_xyz_m","estimated_yaw_deg","grasp_xyz_m"},
                "verify_grasp":{"held"},"verify_delivery":{"success"},"finish":{"outcome"},
                "switch_view":{"camera"},"pick":{"command_gap_mm"},"query_gripper":{"two_fingers","opening_mm"}}
        check(set(res)<={"status","skill","arm"}|fields.get(skill,set()),"回执有额外字段")
        if skill=="observe" and not res["visible"]:
            check(set(res)=={"status","skill","arm","camera","visible"},"遮挡观测泄漏目标位置")
        idx = int(np.searchsorted(data["time"],time+1e-7)-1)
        check(e["evidence"]["two_fingers"]==data["flags"][idx,:2].astype(bool).tolist(),"双指接触证据不一致")
        if skill=="verify_grasp":
            grip=data["flags"][idx-4:idx+1,int(arm=="i5H")]
            check(np.all(grip==int(res["held"])),"抓稳回执和接触信号不一致")
        if "symptom" in e:
            triggers.append(j)
        last=res
    check(time==r["sim_s"] and expert.outcome==last["outcome"] and r["success"]==(expert.outcome=="success"),"结论错配")
    if not r["success"]:
        check(not r["recovered"], "失败回合被记为恢复")
        return
    c=r["condition"]
    check(len(triggers)==int(c!="clean") and r["triggered"]==r["recovered"]==(c!="clean"),"症状或恢复错配")
    skills=[s for s,_ in receiver]
    signals=[v for _,v in receiver]
    expected={
        "clean":["observe","pick","verify_grasp"],
        "miss":["observe","pick","verify_grasp","retreat","observe","pick","verify_grasp"],
        "occluded":["observe","switch_view","observe","pick","verify_grasp"],
        "uncertain":["observe","pick","query_gripper","verify_grasp"],
    }
    check(skills==expected[c]+["deliver"] and signals[-2]["held"],"恢复动作错误")
    if c=="miss":
        check(signals[2]["held"] is False and abs(signals[0]["estimated_xyz_m"][1]+.117)<.002,"没有抓空")
        mask=(data["time"]>=log[triggers[0]]["t1"])&(data["time"]<log[triggers[0]+2]["t1"])
        check(np.all(data["flags"][mask,:3]==([1,0,0] if direct else [0,0,2])),"恢复时失去支撑")
    if c=="occluded":
        check(not signals[0]["visible"] and signals[2]["visible"] and signals[0]["camera"]!=signals[2]["camera"],"未重新定位")
    if c=="uncertain":
        check(signals[1]["status"]=="unknown" and signals[2]["two_fingers"] and signals[2]["opening_mm"]>0,"回执丢失后未独立核查")


def audit(root):
    rows=json.loads((root/"results.json").read_text(encoding="utf8"))
    initial,groups,errors={},defaultdict(set),[]
    frames=0
    for r in rows:
        try:
            key=r["object_id"],r["seed"]
            group=groups[key+(r["route"],)]
            check(r["condition"] not in group,"重复条件")
            group.add(r["condition"])
            log=[json.loads(s) for s in (root/r["log"]).read_text(encoding="utf8").splitlines()]
            with np.load(root/"motion"/(r["id"]+".npz"),allow_pickle=False) as npz:
                data=dict(npz)
            frames+=len(data["time"])
            q=data["qpos"][:9]
            check(np.array_equal(initial.setdefault(key,q.copy()),q),"同物体同种子初态不同")
            physics(r,data)
            replay(r,log,data)
        except Exception as exc:
            errors.append((r["id"],str(exc)))
    dist=[np.linalg.norm(np.array(r["final_xyz_m"][:2])-[.385,0.])*1000 for r in rows if r["success"]]
    return dict(episodes=len(rows), success=sum(r["success"] for r in rows),
                recovered=Counter(r["condition"] for r in rows if r["recovered"]),
                paired_groups=sum(len(g)==4 for g in groups.values()), unique_initials=len(initial),
                frames=frames, decisions=sum(r["steps"] for r in rows),
                mean_xy_mm=round(float(np.mean(dist)),4) if dist else None,
                max_xy_mm=round(float(max(dist)),4) if dist else None, errors=errors)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    report=audit(parser.parse_args().run)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    raise SystemExit(int(bool(report["errors"])))
