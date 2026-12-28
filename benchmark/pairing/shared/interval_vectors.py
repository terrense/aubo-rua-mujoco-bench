"""Normative positive and negative 500 Hz signals. No engine dependencies."""
from .intervals import evaluate


def fixtures():
    out=[]
    def add(name, task, data, v1=True, v2=True):
        out.append(dict(id=task+"-"+name, task=task, data=data, expect_v1=v1, expect_v2=v2))
        return data
    def pair(task, left, right, height=None, terminal=0.):
        rows=[]
        amount = (.012 if task=="A04" else .05) if height is None else height
        end = max([b for a,b in left+right]+[1])
        for k in range(end+1):
            contacts = [any(a<=k<b for a,b in intervals) for intervals in (left,right)]
            values = [amount if hit else 0. for hit in contacts]
            if k==end:
                values[0] = terminal
            rows.append(dict(tick=k,travel_m=values,contacts=contacts))
        return dict(rows=rows,**({"target_m":.05} if task=="H06" else {}))
    for task,need in (("A04",175),("H06",170)):
        for duration in (need-1,need,need+1):
            spans=[(0,duration)]
            add("hold-"+str(duration),task,pair(task,spans,spans),duration>=need,duration>=need)
        spans=[(0,100),(200,300)]
        add("fragmented",task,pair(task,spans,spans),True,False)
        run=[(0,need)]
        add("residual",task,pair(task,run,run,terminal=.002),False,False)
        add("no-right",task,pair(task,run,[]),False,False)
        row=add("out-of-time-touch",task,pair(task,run,run),True,False)
        for r in row["rows"]:
            r["contacts"]=[False,False]
        row["rows"].insert(0,dict(contacts=[True,True],travel_m=[0.,0.]))
        for i,r in enumerate(row["rows"]):
            r["tick"]=i
        for name in ("duplicate","missing"):
            data=pair(task,run,run)
            if name=="duplicate":
                data["rows"][30]["tick"]=29
            else:
                data["rows"].pop(30)
            add(name,task,data,None,False)
        add("scalar-only",task,dict(hold_s=.4,overlap_s=.4),None,False)
    for n in (19,20,21):
        add("skew-"+str(n),"A04",pair("A04",[(0,n+175)],[(n,n+175)]),n<=20,n<=20)
    both=[(0,175)]
    add("strict-travel","A04",pair("A04",both,both,.010),False,False)
    add("strict-target","H06",pair("H06",both,both,.045),False,False)
    add("retry","A04",pair("A04",[(0,5),(100,275)],[(30,35),(100,275)]),False,True)
    add("stale-skew","A04",pair("A04",[(0,300)],[(0,3),(120,300)]),True,False)
    add("stitch","A04",pair("A04",[(0,25),(50,300)],[(0,25),(100,300)]),True,False)
    stuck=add("not-released","A04",pair("A04",both,both),True,False)
    stuck["rows"][-1]["contacts"]=[True,False]
    def scan(valid):
        return dict(pause_ticks=310, rows=[dict(tick=k,beam_hit=hit,speed_m_s=0.,
                    drive_enabled=False,supported=True,x_m=-.116) for k,hit in enumerate(valid)])
    add("exposure","D03",scan([True]*125+[False]+[True]*125),True,False)
    for n in (249,250,251):
        add(str(n),"D03",scan([True]*n),n>=250,n>=250)
    for k,x in (("x_m",-.091),("drive_enabled",True),("speed_m_s",.004),("supported",False)):
        a=add("pulse-"+k,"D03",scan([True]*255),True,False)
        a["rows"][125][k]=x
    states={
        "cart":[0,0,0,0,1,0,1,0,0,0], "give":[1,0,1,0,0,1,0,0,0,0],
        "both":[1,1,1,1,0,1,0,0,0,0], "take":[0,1,0,1,0,1,0,0,0,0],
        "goal":[0,0,0,0,3,0,1,1,0,0], "stage":[0,0,0,0,2,0,1,0,0,0],
        "break":[1,0,1,1,0,1,0,0,0,0]}
    def relay(*steps):
        rows=[]
        for state,count in steps:
            for _ in range(count):
                rows.append(dict(tick=len(rows),signal=states[state].copy()))
        return dict(rows=rows)
    good=[("cart",1),("give",50),("both",40),("take",50),("goal",250)]
    add("ordered","B01",relay(*good))
    for j in (1,2,3,4):
        k,n=good[j]
        add("short-"+k,"B01",relay(*good[:j],(k,n-1),*good[j+1:]),False,False)
    add("fragmented","B01",relay(*good[:2],("both",20),("break",1),("both",20),*good[3:]),False,False)
    add("out-of-order","B01",relay(good[0],good[2],good[1],*good[3:]),False,False)
    add("borrow-table","B01",relay(*good[:2],("stage",1),*good[2:]),False,False)
    add("unstable-tail","B01",relay(*good,("take",1)),False,False)
    for j,label in ((8,"collision"),(9,"dropped")):
        data=relay(*good)
        data["rows"][75]["signal"][j]=1
        add(label,"B01",data,False,False)
    return out


def selftest():
    results={}
    for f in fixtures():
        r=evaluate(f["task"],f["data"])
        old=r["v1"]["passed"] if r["v1"] is not None else None
        if old!=f["expect_v1"] or r["passed"]!=f["expect_v2"]:
            raise ValueError((f["id"],r))
        results[f["id"]]=r
    return results


if __name__=="__main__":
    print(len(selftest()), "interval fixtures OK")
