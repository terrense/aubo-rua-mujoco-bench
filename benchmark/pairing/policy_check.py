"""Small reproducibility index. Pure reads of signed-by-digest local data; never runs a client."""
from .exchange import *
import argparse
from collections import Counter
from .shared.public import respond


def commands(row):
    cfg=row["configuration"]
    args=["tools/paired.py","--contract",row["contract_sha256"],"run","--track",row["track"],
          "--groups",str(cfg["n"]),"--clocks",*cfg["clocks"],"--modes",*cfg["modes"],
          "--budget",str(cfg["budget"]),"--jobs",str(cfg["jobs"])]
    return args


def validate(root):
    cfg,rows,digest=checked_run(root)
    contract=select(cfg["contract_sha256"])
    policy={f.name:sha(f.read_bytes()) for f in (contract/"judge").glob("*.py")}
    require(all(sha((BASE/"shared"/n).read_bytes())==h for n,h in policy.items()),"wrong source version")
    oks=Counter()
    cells={}
    for r in rows:
        mode=r["mode"]
        require(r["policy_hash"]==identity([policy,mode]),"not a built-in policy")
        require(r["controller_hash"] in cfg["source"].values(),"controller not in recorded snapshot")
        cells[mode]=dict(policy_hash=r["policy_hash"],client="judge/public.py",type="local_rule")
        steps=records(root/"episodes"/r["episode_id"]/"public.jsonl")
        history=[]; scheduled=None
        for i,step in enumerate(steps):
            if not i or mode!="open":
                require(step["visible_to_client"],"missing public frame")
                frame=dict(mode=mode,obs=step["obs"],history=history)
                reply=respond(frame)
                oks["actual_calls"]+=1
                if mode=="open":scheduled=reply["schedule"]
            else:require(not step["visible_to_client"],"open loop feedback")
            req={k:v for k,v in step["request"].items() if k not in ("request_id","obs_seq")}
            require(req==(scheduled[i] if scheduled is not None else reply),"policy divergence "+r["episode_id"])
            history.append({k:step[k] for k in ("obs","request","reply","tick","end_tick")})
            oks["requests"]+=1
        oks["episodes"]+=1
    return dict(run_id=cfg["run_id"],sha256=digest,configuration=cfg["configuration"],
                replay=commands(cfg),track=cfg["track"],plan_hash=cfg["plan_hash"],versions=cells,
                source=identity(cfg["source"]),judge_files=policy,verified=dict(oks),
                wall_seconds_sum=sum(r["wall_s"] for r in rows))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=[validate(x) for x in a.paths]
    counts=Counter()
    for row in rows:counts.update(row["verified"])
    with a.out.open("xb") as f:f.write(encode(dict(batches=rows,total=dict(counts))))
    print(counts)


if __name__=="__main__":main()
