"""Package the immutable 500 Hz challenge traces as a separate oracle namespace."""
from .exchange import *
from .shared import intervals
import argparse


def publish(source,contract):
    verify(source,ready=False)
    require(sha((contract/"judge"/"intervals.py").read_bytes())==sha((BASE/"shared"/"intervals.py").read_bytes()),"version mismatch")
    origin=read(source/"run.json")
    runid=uid("intervals")
    target=exchange()/"results"/"mujoco"
    temp=target/("."+runid)
    temp.mkdir(parents=True)
    rows=[]
    for x in records(source/"episodes.jsonl"):
        t,l,s=x["task"],x["layout"],x["seed"]
        eid=x["episode_id"]
        r=read_record(t,l,s)
        d=temp/"episodes"/eid
        shutil.copytree(source/"episodes"/eid,d)
        data=json.loads(gzip.decompress((d/"samples.json.gz").read_bytes()))
        verdict=intervals.evaluate(t,data)
        require(verdict["passed"]==x["v2"],"different regrade")
        base=dict(task=t,layout=l,seed=s,asset_ids=r["assets"],placement=r["initial"],
                  layout_spec=r["layout_spec"],mujoco_start_qpos=r["start_qpos"],variant="base")
        group=identity([t,l,s])[:20]
        c=dict(**base,episode_id=eid,spec_hash=identity(base),group_id=group,case_id=identity([group,"base"])[:24],
             protocol=PROTOCOL,contract_sha256=contract.name,units=UNITS,clock="0",replicate=0,
             fault_schedule_id="base-1",policy_hash=identity(["oracle",t,origin["head"]]),
             permissions="privileged_stage3",budget=0,limit_ticks=0)
        write(d/"case.json",c)
        rows.append(dict(**c,passed=verdict["passed"],checks=verdict["checks"],reason=verdict["reason"],
                         valid=x["v1_raw_matches"],end_tick=x["sample_count"],v1=x["v1"],
                         implementation_hash=x["trajectory_sha256"],longest_valid_run=x["longest_valid_run"]))
    lines(temp/"episodes.jsonl",rows)
    write(temp/"plan.json",[read(temp/"episodes"/x["episode_id"]/"case.json") for x in rows])
    write(temp/"run.json",dict(run_id=runid,engine="mujoco",protocol=PROTOCOL,contract_sha256=contract.name,units=UNITS,
             track="oracle.intervals",source=origin,source_sha256=sha((source/"SHA256SUMS").read_bytes()),
             scope="Legacy oracle, no interactive budget or deadline. D03 scan component only, see v1 for complete task."))
    shutil.copyfile(source/"summary.json",temp/"summary.json")
    new=freeze(temp,target/runid)
    checked_run(new)
    print(new)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("--contract")
    args=p.parse_args()
    publish(args.source,select(args.contract))