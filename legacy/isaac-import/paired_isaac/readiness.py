"""Qualify the local 2 ms D01 wall clock and check physical pad exclusion.

Read original, sealed, single-station acquisitions. The stress cases are probes,
not missing grid entries. Per-request limits are fixed, never quantile based.
"""
from pathlib import Path
import argparse
from collections import Counter
import numpy as np

from .plans import write,read,digest,condition,manifest,canonical
from .exchange import jsonl,hashfile,require
from .grading import inspect
from .mic import episode
from .schedule import versions, seal

LIMITS = dict(max_tracking_error_ms=4., max_observation_age_ticks=50, max_gpu_busy_pct=25)
PROBES = {"handoff": ("B01", 0., 0.), "full": ("D01", 1., 12.),
          "quarter": ("D01", .25, 24.), "eighth": ("D01", .125, 36.)}
COLUMNS = ["enter","receive","drive","step","query","readback","send"]


def probe_spec(label,replicate):
    code,rho,delay=PROBES[label]
    spec=condition(code,policy="feedback")
    spec["replicate"]=replicate
    if code=="D01":spec.update(purpose="recovery",rho=rho,delay_ms=delay)
    return spec


def verify_station(name,spec,backend,telemetry):
    expected=manifest(probe_spec(name,spec["replicate"]))
    require(canonical(spec)==canonical(expected),"different qualification condition")
    require(backend.get("probe")==backend.get("timing_probe_ticks")==0 and
            backend["episode_ids"]==[spec["episode_id"]] and backend.get("tasks")==[spec["code"]]
            and backend.get("device")=="cuda:0" and backend.get("dt_s")==.002
            and backend.get("pipeline") is True and backend.get("dynamics") is True
            and backend.get("broadphase","").lower()=="gpu"
            and backend.get("gpu")==telemetry["samples"][0]["gpu"]
            and all(backend.get(k)==spec[k] for k in ("gentle","compliant","soft_tip","shape")),
            "different backend or probe")


def verify_identity(env,backend,telemetry):
    """Compare the selected physical card against CUDA ordinal zero inside Kit."""
    import re
    host=telemetry["host"]
    require(host==env["host"] and not host["wsl"] and not host["container"] and (
        (host["kind"]=="windows" and host["system"]=="Windows" and not host["native_linux"]) or
        (host["kind"]=="linux" and host["system"]=="Linux" and host["native_linux"] is True
         and host["virtualization"]=="none")), "unverified native platform")
    card=env["hardware"]
    token=card["gpu_uuid_sha256"]
    require(re.fullmatch("[0-9a-f]{64}",token) and token==backend["gpu_uuid_sha256"],
            "device identity mismatch")
    require(telemetry["samples"] and all(
        all(sample.get(key)==card[key] for key in ("gpu_uuid_sha256","driver","gpu","total_MiB"))
        for sample in telemetry["samples"]),"telemetry changed or incomplete")
    versions=backend["versions"]
    require(versions["isaaclab"]=="2.3.0" and versions["isaacsim"]=="5.1.0.0"
            and versions["torch"]=="2.7.0+cu128"
            and re.fullmatch(r"3\.11\.\d+",versions["python"]),"wrong simulation stack")
    return dict(host=host,device=token,versions=versions,driver=card["driver"])


def stats(values):
    if len(values) == 0:
        return {"n": 0}
    low, med, high, worst = np.percentile(values,[0,50,95,100])
    return dict(n=len(values),min=float(low),p50=float(med),p95=float(high),max=float(worst))


def costs(path,steps,requests):
    """Windows 3.11 perf_counter_ns shares its epoch between worker and Kit."""
    with np.load(path,allow_pickle=False) as z:
        stamps=z["ns"]
        require(z["names"].tolist()==COLUMNS and stamps.shape==(steps,len(COLUMNS))
                and stamps.dtype.kind=="i" and np.all(np.diff(stamps.ravel())>=0),"step cost evidence")
    times=np.diff(stamps,axis=1)/1e6
    actual=[]
    for m in requests:
        recorded=m["tick_timing_ns"]
        k=m["obs"]["sampled_tick"]
        require(len(recorded)==m["wait_ticks"] and k>=0 and k+len(recorded)<=steps,"wait coverage")
        for j,(start,end) in enumerate(recorded):
            # The worker blocks until PhysX returns the state, not just until
            # a command is enqueued. The GPU's next loop may start concurrently.
            a,b=stamps[k+j,[1,5]]
            require(start<=a<b<=end,"GPU sample not enclosed in policy wait")
            actual.append(k+j)
    return dict(sha256=hashfile(path),tick_ms=stats(times.sum(axis=1)),
                phase_ms={s:stats(times[:,i]) for i,s in enumerate(COLUMNS[1:])},
                verified_wait_ticks=len(actual),
                wait_solver_ms=stats(times[actual,2]),wait_physics_and_transport_ms=stats(times[actual].sum(axis=1)))


def review(name,root):
    code,rho,delay=PROBES[name]
    env=read(root/"environment.json")
    require(env.get("clock_version")=="wall-v2" and env["clock_limits"]==LIMITS and
            env["step_s"]==.002 and env["plan_sha256"]==hashfile(root/"plan.json"),"wrong limits, version or plan")
    require(env["files"]==versions(),"run against a different acquisition implementation")
    spec,=read(root/"plan.json")["episodes"]
    proof,=list((root/"seals").glob("*.json"))
    require(seal(root,proof.stem)["ids"]==[spec["episode_id"]],"unsealed or multi-station")
    batch=root/"batches"/proof.stem
    folder=batch/spec["episode_id"]
    telemetry=read(root/(proof.stem+".telemetry.json"))
    backend=read(batch/"backend.json")
    verify_station(name,spec,backend,telemetry)
    runtime=verify_identity(env,backend,telemetry)
    require(backend["transport"]["cached"] is True and backend["transport"]["buffers"] is True
            and backend["transport"]["compact"] is True,
            "unverified transport")
    require(not telemetry["terminal_errors"] and telemetry["process_code"]==0 and
            backend.get("timing_probe_ticks")==0 and len(backend["episode_ids"])==1,"not a single online run")
    require(not rho or telemetry["samples"][0]["util_pct"]<=25,"GPU busy before timed run")
    row, independent, result=inspect(folder,spec,env,replay=True)
    transfer=read(batch/"transport.json")
    expected_writes=row["steps"]*(4 if code=="D01" else 2)
    require(transfer["verified_targets"]==0 and transfer["writes"]>0 and transfer["reused"]>=0
            and transfer["writes"]+transfer["reused"]==expected_writes,"missing drive counters")
    resistance=episode(folder,spec,root/"pack")["motion"]["resistance"]
    pad=resistance["proximity_gate"]
    require(resistance["previous_load_verified"] and pad["prestep_verified"] and
            resistance["pad_contact_ticks"]>0 and resistance["gated_load_ticks"]>0 and
            pad["torque_at_onset_ticks"]==resistance["torque_during_pad_ticks"]==0,
            "missing bearing or residual torque during pad contact")
    messages=jsonl(folder/"public.jsonl")
    errors=[abs((m["submit_ns"]-m["request_ns"])*rho/1e6-2*m["wait_ticks"]) for m in messages]
    delays=[(m["returned_ns"]-m["request_ns"])/1e6 for m in messages]
    post=[(m["submit_ns"]-m["returned_ns"])/1e6 for m in messages]
    violations=[i for i,v in enumerate(errors) if v>4.]
    latency=costs(batch/"step-cost.npz",row["steps"],messages)
    advancing=not rho or all(m["wait_ticks"]>0 for m in messages)
    ok=row["status"]=="valid" and row["passed"] is True and row["control_replay"] is True
    ok=ok and not violations and advancing
    return dict(accepted=ok, run=root.name, episode_id=spec["episode_id"],rho=rho,delay_ms=delay,
                runtime=runtime,replicate=spec["replicate"],
                status=row["status"],passed=row["passed"],control_replay=row["control_replay"],
                seal_sha256=hashfile(proof),plan_sha256=env["plan_sha256"],hardware=telemetry["samples"][0],
                transport=backend["transport"],transfer=transfer,
                stations=1,physics_passed=result["passed"],reasons=row["reasons"],steps=row["steps"],
                requests=len(messages),wait_tick_counts=dict(Counter(m["wait_ticks"] for m in messages)),
                latency_ms=stats(delays),after_return_ms=stats(post),tracking_error_ms=stats(errors),
                violation_obs_seq=violations,clock_errors=row["metrics"].get("clock_errors",[]),
                per_request=[dict(obs_seq=m["obs"]["obs_seq"],sampled_tick=m["obs"]["sampled_tick"],
                                  submit_tick=m["submit_tick"],age_ticks=m["age_ticks"],
                                  latency_ms=delays[i],lag_ms=errors[i]) for i,m in enumerate(messages)],
                profile=latency,resistance=resistance,task_metrics={k:v for k,v in row["metrics"].items()
                   if k in ("stable_in_window_ticks","cohold_ticks","placed_ticks","delivered","claim","takeover")})


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for k in PROBES:parser.add_argument("--"+k,type=Path)
    parser.add_argument("--prepare-only",action="store_true",help="write probe manifests, no simulation")
    parser.add_argument("--replicate",type=int,help="new development replicate for all four probes")
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args(argv)
    if args.prepare_only:
        args.out.mkdir(parents=True,exist_ok=False)
        for label in PROBES:
            rep=args.replicate if args.replicate is not None else 7
            spec=probe_spec(label,rep)
            manifest(spec)
            write(args.out/(label+".json"),[spec])
        return 0
    if not all(getattr(args,k) for k in PROBES):parser.error("all four single-station acquisitions are required")
    cases={k:review(k,getattr(args,k)) for k in PROBES}
    require(len({canonical([v["runtime"],v["replicate"],v["transport"]])
                 for v in cases.values()})==1,"mixed qualification runtime")
    failed=[k for k,v in cases.items() if not v["accepted"]]
    write(args.out,dict(eligible_for_expansion=not failed,blocked_by=failed,limits=LIMITS,
          scope="controlled single-station probes only; excluded from timing grid",cases=cases,
          live_code_sha256=digest(versions())))
    print("eligible_for_expansion",not failed,"blocked_by",failed)
    return 3 if failed else 0


if __name__=="__main__":
    raise SystemExit(main())
