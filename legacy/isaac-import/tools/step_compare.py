"""Compare sealed single-station trajectories, retaining timing violations."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paired_isaac.clock_breakdown import analyze
from paired_isaac.exchange import hashfile,require
from paired_isaac.plans import read,write,canonical


def record(path):
    # Includes seal, control-step clock and readback-boundary checks.
    row,=analyze(path)
    folder,=path.glob("batches/*/"+row["episode_id"])
    spec=read(folder/"spec.json")
    for k in ("replicate","episode_id"):
        del spec[k]
    telemetry=read(next(path.glob("*.telemetry.json")))
    require(not telemetry["terminal_errors"] and not telemetry["process_code"],"process errors")
    physics=folder/"physics.npz"
    samples=telemetry["samples"]
    metrics={k:v for k,v in row.items() if k not in ("per_request","per_request_stats","per_tick_stats")}
    metrics.update(physics_sha256=hashfile(physics),wall_s=telemetry["wall_s"],
                   utilization_pct=[s.get("util_pct") for s in samples],
                   peak_MiB=telemetry["peak_MiB"],tracking_ms=row["per_request_stats"]["tracking_error_ms"],
                   wait_step_ms=row["per_tick_stats"]["phase_ms"]["step"],
                   over_limit=[dict(obs_seq=r["obs_seq"],sampled_tick=r["sampled_tick"],
                                    tracking_error_ms=r["tracking_error_ms"])
                               for r in row["per_request"] if r["tracking_error_ms"]>4])
    return spec,metrics,physics


def compare(a,b):
    old,left,pa=record(a)
    new,right,pb=record(b)
    require(canonical(old)==canonical(new) and a.resolve()!=b.resolve(),"different conditions or same run")
    with np.load(pa,allow_pickle=False) as x,np.load(pb,allow_pickle=False) as y:
        keys=sorted(set(x.files)|set(y.files))
        require({"tick","q0","v0","q","v","ctrl","drives","contacts","detail","roll",
                 "roll_clearance_m","roll_blocked","roll_jaws"}.issubset(keys),"missing physics")
        checks={}
        for k in keys:
            if k not in x or k not in y:
                checks[k]="missing"
                continue
            u,v=x[k],y[k]
            if (u.shape!=v.shape or u.dtype!=v.dtype):
                checks[k]="type_or_shape"
            elif not (np.isfinite(u).all() and np.isfinite(v).all()):
                checks[k]="nonfinite"
            elif u.tobytes()!=v.tobytes():
                checks[k]="different_bytes"
            else:
                checks[k]="identical"
        return dict(before=left,after=right,arrays=checks,ticks=[len(x["tick"]),len(y["tick"])],
                    all_identical=all(s=="identical" for s in checks.values()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair",nargs=2,action="append",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    require(not any(a.out.resolve().is_relative_to(path.resolve()) for pair in a.pair for path in pair),
            "cannot write into acquisition")
    pairs=[compare(*pair) for pair in a.pair]
    write(a.out,dict(scope="same-engine trajectory comparison only, no task score, no clock override",
                     pairs=pairs))
    for r in pairs:
        print(r["after"]["run"],r["ticks"],len(r["arrays"]),r["all_identical"])
    return 0 if all(r["all_identical"] for r in pairs) else 1


if __name__=="__main__":
    sys.exit(main())
