"""Single operator timing crossover. No video generation, no provider."""
from .exchange import *
from ..shopfloor.poll import _bind, play, one, ClosedLoop, partial
import random
import statistics
import argparse


def experiment(repeats):
    out=RUNS/uid("poll")
    out.mkdir()
    rng=random.Random(4319)
    plan=[]
    for i in range(repeats):
        group=[1,20]
        rng.shuffle(group)
        plan.extend(group)
    write(out/"plan.json",dict(order=plan,seed=4319,condition="compound",mode="realtime",
                              policy="historical_rule",budget=32,clock="shopfloor",version=rev()))
    print(out,plan,flush=True)
    rows=[]
    for i,ms in enumerate(plan):
        with exclusive():
            loop=partial(ClosedLoop,wait_poll_s=ms/1000)
            run=_bind(one,play=_bind(play,ClosedLoop=loop))
            begin=time.perf_counter()
            record=run(out/str(i),"rule","realtime","compound")
            elapsed=time.perf_counter()-begin
        clock=record["clock"]
        lag=[x[2] for x in clock["monitor"] if len(x)>2]
        rows.append(dict(index=i,poll_ms=ms,wall_s=elapsed,steps=len(record["steps"]),passed=record["score"]["counted_pass"],
                 failure=record["score"]["failure_class"],valid=clock["infra_valid"],peak_lag_ms=clock["peak_lag_ms"],
                 samples=len(lag),jitter_std_ms=statistics.pstdev(lag) if lag else None,
                 p95_lag_ms=sorted(lag)[math.ceil(.95*len(lag))-1] if lag else None))
        print(rows[-1],flush=True)
        lines(out/"episodes.jsonl",rows)
    write(out/"summary.json",rows)
    (out/"SHA256SUMS").write_bytes(sums(out))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--repeats",type=int,default=2)
    experiment(p.parse_args().repeats)