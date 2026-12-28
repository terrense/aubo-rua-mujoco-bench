"""Simulation-only paired benchmark. Run from repo root with python -B tools/paired.py."""
from pathlib import Path
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark.pairing.exchange import select,export,selftest,verify


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract",help="explicit SHA256SUMS digest; or RFB_CONTRACT_SHA256")
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("doctor")
    sub.add_parser("check-contract")
    sub.add_parser("export-contract").add_argument("--intervals-only",action="store_true")
    run=sub.add_parser("run")
    run.add_argument("--track",choices=["base","weights","belt"],required=True)
    run.add_argument("--groups",type=int,default=1)
    run.add_argument("--clocks",nargs="+",choices=["0","1/8","1/4","1"],default=["0"])
    run.add_argument("--modes",nargs="+",default=["rule"])
    run.add_argument("--jobs",type=int,default=1)
    run.add_argument("--budget",type=int,choices=[32,48,64],default=48)
    run.add_argument("--client",nargs=argparse.REMAINDER,help="trusted local JSONL client executable and arguments")
    sub.add_parser("regrade").add_argument("root",type=Path)
    sub.add_parser("aggregate").add_argument("paths",nargs="+",type=Path)
    compare=sub.add_parser("compare")
    compare.add_argument("left",type=Path)
    compare.add_argument("right",type=Path,nargs="?")
    a=parser.parse_args()
    if a.command=="export-contract":return export(not a.intervals_only)
    if a.command=="check-contract":
        path=select(a.contract)
        print(verify(path,True),len(selftest(path)),"fixtures")
        return
    from benchmark.pairing import audit
    if a.command=="run":return audit.run(select(a.contract),a.track,a.groups,a.clocks,a.modes,a.budget,a.jobs,a.client)
    if a.command=="doctor":return audit.doctor()
    if a.command=="regrade":return audit.regrade(a.root)
    if a.command=="aggregate":return audit.aggregate(a.paths)
    if a.command=="compare":return audit.compare_runs(a.left,a.right)


if __name__=="__main__":
    main()