"""Join the old seven-station control and the new instrumented cohort without conflating them."""
import argparse
import hashlib
import json
from pathlib import Path
from .report import campaign
from .core import ROOT, need
from .coverage import write
from . import check


def compare(seven,proof):
    boot=campaign(seven)
    fresh=campaign(proof)
    old={k:check(ROOT/"qualification/live08"/k) for k in boot["signals"]}
    # No old receipts or replay logs are involved in the physical adjudication.
    replay_path=seven.parent/(seven.name+"-replay.log")
    replay=replay_path.read_text(encoding="utf8",errors="replace").splitlines()
    need(replay[-1]==f"verified {len(old)} transcripts","replay incomplete")
    rows={}
    for code,original in old.items():
        candidates=[]
        for key,result in fresh["signals"].items():
            if result.get("case_id")!=original["case_id"]:
                continue
            spec=json.loads((proof/key/"spec.json").read_bytes())
            if (spec["purpose"],spec["policy"],spec["variant"],spec["fault"],spec["replicate"])==(
                "pilot","expert","base","normal",0):
                candidates.append(key)
        need(len(candidates)==1,"missing/duplicate instrumented control "+code)
        key=candidates[0]
        raw=boot["signals"][code]
        receipt=json.loads((seven/code/"expert.json").read_bytes())
        need(receipt["case_id"]==raw["case_id"]==original["case_id"],"wrong control")
        need(f"REPLAY {seven.name} {code} {raw['steps']} {receipt['status']}" in replay,
             "replay mismatch "+code)
        rows[code]=dict(case_id=original["case_id"],live08_signals=original,
                        seven_receipt=receipt["passed"],seven_checks=receipt["checks"],
                        seven_replayed=True,seven_signals=raw,proof_episode=key,
                        proof_signals=fresh["signals"][key],public_policy=None)
    return dict(original_batch="live08",seven_batch=seven.name,instrumented_batch=proof.name,
                replay_sha256=hashlib.sha256(replay_path.read_bytes()).hexdigest(),rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seven",type=Path)
    parser.add_argument("proof",type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    result=compare(args.seven,args.proof)
    write(args.out,result)
    for code,row in result["rows"].items():
        print(code,row["seven_receipt"],row["seven_replayed"],row["seven_signals"]["status"],
              row["proof_episode"],row["proof_signals"]["status"])
