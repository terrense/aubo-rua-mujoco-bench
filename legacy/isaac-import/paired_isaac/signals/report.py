"""Adjudicate original evidence first. Join old receipts only after all raw results exist."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from factorybench import ROOT
from . import check
from .core import need
from .coverage import write


def replay_index(path):
    if path is None:
        return {}
    text = path.read_text(encoding="utf8", errors="replace")
    need(text.strip().endswith("audit complete"), "incomplete CPU full check")
    rows={}
    for line in text.splitlines():
        m=re.fullmatch(r"REPLAY (live\d+) ([A-H]0\d) (\d+) (\w+)",line)
        if m:
            key=f"{m[1]}/{m[2]}"
            need(key not in rows,"duplicate replay")
            rows[key]=(int(m[3]),m[4])
    return rows


def tally(rows):
    counts=Counter(x["receipt"] for x in rows)
    independently=Counter(x["signals"]["status"] for x in rows)
    return dict(attempts=len(rows),distinct_source_keys=len({r["signals"]["case_id"] for r in rows}),
                receipts=counts,checks=sum(len(x["receipt_checks"]) for x in rows),
                satisfied=sum(sum(v is True for v in x["receipt_checks"].values()) for x in rows),
                replayed=sum(x["replayed"] is True for x in rows),physical=independently)


def history(full_log=None):
    root=ROOT/"qualification"
    paths=sorted(p.parent for p in root.glob("live*/???/input.json"))
    raw={p.relative_to(root).as_posix():check(p) for p in paths}
    need(all(r.get("pinned") is True and r["status"]!="invalid" for r in raw.values()),
         str({k:r["reasons"] for k,r in raw.items() if not r.get("pinned")}))
    # Seal in memory before opening either legacy replay logs or receipts.
    digest=hashlib.sha256(json.dumps(raw,sort_keys=True,allow_nan=False,
                                     separators=(",",":")).encode("utf8")).hexdigest()
    replay=replay_index(full_log)
    if full_log is not None:
        need(set(replay)==set(raw),"incomplete replay index")
    rows=[]
    for name,r in raw.items():
        receipt=json.loads((root/name/"expert.json").read_bytes())
        need(receipt["case_id"]==r["case_id"],"receipt source mismatch")
        if full_log is not None:
            need(replay[name]==(r["steps"],receipt["status"]),"wrong replay "+name)
        old="error" if receipt["status"]!="graded" else "pass" if receipt["passed"] else "fail"
        rows.append(dict(path=name,receipt=old,replayed=True if full_log else None,
                         signals=r,physx_reintegration=None,public_policy=None,
                         receipt_source="legacy_only",receipt_checks=receipt.get("checks") or {}))
    first={}
    for row in rows:
        first.setdefault(row["signals"]["case_id"],row)
    latest=[r for r in rows if r["path"].startswith("live08/")]
    return dict(scope="frozen development archive, one physical record per attempt",
                source_sha256=digest,
                full_log_sha256=hashlib.sha256(full_log.read_bytes()).hexdigest() if full_log else None,
                first=tally(list(first.values())),live08=tally(latest),all_attempts=tally(rows),rows=rows)


def campaign(path):
    b=json.loads((path/"backend.json").read_bytes())
    ids=b.get("episode_ids",b["tasks"])
    need(len(ids)==len(set(ids)) and all(Path(name).name==name and name not in (".","..") for name in ids),
         "invalid episode list")
    results={k:check(path/k) for k in ids}
    return dict(scope="reintegrated physical records, no policy or recovery grade",
                status=Counter(x["status"] for x in results.values()),signals=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--full-log",type=Path)
    group.add_argument("--campaign",type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    result=campaign(args.campaign) if args.campaign else history(args.full_log)
    write(args.out,result)
    for k in ("first","live08","all_attempts","status"):
        if k in result:
            print(k,result[k])
