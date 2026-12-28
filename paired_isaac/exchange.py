"""Read-only discovery, checksumming and immutable publication for the Isaac side."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import DT, PROTOCOL, ROOT
from .launch import exchange_root

UNITS = {"length": "m", "mass": "kg", "time": "s", "angle": "rad",
         "force": "N", "quaternion": "WXYZ"}
SHA = re.compile("[0-9a-f]{64}")
ID = re.compile("[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
BASE = ("task", "layout", "seed", "variant", "fault_schedule_id", "replicate")
CONFIG = ("policy_hash", "permissions", "clock", "budget", "spec_sha256")
KEY = ("protocol", "contract_sha256", *BASE, *CONFIG)
VALID = ("valid", "timeout")
OTHER = ("infra_invalid", "unrun", "insufficient_evidence")


def require(value, message):
    if not value:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def hashfile(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _unique(pairs):
    d = dict(pairs)
    require(len(d) == len(pairs), "duplicate JSON key")
    return d


def loads(raw):
    obj = json.loads(raw, object_pairs_hook=_unique)
    canonical(obj)  # refuse NaN, Infinity and overflowed JSON numbers
    return obj


def read(path):
    return loads(path.read_bytes())


def jsonl(path):
    lines = path.read_bytes().splitlines()
    require(lines and all(line.strip() for line in lines), "empty JSONL or blank record")
    return [loads(line) for line in lines]


def write(path, obj):
    with path.open("xb") as f:
        f.write(canonical(obj) + b"\n")


def safe_id(value):
    require(isinstance(value, str) and ID.fullmatch(value)
            and not value.endswith(".") and not Path(value).is_reserved(), "unsafe identifier")
    return value


def ordinary(p):
    attrs = p.lstat()
    require(not stat.S_ISLNK(attrs.st_mode)
            and not getattr(attrs, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
            "links and reparse points are not evidence")
    return attrs.st_mode


def files(folder):
    """Reject ambiguous Windows spellings before reading content or copying a tree."""
    seen = set()
    result = {}

    def walk(p):
        require(stat.S_ISDIR(ordinary(p)), "expected a directory")
        for entry in p.iterdir():
            name = entry.relative_to(folder).as_posix()
            require(not re.search(r'[\\:\x00-\x1f]', name) and not name.endswith((" ", "."))
                    and not entry.is_reserved() and name.casefold() not in seen,
                    "unsafe or ambiguous member name")
            seen.add(name.casefold())
            mode = ordinary(entry)
            if stat.S_ISDIR(mode):
                walk(entry)
            else:
                require(stat.S_ISREG(mode), "expected a regular file")
                result[name] = entry

    walk(folder)
    return result


def checksums(folder):
    members = files(folder)
    return b"".join(f"{hashfile(members[name])}  {name}\n".encode()
                    for name in sorted(members) if name not in ("READY", "SHA256SUMS"))


def verify_files(folder, *, ready=True):
    members = files(folder)
    require(("READY" in members) == ready, "missing READY or premature marker")
    require("SHA256SUMS" in members, "missing SHA256SUMS")
    raw = members.pop("SHA256SUMS").read_bytes()
    members.pop("READY", None)
    names = []
    for line in raw.decode("utf-8").splitlines():
        m = re.fullmatch(r"([a-f0-9]{64}) [ *](.+)", line)
        require(m and m[2] in members, "invalid or missing checksum member")
        names.append(m[2])
        require(hashfile(members[m[2]]) == m[1], "checksum mismatch: " + m[2])
    require(names and names == sorted(members), "unsorted, duplicate or incomplete SHA256SUMS")
    return digest(raw)


def root_path(root=None):
    return Path(root or exchange_root()).absolute()


def ready_runs(root, engine):
    folder = root_path(root) / "results" / engine
    return sorted(p for p in folder.glob("*") if not p.name.startswith(".")
                  and p.is_dir() and (p/"READY").is_file())



def run_adapter(adapter, folder, operation, **extra):
    """Invoke only a caller-selected local adapter. Never import or run peer files by discovery."""
    path = Path(adapter).resolve()
    require(path.is_file() and path.suffix == ".py" and
            not path.is_relative_to(folder.parent.parent.resolve()), "use a local trusted Python adapter")
    request = dict(operation=operation, protocol=PROTOCOL, contract_sha256=folder.name,
                   contract_dir=str(folder.resolve()), **extra)
    proc = subprocess.run([sys.executable, "-I", "-S", "-B", "-X", "utf8", str(path)],
                          input=canonical(request), capture_output=True, timeout=180)
    require(proc.returncode == 0, "local judge adapter failed")
    answer = loads(proc.stdout)
    require(isinstance(answer,dict) and answer.get("contract_sha256")==folder.name,
            "adapter returned wrong contract")
    require(verify_files(folder)==folder.name,"contract changed during evaluation")
    return answer


def _fixture_test(folder, adapter, manifest):
    for aliases in (("source_commit","source_sha","source"),("patch_sha256","patch_digest","patch"),
                    ("criteria","criteria_version","judge_version"),("clock","clock_version"),
                    ("seed_version","seed_rule","seed_generation_version")):
        require(any(manifest.get(k) for k in aliases), "missing contract metadata "+aliases[0])
    expected = read(folder/"expected.json")
    require(isinstance(expected,(dict,list)) and len(expected)>0,"no reference answers")
    observed = run_adapter(adapter,folder,"fixtures")
    require(canonical(observed.get("results"))==canonical(expected),"shared vectors disagree")
    def flags(obj):
        if isinstance(obj,dict):
            for k,v in obj.items():
                if k in ("passed","pass","accepted","valid","ok") and type(v) is bool:
                    yield v
                yield from flags(v)
        elif isinstance(obj,list):
            for item in obj:
                yield from flags(item)
    require(set(flags(expected))=={False,True},"missing positive or negative fixture")
    return dict(contract_sha256=folder.name,integrity=True,self_test=True,
                adapter_sha256=hashfile(Path(adapter)),expected_sha256=hashfile(folder/"expected.json"))


def _contract(folder, adapter=None):
    actual = verify_files(folder)
    require(actual == folder.name, "contract name does not match SHA256SUMS")
    for name in ("schemas", "judge", "fixtures"):
        require((folder/name).is_dir() and files(folder/name), "missing " + name)
    for name in ("manifest.json", "tasks.json", "dev_cases.jsonl", "expected.json"):
        require((folder/name).is_file(), "missing " + name)
    m = read(folder/"manifest.json")
    require(m.get("protocol") == PROTOCOL, "incompatible protocol")
    require(m.get("units") == UNITS, "incompatible units or quaternion order")
    require(m.get("dt_s") == DT, "incompatible physical clock")
    require(read(folder/"tasks.json") and jsonl(folder/"dev_cases.jsonl")
            and read(folder/"expected.json"), "empty contract")
    if adapter:
        return _fixture_test(folder,adapter,m)
    # Hashes are integrity checks, not permission to run arbitrary scripts in a
    # shared directory. A recognized judge adapter must verify its entire suite.
    return dict(contract_sha256=actual, integrity=True, self_test=False,
                reason="shared judge adapter not yet verified")


def discover(root=None, pin=None, adapter=None):
    root = root_path(root)
    pin = pin or os.getenv("RFB_CONTRACT_SHA256") or None
    require(pin is None or SHA.fullmatch(pin), "invalid RFB_CONTRACT_SHA256")
    candidates, incomplete = [], []
    for p in sorted((root/"contracts").glob("*")):
        if not p.is_dir() or p.name.startswith("."):
            continue
        if not (p/"READY").is_file():
            incomplete.append(p.name)
            continue
        # A digest lock also limits which packages may reach the trusted judge.
        if pin and p.name!=pin:
            candidates.append(dict(contract_sha256=p.name,integrity=None,self_test=False,
                                   reason="not selected by contract pin"))
            continue
        try:
            rec = _contract(p,adapter) if adapter else _contract(p)
        except (ValueError, TypeError, AttributeError, KeyError, OSError, subprocess.TimeoutExpired) as exc:
            rec = dict(contract_sha256=p.name, integrity=False, self_test=False, reason=str(exc))
        candidates.append(rec)
    ok = [c["contract_sha256"] for c in candidates if c["integrity"] and c["self_test"]
          and (not pin or c["contract_sha256"] == pin)]
    status = ("ready" if len(ok) == 1 else "conflict" if ok else
              "not_ready" if not candidates else "unverified")
    return dict(protocol=PROTOCOL, status=status, pin=pin,
                contract_sha256=ok[0] if len(ok) == 1 else None, candidates=candidates,
                incomplete=incomplete, mujoco_ready=[p.name for p in ready_runs(root, "mujoco")])


def key(row, names=KEY):
    return tuple(canonical(row[k]) for k in names)


def validate_rows(rows, *, contract, provisional):
    require(isinstance(rows, list) and rows, "expected non-empty rows")
    require(type(provisional) is bool and ((provisional and contract is None)
            or (not provisional and isinstance(contract, str) and SHA.fullmatch(contract))),
            "provisional records require null contract and formal records require a digest")
    episodes, keys = set(), set()
    for row in rows:
        require(isinstance(row, dict), "expected an episode object")
        require(set((*KEY, "implementation_sha256", "units", "group_id", "case_id",
                     "episode_id", "passed", "status")) <= row.keys(), "incomplete episode")
        eid = safe_id(row["episode_id"])
        require(eid.casefold() not in episodes, "duplicate episode identifier")
        episodes.add(eid.casefold())
        require(row["protocol"] == PROTOCOL and row["contract_sha256"] == contract,
                "protocol or contract mismatch")
        require(row["units"] == UNITS, "wrong units")
        require(re.fullmatch(r"[A-H]0[1-6]", row["task"]), "invalid task")
        for name in ("layout", "seed", "replicate"):
            require(type(row[name]) is int and row[name] >= 0, "invalid " + name)
        for name in ("variant", "fault_schedule_id", "group_id", "case_id"):
            require(isinstance(row[name], str) and row[name].strip(), "invalid " + name)
        for name in ("policy_hash", "spec_sha256", "implementation_sha256"):
            require(isinstance(row[name], str) and SHA.fullmatch(row[name]), "invalid " + name)
        require(isinstance(row["permissions"], (dict, list, str)) and row["permissions"]
                and isinstance(row["clock"], (dict, str)) and row["clock"]
                and ((type(row["budget"]) is int and row["budget"] > 0)
                     or (isinstance(row["budget"], dict) and row["budget"])), "invalid configuration")
        state, passed = row["status"], row["passed"]
        require((state == "valid" and type(passed) is bool)
                or (state == "timeout" and passed is False)
                or (state in OTHER and passed is None), "state and pass flag disagree")
        if state=="valid" and "checks" in row:
            checks = row["checks"]
            require(isinstance(checks,dict) and checks
                    and all(type(v) is bool or v is None for v in checks.values())
                    and ((passed and all(v is True for v in checks.values()))
                         or (not passed and any(v is False for v in checks.values()))),
                    "episode checks disagree with pass flag")
        if isinstance(row["clock"],dict):
            require(row["clock"].get("dt_s",DT)==DT, "wrong physical step in clock")
        require(key(row) not in keys, "duplicate matching key")
        keys.add(key(row))
        canonical(row)


def index_rows(rows):
    return [{"episode_id": r["episode_id"], **{k:r[k] for k in KEY}} for r in rows]


def check_result(folder, engine=None, *, ready=True):
    folder = Path(folder)
    checksum = verify_files(folder, ready=ready)
    m = read(folder/"run.json")
    require(m.get("engine") in ("isaac", "mujoco") and (not engine or m["engine"] == engine),
            "unexpected result engine")
    safe_id(m["run_id"])
    require(m["protocol"] == PROTOCOL and m["units"] == UNITS and m["dt_s"] == DT,
            "incompatible result protocol, clock or units")
    rows = jsonl(folder/"episodes.jsonl")
    validate_rows(rows, contract=m["contract_sha256"], provisional=m["provisional"])
    require(type(m["episodes"]) is int and m["episodes"] == len(rows), "missing row or unexpected row")
    if "counts" in m:
        require(canonical(m["counts"])==canonical(dict(Counter(r["status"] for r in rows))),
                "wrong status totals")
    require(canonical(read(folder/"plan.json")) == canonical(index_rows(rows)),
            "result does not cover plan")
    require({p.name for p in (folder/"episodes").iterdir()} == {r["episode_id"] for r in rows},
            "missing or unexpected episode directory")
    for row in rows:
        episode = folder/"episodes"/row["episode_id"]
        receipt = episode/"exchange-row.json"
        if m["engine"]=="isaac" or receipt.exists():
            require(canonical(read(receipt)) == canonical(row), "episode receipt differs from index")
        require(any(episode.iterdir()),"empty episode")
        if m["engine"]=="isaac" and (episode/"episode.json").is_file():
            original = read(episode/"episode.json")
            if isinstance(original,dict) and "episode_id" in original:
                require(all(canonical(original[k])==canonical(row[k]) for k in
                        original.keys() & row.keys()),"original episode disagrees with export")
        if row.get("raw_sha256"):
            members = files(episode)
            for name,pin in row["raw_sha256"].items():
                require(name in members and hashfile(members[name])==pin,"raw evidence digest mismatch")
    return {"run":m, "rows":rows, "sha256":checksum}


def _copy_evidence(source, dest):
    for name, p in files(source).items():
        require(name.casefold() != "exchange-row.json", "reserved episode filename")
        target = dest/name
        target.parent.mkdir(parents=True, exist_ok=True)
        with p.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        require(hashfile(target) == hashfile(p), "evidence changed during copy")


def export(rows, run_id, *, metadata=None, episode_root=None, root=None,
           publish=False, provisional=False, out=None, adapter=None):
    safe_id(run_id)
    root = root_path(root)
    require(not (publish and out), "--publish cannot be combined with --out")
    target = (root/"results"/"isaac"/run_id if publish else
              Path(out or ROOT/"runs"/("exchange-" + run_id)).absolute())
    require(not target.exists(), "immutable result already exists")
    if publish:
        require(target.resolve().is_relative_to(root.resolve()/"results"/"isaac"),
                "unexpected publication directory")
    else:
        require(not target.resolve().is_relative_to(root.resolve()), "use --publish for exchange writes")
    contract = None
    if not provisional:
        contract = discover(root,adapter=adapter)["contract_sha256"]
        require(contract, "no unique verified contract. Use --provisional only for local evidence")
        require((metadata or {}).get("contract_status")!="provisional",
                "cannot relabel a provisional acquisition; use compare --rejudge")
    defaults = dict(protocol=PROTOCOL, contract_sha256=contract, units=UNITS)
    rows = list(rows)
    if not provisional:
        require(all(r.get("contract_sha256")==contract for r in rows),
                "formal export requires pre-graded rows from the same contract")
    rows = [dict(defaults, **r) for r in rows]
    validate_rows(rows, contract=contract, provisional=provisional)
    if episode_root is not None:
        episode_root = Path(episode_root)
        ordinary(episode_root)
        require(not target.resolve().is_relative_to(episode_root.resolve()), "recursive copy")
    elif publish:
        require(all(r["status"] == "unrun" for r in rows), "publishing runs requires episode evidence")
    meta = dict(defaults, format="rfb-isaac-exchange-1", engine="isaac", run_id=run_id,
                dt_s=DT, provisional=provisional, metadata=metadata or {}, episodes=len(rows),
                counts=dict(Counter(r["status"] for r in rows)))
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".staging-", dir=target.parent) as tmp:
        staging = Path(tmp)/"result"
        staging.mkdir()
        write(staging/"run.json", meta)
        write(staging/"plan.json", index_rows(rows))
        with (staging/"episodes.jsonl").open("xb") as stream:
            for r in rows:
                eid = r["episode_id"]
                dest = staging/"episodes"/eid
                dest.mkdir(parents=True)
                if episode_root is not None:
                    src = episode_root/eid
                    if src.exists() or r["status"] != "unrun":
                        _copy_evidence(src, dest)
                        require(bool(files(dest)), "empty episode evidence")
                write(dest/"exchange-row.json", r)
                if not (dest/"episode.json").exists():
                    write(dest/"episode.json", r)
                stream.write(canonical(r)+b"\n")
        (staging/"SHA256SUMS").write_bytes(checksums(staging))
        verified = check_result(staging, "isaac", ready=False)
        marker = Path(tmp)/"READY"
        marker.write_bytes((verified["sha256"]+"\n").encode())
        staging.rename(target)
        marker.rename(target/"READY")
    return target


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-contract")
    check.add_argument("--sha256")
    check.add_argument("--out", type=Path)
    save = commands.add_parser("export")
    save.add_argument("--run-id", required=True)
    save.add_argument("--rows", required=True, type=Path)
    save.add_argument("--episode-root", type=Path)
    save.add_argument("--metadata", type=Path)
    save.add_argument("--provisional", action="store_true")
    save.add_argument("--publish", action="store_true")
    save.add_argument("--out", type=Path)
    commands.add_parser("check-result").add_argument("folder", type=Path)
    merge = commands.add_parser("compare")
    merge.add_argument("--isaac", type=Path, nargs="+", required=True)
    merge.add_argument("--mujoco", type=Path, nargs="+")
    merge.add_argument("--out", type=Path, required=True)
    merge.add_argument("--rejudge",action="store_true",help="rebuild provisional judgments from private evidence")
    for sub in (check, save, merge):
        sub.add_argument("--adapter",type=Path,help="explicit local trusted shared-judge adapter")
        sub.add_argument("--exchange", type=Path)
    args = p.parse_args(argv)
    try:
        if args.command == "check-contract":
            report = discover(args.exchange, args.sha256, args.adapter)
            if args.out:
                require(not args.out.resolve().is_relative_to(root_path(args.exchange).resolve()),
                        "read-only contract check")
                args.out.parent.mkdir(parents=True, exist_ok=True)
                write(args.out, report)
            print(json.dumps(dict(report, exchange=str(root_path(args.exchange))), ensure_ascii=False))
            return 0 if report["status"] == "ready" else 3
        if args.command == "check-result":
            report = check_result(args.folder)
            print(json.dumps(dict(run_id=report["run"]["run_id"], episodes=len(report["rows"]),
                                  sha256=report["sha256"], provisional=report["run"]["provisional"])))
        elif args.command == "export":
            dest = export(jsonl(args.rows), args.run_id, out=args.out, root=args.exchange,
                          episode_root=args.episode_root, publish=args.publish,
                          provisional=args.provisional,adapter=args.adapter, metadata=read(args.metadata) if args.metadata else None)
            print(dest)
        else:
            from .compare import compare
            result = compare(args.isaac, args.mujoco, out=args.out, root=args.exchange,
                             adapter=args.adapter,rejudge=args.rejudge)
            print(json.dumps(result["counts"], ensure_ascii=False))
        return 0
    except (ValueError, KeyError, OSError, TypeError, AttributeError, subprocess.TimeoutExpired) as exc:
        print(f"exchange error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
