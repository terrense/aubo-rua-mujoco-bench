"""Read-only adapter. Load these imports only in the CPU environment."""
import gzip
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path
from . import ROOT
from catalog import resolve

SOURCE = ROOT / "vendor/stage3"
sys.path.insert(0, str(SOURCE))
import benchmark
if SOURCE not in Path(benchmark.__file__).parents:
    raise RuntimeError("wrong benchmark module")
from benchmark.stage3.run import CODES, engine, mark
from benchmark.stage2.audit import invalidate


def canonical_sha(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate(row):
    key = row["code"], row["layout"], row["seed"]
    spec = resolve(*key)
    if canonical_sha(row) != spec["record_sha256"]:
        raise ValueError(f"source record mismatch {key}")
    code = key[0]
    yes = mark(code, row["evidence"])
    if yes != row["checks"] or all(yes.values()) != row["passed"]:
        raise ValueError(f"changed check {key}")
    altered = deepcopy(row["evidence"])
    invalidate(code, altered)
    no = mark(code, altered)
    if all(no.values()):
        raise ValueError(f"unrejected counterexample {key}")
    return [k for k, v in no.items() if not v]


def regrade():
    rows = json.loads(gzip.decompress((ROOT / "evidence/source.json.gz").read_bytes()))
    seen = set()
    for row in rows:
        validate(row)
        seen.add((row["code"], row["layout"], row["seed"]))
    if len(seen) != len(rows) or len(rows) != 2400:
        raise ValueError("missing or duplicate records")
    return {"backend": "MuJoCo Stage 3 archive", "records_checked": len(rows),
            "counterexamples_rejected": len(rows), "new_episodes": 0}

