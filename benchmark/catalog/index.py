"""Adapted from d9903ac catalog/index.py. One active inventory, no engine imports."""
from collections import Counter, defaultdict
from copy import deepcopy
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import subprocess

UPSTREAM_COMMIT = "15fba868c0e4b7fa2c0e06efd31204012a0e62e4"
DATA = Path(__file__).resolve().parent / "data"
PINS = {
    "tasks.json": "b4de16cc461b1d263e4d22100fcebcf4e8592a4f86bc449dd298716a376b8903",
    "objects.csv": "025a61b03762024d5d8ed1f9bd3601e9376b865715eea6ccf8af765c7cd17fe5",
    "cases.csv": "52de15b3de9ba3f04d76a573ef93a84c8769f2a0fa4b2ec7c65a946840ead206",
    "starts.jsonl": "d861ba6d84f2390a916e504269159fb77f5ef8534a245b6bb431c53eca49cc7e",
}
# Upstream summary.json records_sha256 is the hash of the typed case table.
CASES_SHA = "d5db3aa58fe5bb1080bad08d055908f156d69b137fc121dcafb0a0ab55d40971"
CODES = tuple(f"{f}{n:02d}" for f in "ABCDEFGH" for n in range(1, 7))
KEYS = tuple((code, layout, 1000 + 10*layout + i)
             for code in CODES for layout in range(5) for i in range(10))
CASE_COLS = ("code layout seed passed duration_s frames trajectory_sha256 assets checks "
             "negative_rejected_by record_sha256").split()
OBJECT_COLS = ("id task layout seed scale dimensions_mm section_mm mass_g pads lift_mm "
               "second_task second_layout second_seed second_lift_mm assignments").split()
START_FIELDS = "code layout seed initial start_qpos t0".split()
ARM_NAMES = {"i10H", "i10H+i5H"}


def _need(ok, why):
    if not ok:
        raise ValueError(why)


def _canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _pairs(items):
    obj = dict(items)
    _need(len(obj) == len(items), "duplicate JSON key")
    return obj


def _json(data):
    return json.loads(data, object_pairs_hook=_pairs)


def _csv(blob, cols):
    reader = csv.DictReader(io.StringIO(blob.decode("utf-8-sig"), newline=""), strict=True)
    _need(reader.fieldnames == cols, "CSV header mismatch")
    for row in reader:
        _need(None not in row and all(x is not None for x in row.values()), "CSV row length")
        yield row


def _key(x):
    return x["code"], x["layout"], x["seed"]


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _case_id(key):
    return f"{key[0]}/L{key[1]}-{key[2]}"


def _validate(blobs):
    specs = _json(blobs["tasks.json"])
    _need(isinstance(specs, dict) and set(specs) == set(CODES), "task catalogue mismatch")
    families = {}
    for code, t in specs.items():
        _need(all(isinstance(t[k], str) and t[k] for k in ("title", "goal", "family")),
              f"{code} incomplete specification")
        _need(t["arms"].replace(" ", "") in ARM_NAMES and type(t["agv"]) is bool,
              f"{code} invalid arm/AGV metadata")
        _need(families.setdefault(code[0], t["family"]) == t["family"], "mixed family")
        layouts = t["layouts"]
        _need(set(layouts) == set("01234") and all(isinstance(v, dict) and v for v in layouts.values())
              and len({_canonical(v) for v in layouts.values()}) == 5, f"{code} invalid layouts")
    _need(len(set(families.values())) == 8, "repeated family")

    rows, grouped = {}, defaultdict(Counter)
    for row in _csv(blobs["cases.csv"], CASE_COLS):
        for col in ("layout", "seed", "frames", "checks"):
            row[col] = int(row[col])
        row["duration_s"] = float(row["duration_s"])
        key = _key(row)
        _need(key not in rows, "duplicate case " + _case_id(key))
        _need(row["passed"] == "True" and row["checks"] > 0 and row["negative_rejected_by"]
              and row["frames"] > 2 and 0 < row["duration_s"] < math.inf, "invalid source record")
        row["passed"] = True
        for k in ("record_sha256", "trajectory_sha256"):
            _need(re.fullmatch("[0-9a-f]{64}", row[k]), f"invalid {k}")
        for part in row["assets"].split():
            grouped[part][row["code"]] += 1
        rows[key] = row
    _need(tuple(rows) == KEYS, "case grid, order or seed/layout mismatch")
    for field in ("record_sha256", "trajectory_sha256"):
        _need(len({x[field] for x in rows.values()}) == len(KEYS), "reused " + field)
    for code, t in specs.items():
        _need(t["passed"] == 50 and t["assets"] == sorted(k for k, v in grouped.items() if code in v),
              f"{code} task coverage mismatch")
    _need(sha256(_canonical(list(rows.values()))).hexdigest() == CASES_SHA, "source case digest")

    parts = {}
    for obj in _csv(blobs["objects.csv"], OBJECT_COLS):
        oid = obj["id"]
        _need(oid not in parts and oid in grouped, "invalid/duplicate object " + oid)
        for k in ("layout", "seed", "second_layout", "second_seed", "pads"):
            obj[k] = int(obj[k])
        for k in ("scale", "mass_g", "section_mm", "lift_mm", "second_lift_mm"):
            obj[k] = float(obj[k])
            _need(0 < obj[k] < math.inf, f"{oid} invalid {k}")
        spans = obj["dimensions_mm"].split(" x ")
        _need(len(spans) == 3 and all(0 < float(x) < math.inf for x in spans)
              and obj["scale"] <= 1 and obj["pads"] == 2, f"{oid} invalid geometry/contact")
        for prefix, allowed in (("", {"A01", "H02"}), ("second_", {"A06", "H01"})):
            key = tuple(obj[prefix + name] for name in ("task", "layout", "seed"))
            _need(key[0] in allowed and key in rows and rows[key]["assets"] == oid
                  and obj[prefix + "lift_mm"] > 78, f"{oid} direct-grasp witness mismatch")
        expected = " ".join(f"{k}={v}" for k, v in sorted(grouped[oid].items()))
        _need(obj["assignments"] == expected, f"{oid} asset assignments mismatch")
        parts[oid] = obj
    _need(len(parts) == 100 and set(grouped) == set(parts), "incomplete object inventory")

    starts, unique = {}, defaultdict(set)
    for line in blobs["starts.jsonl"].splitlines():
        x = _json(line)
        _need(set(x) == set(START_FIELDS) and type(x["layout"]) is int and type(x["seed"]) is int,
              "unexpected reset fields")
        key = _key(x)
        _need(key in rows and key not in starts, "unknown/duplicate reset key")
        _need(isinstance(x["initial"], dict) and x["initial"] and _number(x["t0"])
              and isinstance(x["start_qpos"], list) and x["start_qpos"]
              and all(_number(a) for a in x["start_qpos"]), "invalid reset " + _case_id(key))
        for field in ("initial", "start_qpos"):
            values = unique[key[:2] + (field,)]
            token = _canonical(x[field])
            _need(token not in values, f"{_case_id(key)} duplicate {field}")
            values.add(token)
        starts[key] = x
    _need(tuple(starts) == KEYS, "missing or reordered reset")
    for name, pin in PINS.items():
        _need(sha256(blobs[name]).hexdigest() == pin, name + " byte digest mismatch")
    return specs, rows, parts, starts


def _read(directory):
    source = directory.parents[2] / "benchmark_release/stage3"
    return {name: ((directory if name == "starts.jsonl" else source) / name).read_bytes()
            for name in PINS}


@lru_cache(maxsize=1)
def _index():
    return _validate(_read(DATA))


def _filters(task, layout, seed):
    _need(task is None or task in CODES, "task must be A01 through H06")
    _need(layout is None or (type(layout) is int and 0 <= layout <= 4), "layout must be 0..4")
    _need(seed is None or (type(seed) is int and 1000 <= seed < 1050), "seed must be 1000..1049")
    if seed is not None and layout is not None:
        _need(layout == (seed - 1000)//10, "seed does not belong to layout")


def tasks(task=None):
    """Task specifications only. Excludes upstream validation scores."""
    _filters(task, None, None)
    specs = _index()[0]
    return [dict(code=c, **deepcopy({k: v for k, v in specs[c].items() if k != "passed"}))
            for c in CODES if task is None or c == task]


def objects(asset=None):
    """Upstream object parameters, assignment counts and two lift references."""
    parts = _index()[2]
    _need(asset is None or asset in parts, "unknown asset")
    return [deepcopy(x) for k, x in parts.items() if asset is None or asset == k]


def cases(task=None, layout=None, seed=None, asset=None):
    """Filter by upstream labels. No physics outcome is returned."""
    _filters(task, layout, seed)
    _, rows, parts, _ = _index()
    _need(asset is None or asset in parts, "unknown asset")
    return [dict(case_id=_case_id(key), code=key[0], layout=key[1], seed=key[2],
                 assets=rows[key]["assets"].split())
            for key in KEYS if (task is None or task == key[0])
            and (layout is None or layout == key[1]) and (seed is None or seed == key[2])
            and (asset is None or asset in rows[key]["assets"].split())]


def resolve(task, layout, seed):
    """Privileged scene-builder input. Never forward this dictionary to a policy."""
    _filters(task, layout, seed)
    key = task, layout, seed
    specs, rows, _, starts = _index()
    _need(key in rows, "expected a complete (task, layout, seed) key")
    spec = specs[task]
    row = rows[key]
    return dict(case_id=_case_id(key), **deepcopy(starts[key]),
                **{k: spec[k] for k in ("title", "goal", "family", "arms", "agv")},
                layout_spec=deepcopy(spec["layouts"][str(layout)]), assets=row["assets"].split(),
                trajectory_sha256=row["trajectory_sha256"], record_sha256=row["record_sha256"],
                upstream_commit=UPSTREAM_COMMIT, isaac_status="unvalidated")


def _verify_upstream(source, blobs, index):
    specs, rows, _, starts = index
    for name in ("tasks.json", "objects.csv", "cases.csv"):
        _need((source / name).read_bytes() == blobs[name], "source differs " + name)
    records = source / "records"
    names = {p.relative_to(records).as_posix() for p in records.rglob("*.json.gz")}
    _need(names == {_case_id(k) + ".json.gz" for k in KEYS}, "upstream record set mismatch")
    for key in KEYS:
        name = _case_id(key)
        x = _json(gzip.decompress((records / (name + ".json.gz")).read_bytes()))
        row = rows[key]
        _need(sha256(_canonical(x)).hexdigest() == row["record_sha256"], name + " record digest")
        _need(_key(x) == key and x["solver"] == "rule" and x["passed"] is True
              and x["layout_spec"] == specs[key[0]]["layouts"][str(key[1])]
              and x["assets"] == row["assets"].split()
              and x["trajectory_sha256"] == row["trajectory_sha256"], name + " record join")
        subset = {k: x[k] for k in START_FIELDS}
        _need(_canonical(subset) == _canonical(starts[key]), name + " reset projection mismatch")
    return len(rows)


def _check_index(blobs):
    for name, content in blobs.items():
        prefix = "benchmark/catalog/data/" if name == "starts.jsonl" else "benchmark_release/stage3/"
        res = subprocess.run(["git", "show", ":" + prefix + name], cwd=DATA.parents[2],
                             capture_output=True, check=False)
        _need(not res.returncode and res.stdout == content, "Git index differs " + name)
    return len(blobs)


def audit(source=None, *, git_index=False):
    """Always reread the files. Optionally check an upstream release and Git index."""
    blobs = _read(DATA)
    parsed = _validate(blobs)
    specs, rows, parts, _ = parsed
    n_sources = _verify_upstream(Path(source), blobs, parsed) if source is not None else 0
    n_index = _check_index(blobs) if git_index else 0
    single = sum(x["arms"] == "i10H" for x in specs.values())
    return dict(valid=True, upstream_commit=UPSTREAM_COMMIT, families=len({x["family"] for x in specs.values()}),
                tasks=len(specs), task_layouts=sum(len(x["layouts"]) for x in specs.values()),
                cases=len(rows), objects=len(parts), dual_arm_tasks=len(specs)-single, single_arm_tasks=single,
                agv_tasks=sum(x["agv"] for x in specs.values()),
                catalogue_tasks=sum(bool(x["assets"]) for x in specs.values()),
                catalogue_cases=sum(bool(x["assets"]) for x in rows.values()),
                unscaled_objects=sum(x["scale"] == 1 for x in parts.values()),
                upstream_records_checked=n_sources, git_index_files_checked=n_index,
                isaac_status="unvalidated", isaac_trials_in_catalog=0, data_sha256=dict(PINS))
