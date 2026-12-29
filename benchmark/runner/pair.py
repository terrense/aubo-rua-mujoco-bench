"""One predeclared A01 baseline pair. Repeats are fresh paired regressions."""
from argparse import Namespace
from pathlib import Path
import os
from uuid import uuid4

from benchmark.pairing.shared import wire
from benchmark.runner.lock import ROOT

CASE = ("A01", 4, 1040)
ENGINES = ("mujoco", "isaac")
PIN_FIELDS = ("bench_sha", "core_sha", "core_sha256", "adapter_tree", "lock_sha256")
MODEL = dict(model_lock="e8ff47928608f740f61011a2fc2e10ff3848cd74989891f8edf16dcab99b7502",
             system="98bfb04da37d9116aa2fe5382af89617296253c164016bcc9f67908b53633300",
             timeout_s=360, step_budget=1, tools=["pick_place"], seed=1000,
             offline=True, device="cpu", untrusted_code=False)
GRADER = "2b4a3bac51a91744f96ea24bd58ae81093545382ffc83341cc4a1263c6520f3e"


def registration(pin, prior=None):
    return dict(split="holdout" if prior is None else "regression",
                first_registration=prior, official_score=False, protocol=wire.PROTOCOL,
                case=list(CASE), backends=list(ENGINES), variant="baseline",
                permissions="RGB-only", profile="A01-overhead-rgb-v1", clock="0",
                reset_steps=140, budget=2926, input_limit=2048, output_limit=64,
                model=MODEL, grader=GRADER, pin={k: pin[k] for k in PIN_FIELDS})


def _create(path, obj):
    with path.open("xb") as stream:
        stream.write(wire.encode(obj))


def registered(path):
    doc = wire.read(path / "registration.json")
    digest = wire.identity(doc)
    wire.require((path / "registration.sha256").read_text().strip() == digest,
                 "registration digest mismatch")
    return doc, digest


def run_pair(args, pin, launch):
    from benchmark.runner.invoke import settings
    wire.require(settings() == MODEL, "fixed baseline model or prompt drift")
    wire.require(wire.sha((ROOT/"benchmark/verifiers/a01.py").read_bytes()) == GRADER,
                 "physical grader drift")
    root = args.out.resolve()
    first = root / "holdout"
    prior = None
    folder = first
    if args.series == "regression":
        original, prior = registered(first)
        wire.require(original == registration(original["pin"]) and
                     wire.read(first/"started.json") == {"registration": prior},
                     "missing initial attempt")
        folder = root / ("regression-" + uuid4().hex)
    plan = registration(pin, prior)
    if not folder.exists():
        folder.mkdir(parents=True, exist_ok=False)
        _create(folder/"registration.json", plan)
        (folder/"registration.sha256").write_text(wire.identity(plan)+"\n", encoding="ascii")
    existing, digest = registered(folder)
    wire.require(existing == plan and not (folder/"started.json").exists(),
                 "pinned split changed or consumed, use a paired regression")
    print("Registration", digest, folder, flush=True)
    if args.register_only:
        return 0
    wire.require(Path(os.environ.get("RFB_ISAAC_PYTHON", "")).is_file(),
                 "set RFB_ISAAC_PYTHON before consuming the pair")
    marker = dict(registration=digest)
    if prior is None:
        # A new --out does not buy another initial attempt in this checkout.
        sentinel = ROOT / "runs/holdouts/A01-L4-1040.json"
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        _create(sentinel, marker)
    _create(folder/"started.json", marker)
    passed = []
    for engine in ENGINES:
        single = Namespace(**vars(args))
        single.backend, single.out = engine, folder / engine
        single.task, single.layout, single.seed = CASE
        single.registration = digest
        passed.append(launch(single, pin, CASE[0]) == 0)
    # Recompute both native outcomes before publishing the summary.
    report = review(folder)
    wire.require([x["passed"] for x in report["episodes"]] == passed, "outcome drift")
    _create(folder/"summary.json", report)
    (folder/"SHA256SUMS").write_bytes(wire.sums(folder))
    wire.verify(folder, ready=False)
    print(report["split"], report["passed"], "of 2", folder, flush=True)
    return 0 if all(passed) else 1


def review(folder, *, expected=None):
    from benchmark.verifiers.rgb_audit import audit, frozen
    doc, digest = registered(folder)
    if expected is not None:
        wire.require(expected == digest, "unexpected registration")
    prior = None
    if folder.name != "holdout":
        first = folder.parent / "holdout"
        original, prior = registered(first)
        wire.require(folder.name.startswith("regression-") and
                     original == registration(original["pin"]) and
                     wire.read(first/"started.json") == {"registration": prior}, "unbound regression")
    wire.require(doc == registration(doc["pin"], prior) and
                 wire.read(folder/"started.json") == {"registration": digest}, "registration drift")
    wire.require(wire.sha((ROOT/"benchmark/verifiers/a01.py").read_bytes()) == GRADER,
                 "physical grader mismatch")
    rows = []
    reference = None
    for engine in ENGINES:
        path = folder / engine
        manifest = wire.read(path / "manifest.json")
        key = manifest["key"]
        wire.require(manifest["backend"] == engine and manifest["series"] == doc["split"]
                     and manifest["registration"] == digest and manifest["action"]["model"] == MODEL
                     and key["variant"] == "baseline"
                     and (key["task"], key["layout"], key["seed"]) == CASE,
                     "wrong registered episode")
        source, pair, row = audit(path)
        wire.require(all(source[k] == doc["pin"][k] for k in PIN_FIELDS), "registration pin drift")
        wire.require(wire.sha(frozen(source["bench_sha"], "benchmark/verifiers/a01.py")) == GRADER,
                     "recorded grader mismatch")
        if reference is None:
            reference = source, pair
        wire.require((source, pair) == reference, "unpaired source or wire key")
        result = wire.read(path/"result.json")
        wire.require(result["before"]["steps"] == 140 and result["after"]["steps"] ==
                     (3066 if row["dispatched"] else 140), "physical budget mismatch")
        if "loop" not in result:
            wire.require(not row["dispatched"] and not row["passed"]
                         and row["first_failure"] in ("localize", "reach")
                         and result["before"] == result["after"]
                         and not any((path / f).exists() for f in
                                     ("inference.json", "prompt.json", "loop.json", "sensor-control.npz")),
                         "missing baseline trace")
        elif row["dispatched"]:
            wire.require(result["request"]["capability"] == "arm.pick_place"
                         and result["request"]["arguments"]["steps"] == 2926
                         and result["loop"]["request"]["arguments"] == {}
                         and result["loop"]["finish"] == "expired", "unexpected macro")
        rows.append(row)
    return dict(audit="PASS", split=doc["split"], registration=digest, original=prior,
                official_score=False, planned=2, actual=2, paired=1, source=reference[0],
                passed=sum(row["passed"] for row in rows), episodes=rows)


def verify_pair(folder, expected=None):
    seal = wire.verify(folder, ready=False)
    report = review(folder, expected=expected)
    wire.require(report == wire.read(folder/"summary.json"), "pair summary mismatch")
    return dict(**report, sealed_sha256=seal)
