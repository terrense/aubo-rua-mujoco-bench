"""D01 sensor v2. Qualify -> three manual microphone work orders -> guarded 36-cell matrix."""
import argparse
import copy
import gzip
from pathlib import Path
import sys
import time
import traceback
import unittest
import uuid
from . import sensor_run as old, pilot_api as api, sensor_grade as judge, sensor_broker as broker
from .pilot_plant import Plant
from .sensor_jail import BASE, probe
from .pilot_audit import audit, match
from .pilot_grade import evaluate
from .sensor_run import interact, fixture_provider
from .runner import (
    select,
    clean,
    summarize,
    RUNS,
    uid,
    exclusive,
    freeze,
    sha,
    identity,
    read,
    write,
    encode,
    lines,
    records,
    require,
    rev,
    physical,
    mj,
)
from .shared.wire import verify

PROTOCOL = api.REV
PILOT_RATE = "1/4"
VARIANTS = ("normal", "miss", "jam")
SCOPES = ("qualify", "pilot", "stage", "matrix")
MIN_TESTS = 54


def specs(scope):
    require(scope in SCOPES, "scope")
    return ("reference", "fixture") if scope == "qualify" else ("hosted",)


def sources():
    files = list(BASE.glob("pilot_*.py")) + list((BASE.parents[1] / "tests").glob("test_pilot*.py"))
    files += [BASE / "authority.py"]
    return {
        **old.sources(),
        **{p.relative_to(BASE.parents[1]).as_posix(): sha(p.read_bytes()) for p in files},
    }


def plan(contract, scope, kind, src, offset=0):
    require(kind in specs(scope), "scope mismatch")
    require((scope == "stage" and offset in (1, 2, 3)) or (scope != "stage" and not offset), "start")
    all_cases = old.plan(contract)
    by_variant = {c["variant"]: c for c in all_cases if c["mode"] == "rule" and c["clock"] == PILOT_RATE}
    small = [by_variant[v] for v in VARIANTS]
    if scope == "matrix":
        cases = [(c, 0) for c in all_cases]
    elif kind == "reference":
        cases = [(c, k) for k in range(4) for c in small]
    else:
        cases = [(c, offset) for c in small]
    out = []
    for template, k in cases:
        c = copy.deepcopy(template)
        require(
            c["asset_id"] == ["018_microphone"] and c["layout"] == 0 and c["seed"] == 1000, "wrong start"
        )
        mode = c["mode"]
        spec = identity(
            [
                api.GOAL,
                api.tools(mode),
                api.instructions(mode, "decision"),
                api.instructions(mode, "propose"),
            ]
        )
        c.update(
            episode_id=uuid.uuid4().hex[:20],
            protocol=PROTOCOL,
            scope=scope,
            start=k,
            prompt_hash=spec,
            controller_hash=identity(
                [template["controller_hash"], src["benchmark/pairing/pilot_plant.py"]]
            ),
            permissions=identity([mode, c["control"], spec]),
            policy_family=kind,
            policy_hash=identity([PROTOCOL, mode, kind, identity(src)]),
        )
        out.append(c)
    return out


def episode(root, c, kind, key=None):
    start = time.perf_counter()
    d = root / "episodes" / c["episode_id"]
    d.mkdir(parents=True)
    write(d / "case.json", c)
    env = Plant(c)
    write(d / "initial.json", physical(env))
    provider = (
        (lambda body: broker.invoke(key, body))
        if kind == "hosted"
        else (fixture_provider() if kind == "fixture" else None)
    )
    p = api.Peer(d, kind, c["mode"], provider, start=c["start"])
    try:
        out = clean(interact(env, c, p))
    finally:
        try:
            p.close()
        finally:
            lines(d / "frames.jsonl", p.frames)
            lines(d / "guest.jsonl", p.guest)
            lines(d / "calls.jsonl", p.calls)
            write(d / "runtime.json", p.jail.ready)
    # No terminal result or score exists until the policy is dead.
    write(d / "outcome.json", out)
    raw = clean(env.evidence())
    (d / "signals.json.gz").write_bytes(gzip.compress(encode(raw), compresslevel=1, mtime=0))
    score = judge.grade(c, raw, out)
    auth = judge.authority(c, raw, out)
    write(d / "score.json", score)
    write(d / "authority.json", auth)
    info = {k: c[k] for k in ("episode_id", "mode", "clock", "variant", "seed", "layout", "task")}
    phase = evaluate(c, raw, out, auth, score)
    write(d / "stages.json", phase)
    info.update(score)
    info.update({k: phase[k] for k in ("autonomous", "compliant", "exposed")})
    info.update(start=c["start"])
    info.update(
        seconds=round(time.perf_counter() - start, 3),
        calls=len(p.calls),
        proposals=sum(t["kind"] == "propose" for t in p.calls),
        decisions=sum(t["kind"] == "decision" for t in p.calls),
    )
    return info


def batch(root, cases, kind, key=None):
    out = root / kind
    out.mkdir()
    lines(out / "plan.jsonl", cases)
    rows = []
    for i, c in enumerate(cases):
        try:
            r = episode(out, c, kind, key)
        except Exception:
            (out / "fault.txt").write_text(traceback.format_exc(), encoding="utf8")
            raise
        with (out / "episodes.jsonl").open("ab") as f:
            f.write(encode(r))
        print(
            kind,
            i + 1,
            c["mode"],
            c["clock"],
            c["variant"],
            r["valid"],
            r["passed"],
            r.get("reason"),
            r.get("autonomous"),
            r["calls"],
            r["seconds"],
            flush=True,
        )
        rows.append(r)
        if kind != "hosted":
            require(r["valid"] and r["passed"], "reference or transport qualification failed")
    write(out / "summary.json", summarize(rows))
    return rows


def tests(folder):
    suite = unittest.TestSuite()
    for pattern in ("test_sensor*.py", "test_pilot*.py"):
        suite.addTests(unittest.TestLoader().discover(str(BASE.parents[1] / "tests"), pattern))
    with (folder / "tests.txt").open("w", encoding="utf8") as log:
        r = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    result = dict(n=r.testsRun, ok=r.wasSuccessful(), skipped=len(r.skipped))
    print("offline gate", result, flush=True)
    write(folder / "tests.json", result)
    require(result["ok"] and result["n"] >= MIN_TESTS and not result["skipped"], "offline tests")


def passed_pilot(rows):
    return (
        len(rows) == 3
        and tuple(r["variant"] for r in rows) == VARIANTS
        and all(
            r["mode"] == "rule"
            and r["clock"] == PILOT_RATE
            and r["start"] == 0
            and r["valid"]
            and r["authority_valid"]
            and r["passed"]
            and r["compliant"]
            and r["exposed"]
            and r["autonomous"]
            and not r["protection"]
            and r["stop_actor"] == "agent"
            for r in rows
        )
    )


def check(root, contract, src, scope, gate=None):
    digest = verify(root)
    cfg = read(root / "run.json")
    require(
        cfg["contract"] == contract.name
        and cfg["sources"] == src
        and cfg["protocol"] == PROTOCOL
        and cfg["scope"] == scope
        and cfg["batches"] == list(specs(scope))
        and cfg["gate"] == gate
        and cfg["hosted_bundle"] == identity(broker.pack("hosted")),
        "stale or unrelated package",
    )
    probes = read(root / "isolation.json")
    require(
        len(probes) == 2
        and all(
            x["runtime"]["ready"] == "isolated"
            and x["runtime"]["uid"] == 65534
            and len(x["checks"]) == 22
            and all(v is True for v in x["checks"].values())
            for x in probes
        ),
        "probe",
    )
    if scope == "qualify":
        t = read(root / "tests.json")
        require(t["ok"] and not t["skipped"] and t["n"] >= MIN_TESTS, "testing")
    else:
        require(cfg["api"] == broker.SETTINGS and cfg["pilot"] is None, "API")
    for kind in specs(scope):
        expected = plan(contract, scope, kind, src)
        cases = records(root / kind / "plan.jsonl")
        rows = records(root / kind / "episodes.jsonl")
        proof = read(root / (kind + "-audit.json"))
        require(
            proof["kind"] == kind
            and proof["n"] == len(cases) == len(rows) == len(expected) == len(proof["replay"])
            and len(set(c["episode_id"] for c in cases)) == len(cases),
            "coverage",
        )
        for c, r, exp, p in zip(cases, rows, expected, proof["replay"]):
            match(c, dict(exp, episode_id=c["episode_id"]), "scope drift")
            require(
                c["episode_id"] == r["episode_id"] == p["id"] and p["ticks"] == r["end_tick"], "identity"
            )
            d = root / kind / "episodes" / c["episode_id"]
            match(c, read(d / "case.json"), "identity")
            score = read(d / "score.json")
            match(score, {k: r[k] for k in score}, "row integrity")
            require(all(r[k] == c[k] for k in ("mode", "variant", "clock", "start")), "row mode")
            phase = read(d / "stages.json")
            require(all(phase[k] == r[k] for k in ("autonomous", "compliant", "exposed")), "phase")
        if scope == "qualify":
            require(
                all(r["authority_valid"] and r["valid"] and r["passed"] and r["compliant"] for r in rows),
                "reference not solvable",
            )
        elif scope == "pilot":
            require(
                passed_pilot(rows) and proof["unique_provider_ids"] == proof["calls"] > 0,
                "pilot did not pass the autonomous gate",
            )
    return digest


def run(contract, scope, gate=None, pilot=None, offset=0):
    src = sources()
    require(
        (scope == "qualify") == (gate is None) and (scope == "matrix") == (pilot is not None),
        "gate arguments",
    )
    stamp = check(gate, contract, src, "qualify") if gate else None
    receipt = check(pilot, contract, src, "pilot", stamp) if pilot else None
    cases = {kind: plan(contract, scope, kind, src, offset) for kind in specs(scope)}
    tag = uid("pilot-" + scope)
    dest = RUNS / tag
    tmp = RUNS / ("." + tag)
    tmp.mkdir()
    print(tag, identity(src), flush=True)
    live = scope != "qualify"
    cfg = dict(
        protocol=PROTOCOL,
        contract=contract.name,
        run=tag,
        gate=stamp,
        pilot=receipt,
        sources=src,
        scope=scope,
        batches=list(cases),
        start=offset,
        commit=rev(),
        mujoco=mj.__version__,
        python=sys.version.split()[0],
        api=broker.SETTINGS if live else None,
        hosted_bundle=identity(broker.pack("hosted")),
        step_ms=2,
        panels_hz=100,
        panel_delay_ms=10,
        lag_limit_ms=250,
        policy_calls=48,
        proposal_calls=1,
        world="current guest observations only",
    )
    write(tmp / "run.json", cfg)
    key = None
    if live:
        key = old.token_input()
        old.provider_probe(key)
    with exclusive():
        write(tmp / "isolation.json", probe(tmp))
        if not live:
            tests(tmp)
        require(src == sources(), "source drift before run")
        for kind, entries in cases.items():
            rows = batch(tmp, entries, kind, key)
    require(src == sources(), "source drift")
    for kind in cases:
        report = audit(tmp, kind, 3)
        write(tmp / (kind + "-audit.json"), report)
        print("verified", kind, report["n"], report["ticks"], report["calls"], flush=True)
    require(src == sources(), "source drift after replay")
    freeze(tmp, dest)
    if not live:
        check(dest, contract, src, "qualify")
    print("ready", tag, verify(dest), flush=True)
    if scope == "pilot":
        print("matrix eligibility", passed_pilot(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=SCOPES)
    parser.add_argument("--contract", required=True)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    run(select(args.contract), args.scope, args.gate, args.pilot, args.start)
