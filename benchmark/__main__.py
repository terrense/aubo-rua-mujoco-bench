"""Single trusted CLI for native, offline FactoryBench diagnostics."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

from . import ROOT
from .adapters import BACKENDS
from .catalog import audit, resolve
from .pairing.shared import wire
from .runner.lock import load


def prepare(key, args, folder, pin):
    case = resolve(*key)
    folder.mkdir(parents=True, exist_ok=False)
    oracle = args.mode == "oracle"
    ticks = 120
    action = {"probe_rad": .02, "reject_rad": .5}
    if oracle:
        import numpy as np
        from .adapters.mujoco.oracle import plan
        payload = plan(*key)
        np.savez_compressed(folder / "oracle.npz", **payload)
        action = {"actuator_sha256": wire.sha(payload["ctrl"].tobytes())}
        ticks = len(payload["ctrl"])
        if args.series and args.backend == "isaac":
            from .adapters.isaac.compile import write_scene
            write_scene(*key, folder / "isaac_scene")
    spec = dict(task=key[0], layout=key[1], seed=key[2], variant=args.mode,
                fault_schedule_id="none", replicate=0, spec_hash=case["record_sha256"],
                policy_hash=wire.identity(action), permissions="oracle" if oracle else "proprioception",
                clock="0", budget=ticks, limit_ticks=ticks, protocol=wire.PROTOCOL, units=wire.UNITS,
                contract_sha256=pin["lock_sha256"], group_id="native-diagnostics", case_id=case["case_id"])
    wire.key(spec)
    wire.write(folder / "manifest.json", dict(key=spec, backend=args.backend, pin=pin,
               series=args.series, official_score=False, action=action))
    return spec


def finish(folder, spec, backend, elapsed):
    result = wire.read(folder / "native.json")
    if result["key"] != spec or result["backend"] != backend:
        raise ValueError("native result scope")
    key = spec["task"], spec["layout"], spec["seed"]
    if spec["variant"] == "oracle":
        import numpy as np
        from .verifiers.a01 import grade, render
        with (np.load(folder / "raw.npz", allow_pickle=False) as raw,
              np.load(folder / "oracle.npz", allow_pickle=False) as payload):
            verdict = grade(*key, payload, raw)
            result["verdict"] = verdict
            result["passed"] = verdict["passed"] and result["stop_confirmed"]
            result["first_failure"] = verdict["first_failure"] or (
                None if result["stop_confirmed"] else "stop")
            wire.write(folder / "verdict.json", verdict)
            render(*key, payload, raw, backend, folder / "measured-reconstruction.mp4")
    result["worker_wall_s_shared"] = elapsed
    wire.write(folder / "result.json", result)
    (folder / "SHA256SUMS").write_bytes(wire.sums(folder))
    wire.verify(folder, ready=False)
    print(spec["variant"], backend, key, result["passed"], folder, flush=True)
    return result["passed"]


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["catalog", "smoke", "oracle"])
    p.add_argument("--backend", choices=BACKENDS, default="mujoco")
    p.add_argument("--task", choices=["A01", "B01"])
    p.add_argument("--layout", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--series", choices=["dev", "diagnostic"])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if not BACKENDS[args.backend]:
        p.error("real_robot is unsupported")
    if args.mode == "catalog":
        print(json.dumps(audit(), indent=2))
        return 0
    if args.series and (args.mode != "oracle" or args.seed is not None or args.layout is not None):
        p.error("a registered series fixes all oracle layouts and seeds")
    task = args.task or ("B01" if args.mode == "smoke" else "A01")
    if args.mode == "oracle" and task != "A01":
        p.error("only the A01 oracle is available")
    pin = load()
    if pin["bench_dirty"]:
        p.error("use a clean migration checkout")
    interpreter = sys.executable
    if args.backend == "isaac":
        interpreter = os.environ.get("RFB_ISAAC_PYTHON")
        if not interpreter or not Path(interpreter).is_file():
            p.error("set RFB_ISAAC_PYTHON to the Kit Python")
    root = (args.out or ROOT / "runs" / (args.mode+"-"+uuid4().hex)).resolve()
    if args.series:
        root.mkdir(parents=True, exist_ok=False)
        config = wire.read(ROOT / "configs/a01-oracle.json")
        seeds = config[args.series]
        cases = [(task, (s-1000)//10, s) for s in seeds]
        wire.write(root / "registration.json", dict(config=config, pin=pin, backend=args.backend,
                                                     series=args.series, cases=cases))
    else:
        cases = [(task, args.layout if args.layout is not None else 0,
                  args.seed if args.seed is not None else 1000)]
    passed = []
    width = 10
    for first in range(0, len(cases), width):
        items = {}
        for key in cases[first:first+width]:
            folder = root / str(key[2]) if args.series else root
            items[folder] = prepare(key, args, folder, pin)
        cmd = [interpreter, "-B", "-X", "utf8", "-u", "-m", "benchmark.runner.worker", *map(str, items)]
        start = time.monotonic()
        subprocess.run(cmd, cwd=ROOT, check=True, stdin=subprocess.DEVNULL,
                       env=dict(os.environ, RFB_CPU_PYTHON=sys.executable))
        elapsed = time.monotonic()-start
        for folder, spec in items.items():
            passed.append(finish(folder, spec, args.backend, elapsed))
    if args.series:
        wire.write(root / "summary.json", dict(planned=len(cases), passed=sum(passed),
                   actual=len(passed), official_score=False))
    return 0 if all(passed) else 1


if __name__ == "__main__":
    raise SystemExit(run())
