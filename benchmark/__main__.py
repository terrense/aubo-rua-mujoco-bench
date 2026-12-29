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
    if args.mode in ("sensor", "baseline"):
        action = {"profile": "A01-overhead-rgb-v1", "source": pin["provider"]["vision"],
                  "sources": {p: wire.sha((ROOT / "benchmark" / p).read_bytes()) for p in
                              ("runner/rgb.py", "adapters/arm.py", "adapters/aubo_ik.py", "adapters/aubo.py")}}
        ticks = 2926
        if args.mode == "baseline":
            from .runner.invoke import settings
            action["model"] = settings()
            for name in ("baseline.py", "invoke.py", "local_cpu/cpu_broker.py", "local_cpu/model_inventory.py"):
                action["sources"]["runner/"+name] = wire.sha((ROOT/"benchmark/runner"/name).read_bytes())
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
                policy_hash=wire.identity(action), permissions={"oracle":"oracle","sensor":"RGB-only","baseline":"RGB-only","smoke":"proprioception"}[args.mode],
                clock="0", budget=ticks, limit_ticks=ticks, protocol=wire.PROTOCOL, units=wire.UNITS,
                contract_sha256=pin["lock_sha256"], group_id="native-diagnostics", case_id=case["case_id"])
    wire.key(spec)
    wire.write(folder / "manifest.json", dict(key=spec, backend=args.backend, pin=pin,
               series=args.series, official_score=False, action=action,
               **({"registration": args.registration} if hasattr(args, "registration") else {})))
    return spec


def finish(folder, spec, backend, elapsed):
    result = wire.read(folder / "native.json")
    if result["key"] != spec or result["backend"] != backend:
        raise ValueError("native result scope")
    key = spec["task"], spec["layout"], spec["seed"]
    vision = spec["variant"] in ("sensor", "baseline")
    if spec["variant"] == "oracle" or (vision and result["dispatched"]):
        import numpy as np
        from .verifiers.a01 import grade, render
        with (np.load(folder / "raw.npz", allow_pickle=False) as raw,
              np.load(folder / ("sensor-control.npz" if vision else "oracle.npz"), allow_pickle=False) as payload):
            verdict = grade(*key, payload, raw)
            if vision:
                # Only the post-episode verifier accesses recorded object positions.
                verdict["version"] = "A01-RGB-v1 (physical checks A01-oracle-v2)"
                pred = result["estimate"]["part"]["center_m"][:2]
                goal = result["estimate"]["zone"]["center_m"][:2]
                verdict["metrics"].update(
                    first_tick_xy_error_m=float(np.linalg.norm(raw["qpos"][0,16:18]-pred)),
                    goal_xy_error_m=float(np.linalg.norm(np.subtract(goal, verdict["metrics"]["goal_xy_m"]))),
                    carry_bilateral_fraction=verdict["phases"]["carry"]["bilateral_fraction"],
                    false_hold_rate=None,
                    false_hold_claims=0,
                    hold_claims=0)
                # A drop requires physical evidence of a lost load before intentional release.
                from .verifiers.a01 import _events
                from .stage3 import bench
                from .adapters.aubo import PHASES
                n = len(raw["qpos"])
                pads, _, _ = _events(bench.model(*key), raw["contacts"], n)
                lift_end = sum(list(PHASES.values())[:3])
                carry = slice(lift_end, lift_end+PHASES["carry"])
                verdict["metrics"]["lost_bilateral_during_carry"] = (
                    bool((pads[carry].min(axis=1) <= .10).any()) if verdict["checks"]["lift"] else None)
                verdict["metrics"]["drop_during_carry"] = bool(
                    verdict["checks"]["lift"] and
                    ((pads[carry].max(axis=1) < .1) &
                     (raw["qpos"][carry,18] < raw["qpos"][0,18]+.078)).any())
            result["verdict"] = verdict
            result["passed"] = verdict["passed"] and result["stop_confirmed"]
            result["first_failure"] = verdict["first_failure"] or (
                None if result["stop_confirmed"] else "stop")
            if spec["variant"] == "baseline":
                loop = result["loop"]
                if (loop["fresh_after"] is not True or loop["error"] or loop["dispatch_calls"] != 1
                        or loop["decision"] != "pick_place" or loop["model_calls"] != 1):
                    result["passed"] = False
                    result["first_failure"] = result["first_failure"] or "control_loop"
            wire.write(folder / "verdict.json", verdict)
            render(*key, payload, raw, backend, folder / "measured-reconstruction.mp4", profile=spec["variant"])
    result["worker_wall_s_shared"] = elapsed
    wire.write(folder / "result.json", result)
    (folder / "SHA256SUMS").write_bytes(wire.sums(folder))
    wire.verify(folder, ready=False)
    print(spec["variant"], backend, key, result["passed"], folder, flush=True)
    return result["passed"]


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["catalog", "smoke", "oracle", "sensor", "baseline"])
    p.add_argument("--backend", choices=BACKENDS)
    p.add_argument("--task", choices=["A01", "B01"])
    p.add_argument("--layout", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--series", choices=["dev", "diagnostic", "holdout", "regression"])
    p.add_argument("--out", type=Path)
    p.add_argument("--register-only", action="store_true")
    args = p.parse_args()
    paired = args.series in ("holdout", "regression")
    if args.register_only and args.series != "holdout":
        p.error("--register-only requires --series holdout")
    if paired and (args.mode != "baseline" or args.backend or args.task or args.layout is not None
                   or args.seed is not None or not args.out):
        p.error("paired baseline requires --out and fixes both backends and the entire case")
    args.backend = args.backend or "mujoco"
    if not BACKENDS[args.backend]:
        p.error("real_robot is unsupported")
    if args.mode == "catalog":
        print(json.dumps(audit(), indent=2))
        return 0
    if args.series and not paired and (args.mode != "oracle" or args.seed is not None or args.layout is not None):
        p.error("a registered series fixes all oracle layouts and seeds")
    task = args.task or ("B01" if args.mode == "smoke" else "A01")
    if args.mode in ("oracle","sensor","baseline") and task != "A01":
        p.error("only the A01 grasp task is available")
    if args.mode == "baseline" and (args.seed not in (None, 1000, 1001, 1002) or args.layout not in (None, 0)):
        p.error("baseline is restricted to the A01 development split")
    pin = load()
    if pin["bench_dirty"]:
        p.error("use a clean migration checkout")
    if paired:
        from .runner.pair import run_pair
        return run_pair(args, pin, launch)
    return launch(args, pin, task)


def launch(args, pin, task):
    batch = args.series in ("dev", "diagnostic")
    interpreter = sys.executable
    if args.backend == "isaac":
        interpreter = os.environ.get("RFB_ISAAC_PYTHON")
        if not interpreter or not Path(interpreter).is_file():
            raise ValueError("set RFB_ISAAC_PYTHON to the Kit Python")
    root = (args.out or ROOT / "runs" / (args.mode+"-"+uuid4().hex)).resolve()
    if batch:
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
            folder = root / str(key[2]) if batch else root
            items[folder] = prepare(key, args, folder, pin)
        cmd = [interpreter, "-B", "-X", "utf8", "-u", "-m", "benchmark.runner.worker", *map(str, items)]
        start = time.monotonic()
        env = dict(os.environ, RFB_CPU_PYTHON=sys.executable)
        if args.mode in ("sensor", "baseline") and args.backend == "isaac":
            env["ENABLE_CAMERAS"] = "1"
        subprocess.run(cmd, cwd=ROOT, check=True, stdin=subprocess.DEVNULL, env=env)
        elapsed = time.monotonic()-start
        for folder, spec in items.items():
            if (folder / "worker-error.txt").is_file():
                raise RuntimeError((folder / "worker-error.txt").read_text(encoding="utf8"))
            passed.append(finish(folder, spec, args.backend, elapsed))
    if batch:
        wire.write(root / "summary.json", dict(planned=len(cases), passed=sum(passed),
                   actual=len(passed), official_score=False))
    return 0 if all(passed) else 1


if __name__ == "__main__":
    raise SystemExit(run())
