"""Trusted offline diagnostics. A CLI run always gets a fresh evidence directory."""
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
from .pairing.shared import wire
from .runner.lock import load


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["catalog", "smoke", "oracle"])
    p.add_argument("--backend", choices=BACKENDS, default="mujoco")
    p.add_argument("--task", choices=["A01", "B01"])
    p.add_argument("--layout", type=int, default=0)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if not BACKENDS[args.backend]:
        p.error("real_robot is unsupported")
    from .catalog import audit, resolve
    if args.mode == "catalog":
        print(json.dumps(audit(), indent=2))
        return 0
    args.task = args.task or ("B01" if args.mode == "smoke" else "A01")
    key = args.task, args.layout, args.seed
    case = resolve(*key)
    if args.mode == "oracle" and args.task != "A01":
        p.error("only the A01 oracle is qualified for this diagnostic")
    pin = load()
    if pin["bench_dirty"]:
        p.error("use a clean migration checkout")
    out = (args.out or ROOT / "runs" / (args.mode+"-"+uuid4().hex)).resolve()
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    interpreter = sys.executable
    if args.backend == "isaac":
        interpreter = os.environ.get("RFB_ISAAC_PYTHON")
        if not interpreter or not Path(interpreter).is_file():
            p.error("set RFB_ISAAC_PYTHON to the Kit Python")
    oracle = args.mode == "oracle"
    action = {"probe_rad": .02, "reject_rad": .5}
    if oracle:
        import numpy as np
        from .adapters.mujoco.oracle import plan
        payload = plan(*key)
        np.savez_compressed(out / "oracle.npz", **payload)
        action = {"actuator_sha256": wire.sha(payload["ctrl"].tobytes())}
    ticks = len(payload["ctrl"]) if oracle else 120
    # Diagnostic groups use the existing wire key, never a production worker score.
    spec = dict(task=args.task, layout=args.layout, seed=args.seed, variant=args.mode,
                fault_schedule_id="none", replicate=0, spec_hash=case["record_sha256"],
                policy_hash=wire.identity(action), permissions="oracle" if oracle else "proprioception",
                clock="0", budget=ticks, limit_ticks=ticks, protocol=wire.PROTOCOL, units=wire.UNITS,
                contract_sha256=pin["lock_sha256"], group_id="native-diagnostics", case_id=case["case_id"])
    wire.key(spec)
    wire.write(out / "manifest.json", dict(key=spec, backend=args.backend, pin=pin,
               official_score=False, action=action))
    cmd = [interpreter, "-B", "-X", "utf8", "-u", "-m", "benchmark.runner.worker", str(out)]
    subprocess.run(cmd, cwd=ROOT, check=True, stdin=subprocess.DEVNULL,
                   env=dict(os.environ, RFB_CPU_PYTHON=sys.executable))
    result = wire.read(out / "native.json")
    if result["key"] != spec or result["backend"] != args.backend:
        raise ValueError("native result scope")
    if oracle:
        from .verifiers.a01 import grade, render
        with np.load(out / "raw.npz", allow_pickle=False) as raw:
            verdict = grade(*key, payload, raw)
            result["verdict"] = verdict
            result["passed"] = verdict["passed"] and result["stop_confirmed"]
            result["first_failure"] = verdict["first_failure"] or (
                None if result["stop_confirmed"] else "stop")
            wire.write(out / "verdict.json", verdict)
            render(*key, payload, raw, args.backend, out / "measured-reconstruction.mp4")
    result["wall_s"] = time.monotonic()-start
    wire.write(out / "result.json", result)
    (out / "SHA256SUMS").write_bytes(wire.sums(out))
    wire.verify(out, ready=False)
    print(args.mode, args.backend, key, result["passed"], out, flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(run())
