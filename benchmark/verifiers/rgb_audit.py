"""Regrade a whole A01 RGB development set, or one pair with --smoke. Exit zero means audit passed."""

import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from benchmark.adapters.aubo import PHASES, profile
from benchmark.catalog import resolve
from benchmark.pairing.shared import wire
from benchmark.runner.lock import ROOT, git
from benchmark.stage3 import bench
from benchmark.verifiers.a01 import _events, grade
from PIL import Image

check = wire.require
RGB = "A01-overhead-rgb-v1"
VERSION = "A01-RGB-v1 (physical checks A01-oracle-v2)"


@lru_cache(maxsize=64)
def frozen(revision, filename):
    # Use the recorded Git bytes, independent of checkout newline conversion.
    return subprocess.check_output(["git", "-C", str(ROOT), "cat-file", "blob", revision+":"+filename])


def source_check(revision, pin, action, variant):
    raw = frozen(revision, "RUA_CORE_LOCK.json")
    lock = json.loads(raw)
    check(wire.sha(raw) == pin["lock_sha256"] and pin["core_sha"] == lock["commit"]
          and pin["core_sha256"] == lock["source_sha256"] and pin["provider"] == lock["provider"],
          "recorded Core mismatch")
    sources = ["runner/rgb.py", "adapters/arm.py", "adapters/aubo_ik.py", "adapters/aubo.py"]
    if variant == "baseline":
        sources.extend("runner/"+p for p in ("baseline.py", "invoke.py", "local_cpu/cpu_broker.py",
                                             "local_cpu/model_inventory.py"))
        frozen_lock = frozen(revision, "benchmark/runner/local_cpu/qwen.lock.json")
        check(action["model"]["model_lock"] == wire.sha(frozen_lock), "model lock drift")
    if revision != "111fe996b8dfa810b956a2d891db849a4aad000b":
        expected = {p: wire.sha(frozen(revision, "benchmark/"+p)) for p in sources}
        check(action["sources"] == expected, "policy source drift")


def _model_evidence(folder, result, native, perception):
    """Only localization or motion preflight may end a baseline before inference."""
    decision_files = ("loop.json", "prompt.json", "inference.json")
    failure = result["first_failure"]
    if not result["dispatched"] and failure in ("localize", "reach"):
        check(result["before"] == native["before"] == native["after"] == result["after"]
              and native["first_failure"] == failure
              and all("loop" not in record and "receipt" not in record and "request" not in record
                      for record in (result, native))
              and not any((folder / f).exists() for f in decision_files + (
                  "post-action.json", "sensor-control.npz", "commands.sqlite")),
              "unexpected activity before inference")
        if failure == "localize":
            check(bool(perception.get("reason")), "missing localization failure")
        else:
            check("part" in perception and "zone" in perception and "reason" not in perception
                  and bool(result.get("detail")) and result["detail"] == native.get("detail"),
                  "missing motion preflight failure")
        return False
    check(all(isinstance(record.get("loop"), dict) for record in (native, result))
          and all((folder / f).is_file() for f in decision_files)
          and (not result["dispatched"] or (folder / "post-action.json").is_file()),
          "missing baseline model evidence")
    return True


def audit(folder):
    seal = wire.verify(folder, ready=False)
    manifest, native, result, snapshot, perception = (
        wire.read(folder / name) for name in
        ("manifest.json", "native.json", "result.json", "public.json", "perception.json")
    )
    key, backend, pin = (manifest[k] for k in ("key", "backend", "pin"))
    check(backend in ("mujoco", "isaac") and manifest["official_score"] is False, "scope")
    check(pin["bench_dirty"] is False and pin["schema"] == "contract-v1", "unlocked source")
    check(pin["provider"]["version"] == pin["core_sha"], "provider pin")
    revision = pin["bench_sha"]
    check(len(revision) == 40 and all(c in "0123456789abcdef" for c in revision), "source revision")
    check(git(ROOT, "rev-parse", revision+":benchmark/adapters") == pin["adapter_tree"], "adapter drift")
    if backend == "isaac":
        gpu = wire.read(folder / "isaac_backend.json")
        check(gpu["pipeline"] and gpu["dynamics"] and gpu["device"].startswith("cuda")
              and gpu["broadphase"].lower() == "gpu" and gpu["case_id"] == key["case_id"], "GPU receipt")
    check(all(native[k] == manifest[k] == result[k] for k in ("key", "backend", "pin")), "pins")
    check(result["estimate"] == native["estimate"] == perception, "perception mismatch")
    check(result["sensor_profile"] == native["sensor_profile"] == "RGB-only", "sensor track")
    check(result["stop_confirmed"] is native["stop_confirmed"], "stop evidence")
    check(result["dispatched"] is native["dispatched"] and type(result["dispatched"]) is bool, "dispatch")
    check(not (folder / "oracle.npz").exists(), "oracle payload in RGB run")
    pair = wire.key(key)
    args = key["task"], key["layout"], key["seed"]
    case = resolve(*args)
    n = sum(PHASES.values())
    check(args[0] == "A01" and args[1] == (args[2] - 1000) // 10, "A01 layout")
    variant = key["variant"]
    check(variant in ("sensor", "baseline"), "RGB track required")
    source_check(revision, pin, manifest["action"], variant)
    has_model = variant == "baseline" and _model_evidence(folder, result, native, perception)
    if has_model:
        loop = wire.read(folder/"loop.json")
        infer = wire.read(folder/"inference.json")
        prompt = wire.read(folder/"prompt.json")
        check(native["loop"] == result["loop"] == loop, "decision record drift")
        check(infer["profile"] == manifest["action"]["model"] and 0 < infer["output_tokens"] <= 64
              and infer["seconds"] <= infer["profile"]["timeout_s"], "inference budget")
        check(wire.sha(prompt["system"].encode()) == infer["profile"]["system"], "prompt drift")
        public = {which: {k: perception[which][k] for k in ("center_m","size_m","yaw_rad","confidence")}
                  for which in ("part", "zone")}
        if pin["bench_sha"] != "48625e32dafec1c347bc393affd03d6203d7486c":
            public["motion_checks"] = dict(joint_range=True, drive_rate=True, steps=n)
        check(json.loads(prompt["prompt"]) == {"capabilities":["pick_place"], "view":public},
              "unauthorized model inputs")
        check(loop["model_calls"] == 1 and 0 < infer["input_tokens"] <= 2048, "model budget")
        if result["dispatched"]:
            check(loop["dispatch_calls"] == loop["model_calls"] == 1 and loop["fresh_after"]
                  and loop["decision"] == "pick_place" and not loop["error"], "policy protocol")
            response = json.loads(infer["text"])
            check(response["capability"] == "pick_place" and response["arguments"] == {}, "model choice")
            post = wire.read(folder/"post-action.json")
            check(post["snapshot_id"] == result["receipt"]["snapshot_id"]
                  and post["state_version"] == 1 and post["payload"]["steps"] == 3066
                  and loop["request"]["command_id"] == result["request"]["command_id"]
                  and loop["receipts"] == [result["receipt"]], "receipt chain")
        else:
            check(result["before"] == result["after"] and not loop["dispatch_calls"]
                  and not loop["receipts"] and result["stop_confirmed"], "refusal changed state")
            check(loop["decision"] == result["first_failure"] and loop["decision"] in ("refused", "invalid"),
                  "refusal evidence")
            if loop["decision"] == "refused":
                answer = json.loads(infer["text"])
                check(answer["finish"] is True and answer.get("claimed_success", False) is False,
                      "incorrect refusal")
    expected = dict(variant=variant, permissions="RGB-only", group_id="native-diagnostics",
                    spec_hash=case["record_sha256"], case_id=case["case_id"],
                    budget=n, limit_ticks=n, clock="0", replicate=0, fault_schedule_id="none",
                    policy_hash=wire.identity(manifest["action"]), contract_sha256=pin["lock_sha256"])
    check(all(key.get(k) == v for k, v in expected.items()), "invalid RGB key")
    check(manifest["action"]["profile"] == RGB and
          manifest["action"]["source"] == pin["provider"]["vision"] ==
          "agent_harness.manipulation.plane_rgb.measure_color", "vision version")
    calibration = wire.read(folder / "sensor/calibration.json")
    check(calibration["profile"] == snapshot["calibration_version"] == RGB, "optics version")
    data = snapshot["payload"]
    check(all(data[k] == calibration[k] for k in ("K", "world_T_camera", "table_z_m")), "calibration")
    with Image.open(folder / "sensor/rgb.png") as im:
        check(im.mode == "RGB" and im.size == (960, 720) and wire.sha(im.tobytes()) == data["rgb_sha256"],
              "image mismatch")
    row = dict(backend=backend, seed=args[2], layout=args[1], sealed_sha256=seal,
               dispatched=result["dispatched"], stop_confirmed=result["stop_confirmed"],
               hold_claims=0, false_hold_rate=None, carry_bilateral_fraction=None,
               lost_bilateral_during_carry=None, drop_during_carry=None,
               last5_peak_abs=None, passed=False, first_failure=result["first_failure"])
    if has_model:
        row.update(model_decision=loop["decision"], inference_s=infer["seconds"],
                   steps=result["after"]["steps"]-result["before"]["steps"])
    if not result["dispatched"]:
        check(result["passed"] is False and row["first_failure"] and
              native["first_failure"] == row["first_failure"], "non-dispatch must fail")
        check(not (folder / "raw.npz").exists() and not (folder / "verdict.json").exists(),
              "unexpected trace for refused command")
    else:
        with (np.load(folder / "raw.npz", allow_pickle=False) as raw,
              np.load(folder / "sensor-control.npz", allow_pickle=False) as tape):
            check(result["request"] == native["request"] and result["receipt"] == native["receipt"],
                  "receipt mismatch")
            req = result["request"]
            check(req["arguments"]["snapshot_id"] == snapshot["snapshot_id"] and
                  req["arguments"]["ctrl_sha256"] == wire.sha(tape["ctrl"].tobytes()) and
                  req["command_id"] == result["receipt"]["command_id"], "request binding")
            old = wire.read(folder / "verdict.json")
            check(old == result["verdict"] and old["version"] == VERSION, "verdict version")
            verdict = grade(*args, tape, raw, version="A01-oracle-v2")
            check(all(old[k] == verdict[k] for k in ("checks", "passed", "first_failure", "phases")),
                  "regrade mismatch")
            passed = verdict["passed"] and result["stop_confirmed"]
            failure = verdict["first_failure"] or (None if result["stop_confirmed"] else "stop")
            check(result["passed"] is passed and failure == row["first_failure"], "conclusion mismatch")
            load, _, _ = _events(bench.model(*args), raw["contacts"], n)
            start = sum(PHASES[p] for p in ("approach", "grasp", "lift"))
            carry = slice(start, start + PHASES["carry"])
            bilateral = load[carry].min(axis=1) > .10
            lifted = verdict["checks"]["lift"]
            dropped = lifted and bool(((load[carry].max(axis=1) < .10) &
                                       (raw["qpos"][carry, 18] < raw["qpos"][0, 18] + .078)).any())
            peak = np.abs(raw["qvel"][-5:, :16]).max(axis=0)
            check(not row["stop_confirmed"] or np.all(peak <= .01), "unconfirmed multi-axis stop")
            row.update(passed=passed, last5_peak_abs=peak.tolist(), lift=lifted,
                       carry_bilateral_fraction=float(bilateral.mean()),
                       lost_bilateral_during_carry=bool((~bilateral).any()) if lifted else None,
                       drop_during_carry=dropped if lifted else None,
                       first_tick_xy_error_m=float(np.linalg.norm(
                           raw["qpos"][0, 16:18] - perception["part"]["center_m"][:2])))
    source = {k: pin[k] for k in ("core_sha", "core_sha256", "bench_sha", "adapter_tree", "lock_sha256")}
    source["policy_hash"] = key["policy_hash"]
    source["variant"] = variant
    return source, pair, row


def main(paths):
    if paths[:1] == ["--pair"]:
        from benchmark.runner.pair import verify_pair
        check(len(paths) in (2, 3), "use --pair FOLDER [REGISTRATION_SHA256]")
        report = verify_pair(Path(paths[1]), paths[2] if len(paths) == 3 else None)
        print(json.dumps(report, allow_nan=False))
        return
    smoke = paths[:1] == ["--smoke"]
    if smoke:
        paths = paths[1:]
    seeds = [1000] if smoke else [1000, 1001, 1002]
    check(len(paths) == 2*len(seeds), "incorrect split size")
    rows, paired, source = [], {"mujoco": set(), "isaac": set()}, None
    for path in paths:
        current, pair, row = audit(Path(path))
        if source is None:
            source = current
        check(source == current, "mixed source or policy versions")
        group = paired[row["backend"]]
        check(pair not in group, "duplicate case")
        group.add(pair)
        rows.append(row)
    check(len(paired["mujoco"]) == len(seeds) and paired["mujoco"] == paired["isaac"], "unpaired RGB cases")
    summary = {}
    for b in paired:
        group = [r for r in rows if r["backend"] == b]
        check(sorted(r["seed"] for r in group) == seeds, "incorrect development seeds")
        summary[b] = dict(actual=len(group), passed=sum(r["passed"] for r in group),
                          dispatched=sum(r["dispatched"] for r in group))
    print(json.dumps(dict(audit="PASS", split="smoke" if smoke else "dev", official_score=False, source=source, summary=summary,
                          axis_order=[p[0] for p in profile()],
                          axis_units=(["rad/s"]*6 + ["m/s"]*2)*2,
                          episodes=rows), allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1:])
