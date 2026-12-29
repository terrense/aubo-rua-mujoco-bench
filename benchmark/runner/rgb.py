"""RGB-only diagnostic, one calibrated frame and a fixed non-agent estimator.

Only the public pinhole image and calibration cross to the perception process.
The worker does not receive paths, engine identity, a seed, or object geometry.
"""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from agent_harness.contracts import (ActionRequest, ExecutionReceipt, ExecutionStatus,
    FailureCode, ObservationSnapshot, new_command_id, new_episode_id, new_snapshot_id)
from agent_harness.runtime import ExecutionLedger
from benchmark.adapters.aubo import DT, PHASES, replay_controls
from benchmark.pairing.shared import wire

# Fixed code under the pinned Core. No user code, tool calls, or evaluator imports.
VISION = """
import base64, json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from agent_harness.manipulation.plane_rgb import measure_color
s = json.load(sys.stdin)
a = np.frombuffer(base64.b64decode(s["rgb"], validate=True), np.uint8).reshape(720,960,3)
K,T,z = s["K"], s["world_T_camera"], s["table_z_m"]
# Restrict the optical field to the public i10H work area. No GT masks.
y,x = np.indices(a.shape[:2])
xw = (x-K[0][2])*(T[2][3]-z)/K[0][0]+T[0][3]
yw = -(y-K[1][2])*(T[2][3]-z)/K[1][1]+T[1][3]
rgb = a.copy()
rgb[(xw < -.71) | (xw > .05) | (abs(yw) > .27)] = 0
try:
    part = measure_color(rgb, K, T, z+.035, (245,112,26), hue_tolerance_deg=26,
                         allow_circular_arc=True, occluder_rgb=(45,145,235))
    zone = measure_color(rgb, K, T, z+.001, (24,164,115), outline=True,
                         require_yaw=False, hue_tolerance_deg=29)
    print(json.dumps(dict(part=part, zone=zone), allow_nan=False))
except ValueError as e:
    print(json.dumps(dict(reason=str(e))))
"""
MOTION = """
import sys,json
sys.path.insert(0, sys.argv[1])
from benchmark.adapters.arm import motion
data=json.load(sys.stdin)
try:
    controls=motion(**data)
    print(json.dumps({"ctrl":controls.tolist()}, allow_nan=False))
except ValueError as e:
    print(json.dumps({"reason":str(e)}))
"""


def fixed_tool(python, code, source, payload):
    keep = {"SYSTEMROOT","TEMP","TMP","PATH","WINDIR","SYSTEMDRIVE"}
    env = {k:v for k,v in os.environ.items() if k.upper() in keep}
    with tempfile.TemporaryDirectory() as folder:
        r = subprocess.run([python, "-I", "-B", "-X", "utf8", "-c", code, str(source)],
                           input=wire.encode(payload), cwd=folder, env=env,
                           stdout=subprocess.PIPE, timeout=40, check=True)
    return json.loads(r.stdout)


def observe(native, backend, key, out):
    from importlib import import_module
    sensor = import_module("benchmark.adapters."+backend+".overhead")
    if backend == "mujoco":
        rgb, K, T, public = sensor.capture(native.d.qpos.copy(), layout=key[1], seed=key[2],
                                            backend=backend, output=out / "sensor")
        joints = native.d.qpos[:16].copy()
    else:
        rgb, K, T, public = sensor.capture(native, out / "sensor")
        joints = native.station.q[:16].copy()
    if K.shape != (3,3) or not np.allclose(T[:3,:3], np.diag([1.,-1.,-1.])):
        raise ValueError("fixed top-down optical profile required")
    stamp = native.observe()
    return (ObservationSnapshot(new_snapshot_id(), stamp["sim_time_s"], "camera_link", 0,
        sensor_id="overhead", calibration_version=public["profile"],
        units={"table_z_m":"m"}, payload=dict(K=K.tolist(),world_T_camera=T.tolist(),
          table_z_m=public["table_z_m"], rgb_sha256=wire.sha(rgb.tobytes()),
          joints=joints.tolist(), joint_units=(["rad"]*6+["m"]*2)*2)), rgb)


def execute(native, backend, key, out, pin, *, baseline=False):
    core = Path(pin["core_path"]).parents[1]
    py = os.environ.get("RFB_VISION_PYTHON", str(core/".venv/Scripts/python.exe"))
    before = native.observe()
    snap, rgb = observe(native, backend, key, out)
    wire.write(out/"public.json", snap.to_dict())
    request = {k:snap.payload[k] for k in ("K","world_T_camera","table_z_m")}
    request["rgb"] = base64.b64encode(rgb.tobytes()).decode("ascii")
    started = time.monotonic()
    estimate = fixed_tool(py, VISION, core, request)
    estimate["latency_s"] = time.monotonic()-started
    wire.write(out/"perception.json", estimate)
    failure = "localize" if "reason" in estimate else None
    result = dict(before=before, sensor_profile="RGB-only", estimate=estimate,
                  dispatched=False, stop_confirmed=False, first_failure=failure)
    if not failure:
        action = dict(part=estimate["part"], zone=estimate["zone"], joints=snap.payload["joints"],
                      table_z_m=snap.payload["table_z_m"])
        ctrl = fixed_tool(os.environ["RFB_CPU_PYTHON"], MOTION,
                          Path(__file__).resolve().parents[2], action)
        if "reason" in ctrl:
            failure = "reach"
            result.update(first_failure=failure, detail=ctrl["reason"])
    if failure:
        result.update(after=native.observe(), stop_confirmed=native.stop(), passed=False)
        return result
    tape = dict(ctrl=np.array(ctrl["ctrl"]), dt=np.array(DT), case=np.array(key),
                phase=np.repeat(list(PHASES), list(PHASES.values())))
    replay_controls(tape, *key)
    if baseline:
        from .baseline import run_macro
        from .invoke import transport

        def authorize(req):
            if req.capability != "arm.pick_place" or req.arguments or result["dispatched"]:
                raise ValueError("invalid macro request")
            observed = _dispatch(native, out, tape, snap, estimate, result, req)
            return ExecutionReceipt.from_dict(observed["receipt"])

        def refresh():
            stamp = native.observe()
            readback = ObservationSnapshot(result["receipt"]["snapshot_id"], stamp["sim_time_s"],
                snap.frame_id, 1, units={"joint_rad":"rad","velocity_rad_s":"rad/s"},
                payload={k:stamp[k] for k in ("joint_rad","velocity_rad_s","steps")})
            wire.write(out/"post-action.json", readback.to_dict())
            return readback

        # Reaching this point requires motion() to have checked the full
        # schedule and drive rates, followed by replay_controls validation.
        checks = dict(joint_range=True, drive_rate=True, steps=len(tape["ctrl"]))
        loop = run_macro(snap, dict(estimate, motion_checks=checks), transport(out), authorize, refresh)
        result["loop"] = loop
        wire.write(out/"loop.json", loop)
        if not result["dispatched"]:
            stopped = native.stop()
            result.update(after=native.observe(), passed=False,
                          stop_confirmed=bool(stopped and not loop["dispatch_calls"]),
                          first_failure=loop["error"] or loop["decision"] or "model")
        return result
    return _dispatch(native, out, tape, snap, estimate, result)


def _dispatch(native, out, tape, snap, estimate, result, req=None):
    before = result["before"]
    if before != native.observe():
        raise ValueError("stale sensor snapshot")
    np.savez_compressed(out/"sensor-control.npz", **tape)
    episode, command = ((req.episode_id, req.command_id) if req is not None
                        else (new_episode_id(), new_command_id()))
    capability = req.capability if req is not None else "arm.move_sequence"
    request = ActionRequest(episode, command, capability,
        dict(snapshot_id=snap.snapshot_id, steps=len(tape["ctrl"]),
             ctrl_sha256=wire.sha(tape["ctrl"].tobytes()), target=estimate["zone"]["center_m"]),
        requested_at=snap.taken_at, frame_id="map", units={"target":"m","steps":"unitless"},
        state_version=0, resource_key="i10H", timeout_s=DT*len(tape["ctrl"]))
    ledger=ExecutionLedger(out/"commands.sqlite")
    ident=dict(episode_id=episode, command_id=command, resource_key="i10H")
    try:
        ledger.record_submitted(request, ExecutionReceipt(**ident, execution_status=ExecutionStatus.QUEUED))
        ledger.record_event(command, "request", request.to_dict())
        if not ledger.record_started(command):
            raise RuntimeError("command already started")
        try:
            raw = native.replay(tape)
        finally:
            stopped = native.stop()
        np.savez_compressed(out/"raw.npz", **raw)
        after = native.observe()
        # Task-specific contacts are classified by the post-run verifier.
        after["collision"] = None
        tail = np.abs(raw["qvel"][-5:, :16])
        stopped = bool(stopped and tail.shape == (5, 16) and np.all(tail <= .01))
        full = after["steps"]-before["steps"] == len(tape["ctrl"])
        ok = full and stopped
        receipt=ExecutionReceipt(**ident, execution_status=ExecutionStatus.COMPLETED if ok
            else ExecutionStatus.UNKNOWN, call_ok=True, failure_code=None if ok else FailureCode.EXECUTION_UNCERTAIN,
            physical_effect_verified=bool(np.ptp(raw["qpos"][:,0]) > .01), state_version=1,
            snapshot_id=new_snapshot_id(), result=dict(admitted=True, dispatched=True,
            stop_confirmed=stopped, full=full, measured=after,
            last5_peak_abs=tail.max(axis=0).tolist(), units=(["rad/s"]*6+["m/s"]*2)*2))
        if not ledger.record_finished(receipt):
            raise RuntimeError("missing terminal receipt")
        result.update(dispatched=True, after=after, stop_confirmed=ok, request=request.to_dict(),
                      receipt=ledger.get(command).receipt)
        return result
    finally:
        ledger.mark_orphans()
        ledger.close()
