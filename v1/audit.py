"""Independently check archived runs. No simulation or model download is required.

python audit.py RUN_DIRECTORY [--id EPISODE_ID] [--save]
Only --save writes a file (RUN_DIRECTORY/audit.json). Without it the run is read-only.
NPZ samples are at 100 Hz. The two grip channels mean *both* fingers touch.
No unsampled 500 Hz contact or force can be reconstructed from these archives.
"""
import sys
sys.dont_write_bytecode = True
import argparse
from itertools import groupby
import json
from pathlib import Path
import numpy as np

if __package__:
    from .rua import Expert
else:
    from rua import Expert


HZ = 100
GOAL = np.array([.385, 0.])
PUBLIC = {
    "observe": {"estimated_xyz_m", "grasp_xyz_m"},
    "pick": {"command_gap_mm"},
    "verify_grasp": {"held"},
    "verify_delivery": {"success"},
    "finish": {"outcome"},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def local(root, path):
    path = (root / path).resolve()
    path.relative_to(root)
    return path


def held_interval(mask, count):
    """Find consecutive samples directly, without consulting simulator stage flags."""
    delta = np.diff(np.r_[0, mask.astype(int), 0])
    begin, end = np.flatnonzero(delta == 1), np.flatnonzero(delta == -1)
    lengths = end - begin
    valid = np.flatnonzero(lengths >= count)
    require(len(valid), f"no consecutive run of {count} qualifying samples")
    return int(begin[valid[0]] + count - 1), int(max(lengths))


def physical(row, data):
    t, q, v, u, f, initial = (data[k] for k in ("time", "qpos", "qvel", "ctrl", "flags", "initial"))
    n = len(t)
    require(n >= 50 and t.shape == (n,) and q.shape == (n, 23) and v.shape == (n, 22)
            and u.shape == (n, 16) and f.shape == (n, 4) and initial.shape == (23,), "NPZ shapes")
    require(all(np.isfinite(a).all() for a in (t, q, u, v, initial, f)), "nonfinite NPZ")
    require(np.allclose(t, np.arange(1, n+1)/HZ, atol=1e-7, rtol=0), "100 Hz timestamps")
    require(-1e-7 <= row["sim_s"]-t[-1] < .0100001, "trajectory truncated")
    require(np.array_equal(np.round(q[17], 5), initial), "settled 0.18 s snapshot")
    require(np.isin(f[:, :2], [0, 1]).all(), "invalid grip flags")
    a, b, s = f[:, 0].astype(bool), f[:, 1].astype(bool), f[:, 2]
    direct = row["route"] == "direct"
    x, y, z = q[:, -7:-4].T
    z0 = q[17, -5]
    require(abs(x[17]+.455)<.001 and abs(y[17])<.001 and s[17]==1, "source outside cart")
    supports = [int(k) for k, _ in groupby(s[17:][s[17:] != 0])]
    require(supports == ([1, 3] if direct else [1, 2, 3]), f"support sequence {supports}")
    require(np.all(z[17:] > .64), "object below workspace")
    require(not np.any((s == 0) & (z > z0+.01) & ~(a | b)), "unsupported object in flight")
    if not direct:
        require(not np.any(a & b), "relay has a simultaneous grip")
    speed = np.linalg.norm(v[:, -6:-3], axis=1)
    spin = np.linalg.norm(v[:, -3:], axis=1)
    quiet = (speed < .015) & (spin < .13)
    lifted = (s == 0) & (z > z0+.035)
    at_a = (s == 2) & ~a & ~b & quiet & (abs(x)<.034) & (abs(y)<.024)
    at_b = ((s == 3) & ~a & ~b & quiet & (abs(x-GOAL[0])<.026)
            & (abs(y)<.022) & (abs(z-z0)<.006) & (abs(q[:, -4])>.98))
    checks = [
        ("giver", lifted & a & ~b, 10),
        ("both", lifted & a & b, 8) if direct else ("on_A", at_a, 24),
        ("receiver", lifted & ~a & b, 10),
        ("placed", at_b, 50),
    ]
    times, spans = {}, {}
    for name, mask, samples in checks:
        idx, longest = held_interval(mask, samples)
        times[name] = round(float(t[idx]), 3)
        spans[name] = longest/HZ
    require(all(np.diff(list(times.values())) > 0), "wrong order of physical events")
    require(set(times) == set(row["events"]), "unexpected result event keys")
    # A 100 Hz sample may skip a brief contact at the edge of a dwell period.
    residual = max(abs(time-row["events"][key]) for key, time in times.items())
    require(residual <= .030001, "saved event times differ from sampled contacts by over 30 ms")
    expected_stage = sum(t >= instant - 1e-7 for instant in row["events"].values())
    require(np.array_equal(f[:,3], expected_stage), "NPZ stages disagree with event timestamps")
    require(at_b[-50:].all() and (q[-50:, [6,7,14,15]] > .05).all(), "last 0.50 s not stably released")
    require(np.allclose(row["final_xyz_m"], q[-1, -7:-4], atol=.00002, rtol=0), "final XYZ mismatch")
    return dict(samples=n, observed_event_s=times, longest_hold_s=spans,
                max_event_residual_ms=round(1000*residual, 2),
                final_xy_mm=round(float(np.linalg.norm(q[-1,-7:-5]-GOAL)*1000), 6),
                last_half_s_max_speed_mm_s=round(float(max(speed[-50:])*1000), 6))


def decisions(row, log, data):
    """Reproduce decisions from observations alone and cross-check receipts with NPZ."""
    direct, fault = row["route"] == "direct", row["condition"] == "fault"
    expert = Expert(row["route"], row["object_id"])
    t, q, flags = data["time"], data["qpos"], data["flags"]
    previous, end, observations, verifications, retreats = None, .18, [], [], []
    instruction = "从小车料筐取出" + row["label"] + ("，在空中直接交接" if direct else "，经桌面 A 放下再抓取") + "，放稳到桌面 B。"
    require(len(log) == row["steps"] and len(log) > 0, "wrong number of decisions")
    for i, e in enumerate(log):
        obs, act, result, proof = (e[k] for k in ("observation", "action", "result", "evidence"))
        skill, arm = act["skill"], act["arm"]
        require(e["step"] == i+1 and e["t0"] == end and e["t1"]>=end, "broken decision timeline")
        end = e["t1"]
        require(obs == {"last_result":previous,"instruction":instruction}, f"nonpublic input or stale receipt at {i+1}")
        require(expert.decide(obs) == act, f"expert decision mismatch at {i+1}")
        require(set(result) == {"status","skill","arm"} | PUBLIC.get(skill,set()), "unexpected public receipt fields")
        require(result["status"]=="completed" and result["skill"]==skill and result["arm"]==arm,
                f"failed or mismatched command at {i+1}")
        previous = result
        j = int(np.searchsorted(t, end+1e-7)-1)
        require(0 <= j < len(t) and end-t[j]<.0100001, "step outside NPZ")
        require(not proof["errors"], f"error in step {i+1}")
        require(np.allclose(proof["xyz_m"], q[j,-7:-4], atol=2e-5, rtol=0), f"step {i+1} pose mismatch")
        require(np.allclose(proof["jaw_m"], q[j,[6,7,14,15]], atol=5e-5, rtol=0), "finger position mismatch")
        require(proof["events"] == {k:v for k,v in row["events"].items() if v<=end}, "event history mismatch")
        require(proof["two_fingers"] == flags[j,:2].astype(bool).tolist(), "finger evidence mismatch")
        require(proof["surface"] == ["air","cart","table_A","table_B","floor"][int(flags[j,2])], "surface mismatch")
        if skill == "verify_grasp":
            col = 0 if arm == "i10H" else 1
            grip = flags[j-9:j+1,col]
            require(len(grip)==10 and np.all(grip==int(result["held"])), "grasp check disagrees with sampled contacts")
            if col == 1:
                verifications.append((i,j,result["held"]))
        elif skill == "observe" and arm == "i5H":
            observations.append((i,j,np.array(result["estimated_xyz_m"])-q[j,-7:-4]))
        elif skill == "retreat":
            retreats.append((i,j))
        require(skill != "finish" or i==len(log)-1, "premature finish")
    require(end==row["sim_s"] and not row["errors"], "invalid summary")
    require(log[-1]["action"]["skill"]=="finish" and expert.outcome=="success"
            and previous["outcome"]=="success" and row["success"] is True, "unverified final decision")
    require(row["recovered"] is fault, "recovered label mismatch")
    require(len(observations)==len(verifications)==1+int(fault), "unexpected number of i5H attempts")
    require([x[2] for x in verifications] == ([False,True] if fault else [True]), "wrong grasp outcomes")
    require(len(retreats)==int(fault), "unexpected retreats")
    require(np.max(np.abs(observations[-1][2]))<=.00053, "unresolved observation error")
    if fault:
        i, j, _ = verifications[0]
        k, jp = retreats[0]
        require(k==i+1 and observations[1][0]==k+1 and verifications[1][0]==k+3, "recovery out of sequence")
        require([e["action"]["skill"] for e in log[i-2:i+5]] ==
                ["observe","pick","verify_grasp","retreat","observe","pick","verify_grasp"], "miss/retreat/retry sequence")
        require(abs(observations[0][2][1]+.117)<=.00053, "wrong fault offset")
        require((q[jp,14:16]>.05).all() and (q[j,14:16]<.05).all(), "failed pick did not reopen")
        require(np.linalg.norm(q[jp,8:14]-q[j,8:14])>.01, "retreat did not move i5H")
        seg = flags[j:observations[1][1]+1]
        require(np.all(seg[:,1]==0), "receiver retained grip during miss")
        require(np.all((seg[:,0]==1)&(seg[:,2]==0)) if direct else np.all((seg[:,0]==0)&(seg[:,2]==2)),
                "giver or intermediate table failed to support object during recovery")
    return dict(replayed_decisions=len(log), receiver_grasp_checks=[x[2] for x in verifications],
                measured_y_error_mm=[round(float(x[2][1])*1000,3) for x in observations]), observations[0][1]


def audit(root, selected=None):
    root = Path(root).resolve()
    rows = json.loads((root/"results.json").read_text(encoding="utf-8-sig"))
    if selected is not None:
        rows = [r for r in rows if r["id"]==selected]
    require(rows, "no matching episodes")
    summary, starts, initial, seen = [], {}, {}, set()
    for row in rows:
        key = row["object_id"], row["route"]
        eid = row["id"]
        try:
            require(key[1] in ("direct","relay") and row["condition"] in ("clean","fault"), "bad case")
            require(eid=="__".join((*key,row["condition"])) and eid not in seen, "ID mismatch or duplicate")
            seen.add(eid)
            log = [json.loads(x) for x in local(root,row["log"]).read_text(encoding="utf-8-sig").splitlines() if x.strip()]
            with np.load(local(root, "motion/"+eid+".npz"), allow_pickle=False) as f:
                data = {k: f[k] for k in ("time","qpos","qvel","ctrl","flags","initial")}
            evidence = physical(row,data)
            decision, idx = decisions(row,log,data)
            # Compare unrounded sampled position, velocity and controls, not only initial metadata.
            prefix = np.column_stack([data[k][:idx+1] for k in ("qpos","qvel","ctrl","flags")])
            init = initial.setdefault(key[0], prefix[:18].copy())
            require(np.array_equal(init,prefix[:18]),"different settled initial state for same object")
            pair = starts.setdefault(key,{})
            if pair:
                require(np.array_equal(next(iter(pair.values())),prefix), "paired trajectories differ before fault")
            pair[row["condition"]] = prefix
            summary.append(dict(id=eid, **evidence, **decision))
        except Exception as exc:
            raise ValueError(f"{eid}: {exc}") from exc
    errors = [r["final_xy_mm"] for r in summary]
    return dict(passed=True, episodes=len(rows), objects=len(initial),
                clean_fault_pairs=sum(len(p)==2 for p in starts.values()),
                verified_recoveries=sum(r["receiver_grasp_checks"]==[False,True] for r in summary),
                replayed_decisions=sum(r["replayed_decisions"] for r in summary),
                sampled_frames=sum(r["samples"] for r in summary), sample_hz=HZ,
                mean_final_xy_mm=round(float(np.mean(errors)),6), max_final_xy_mm=max(errors),
                scope="100 Hz archived two-finger flags, support and kinematics. No simulator rerun or contact-force inference.",
                records=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--id",help="Inspect just one episode; pairing requires both episodes.")
    parser.add_argument("--save",action="store_true",help="Write audit.json to the run directory.")
    args = parser.parse_args()
    report = audit(args.run,args.id)
    if args.save:
        (args.run/"audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in report.items() if k!="records"},indent=2))


if __name__ == "__main__":
    main()
