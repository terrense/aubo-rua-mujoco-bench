"""Independent post-run verifier for the 500 Hz AUBO microphone handoff.

process_mujoco.py is verbatim benchmark/interfaces/process.py at commit
3a0ea6003c8d2487e0b31c519880aedf611036a4 (terrense/aubo-rua-mujoco-bench).
Only the adapter and consistency checks below know about PhysX names.
"""
import hashlib
from pathlib import Path
import re
import runpy
import numpy as np

if __package__:
    from . import rig
else:
    import rig

DT, SETTLE, TOTAL = .002, 90, 8293
FRAMES = SETTLE + TOTAL
CENTER = .700 + .04561981439590454 / 2
GOAL = np.array([.385, 0., CENTER])
JUDGE = Path(__file__).with_name("process_mujoco.py")
JUDGE_SHA = "a15cbde9a6845e8d6b71c782cb35de452bd7fc06e4bed958cb3ae63ae91eb972"
if hashlib.sha256(JUDGE.read_bytes()).hexdigest() != JUDGE_SHA:
    raise RuntimeError("Original shared judge changed")
shared = runpy.run_path(str(JUDGE))
Witness, ProcessJudge = shared["Witness"], shared["ProcessJudge"]


class InvalidEvidence(ValueError):
    """Missing, inconsistent or malformed evidence. Do not count as a pass."""


class Binding:
    @staticmethod
    def read(contact):
        return {"giver": contact["i10H"], "receiver": contact["i5H"]}


def require(valid, message):
    if not valid:
        raise InvalidEvidence(message)


def validate(d):
    require(all(k in d for k in ("sensor_paths","filter_paths","jaw_counts","jaw_contacts","jaw_paths","impulse_Ns")), "Missing GPU records")
    tick = d["tick"]
    require(tick.dtype.kind in "iu" and np.array_equal(tick, np.arange(1-SETTLE, TOTAL+1)),
            "Expected all 8383 ordered samples -89..8293")
    fields = {"xyz": (FRAMES,3), "quat": (FRAMES,4), "lin": (FRAMES,3),
              "ang": (FRAMES,3), "maxeff": (2,8), "limits": (2,8,6)}
    for key in ("q","v","target","rate"):
        fields[key] = (FRAMES,2,8)
    for key, shape in fields.items():
        a = d[key]
        require(a.shape == shape and a.dtype.kind == "f" and np.isfinite(a).all(),
                f"Incomplete or nonfinite {key}")
    require(np.max(np.abs(np.linalg.norm(d["quat"], axis=1)-1)) < 1e-4,
            "Nonunit quaternion")
    pairs, bits = d["pairs"], d["touch"]
    require(pairs.ndim == 1 and pairs.dtype.kind == "U" and len(set(pairs)) == len(pairs),
            "Nonunique collider pairs")
    require(bits.shape == (FRAMES,len(pairs)) and bits.dtype.kind in "biu"
            and np.all((bits == 0) | (bits == 1)), "Invalid contact bitset")
    if "impulse_Ns" in d:
        mag=d["impulse_Ns"]
        require(mag.shape==bits.shape and np.isfinite(mag).all() and np.all(mag>=0),
                "Invalid impulse array")
    if "sensor_paths" in d or "filter_paths" in d:
        sensors={"/Item"}
        filters={"/Bench/"+p for p in ("floor","cart","table_A","table_B","bin_x0","bin_x1",
                     "bin_y0","bin_y1","plate0","plate1","pillar0","pillar1")}
        for i,arm in enumerate(rig.NAMES):
            base="/World/"+arm+"/"
            links=[base+n.get("name") for n in rig._load(i)[0]]
            sensors.update(links)
            for j in ("jaw0","jaw1"):
                sensors.add(base+j)
        filters.update(sensors-{"/Item"})
        require(d["sensor_paths"].shape==(len(sensors),) and set(d["sensor_paths"])==sensors
                and d["filter_paths"].shape==(len(sensors),len(filters))
                and all(set(row)==filters for row in d["filter_paths"]),"Incomplete GPU pair coverage")
        require("impulse_Ns" in d and not np.any(d["impulse_Ns"][bits==0]),"Missing or inconsistent GPU impulses")
        paths=d["jaw_paths"]
        require(paths.shape==(4,) and set(paths)=={s for s in sensors if "/jaw" in s},"Missing GPU jaw paths")
        rows=d["jaw_contacts"]
        require(rows.ndim==2 and rows.shape[1]==13 and np.isfinite(rows).all(),"Invalid jaw witnesses")
        ix=rows[:,0].astype(int)+SETTLE-1
        require(np.all((ix>=0)&(ix<FRAMES)) and np.all(rows[:,0]==tick[ix]) and
                np.all(np.isin(rows[:,1],np.arange(4))) and np.all(rows[:,12]>=0),"Invalid contact index")
        counts=np.zeros((FRAMES,4),dtype=int)
        np.add.at(counts,(ix,rows[:,1].astype(int)),1)
        require(np.array_equal(counts,d["jaw_counts"]),"Missing contact point(s)")
        # Independently transform world-space contact points back into jaw
        # coordinates using the recorded native xyzw poses, never the command.
        xyz=rows[:,2:5]-rows[:,5:8]
        r,w=rows[:,8:11],rows[:,11:12]
        require(np.all(np.abs(np.linalg.norm(rows[:,8:12],axis=1)-1)<1e-4),"Nonunit jaw pose")
        local=xyz+2*np.cross(r,np.cross(r,xyz)-w*xyz)
        pad=(abs(local[:,0])<=.0135)&(abs(local[:,1])<=.006)&(local[:,2]>=.157)&(local[:,2]<=.180)
        for j,path in enumerate(paths):
            for suffix,selection in (("/pad",pad),("/stem",~pad)):
                key="/Item|"+path+suffix
                use=(rows[:,1]==j)&selection
                if not use.any() and key not in pairs:continue
                require(key in pairs,"Unreported jaw contact")
                col=pairs.tolist().index(key)
                reconstructed=np.bincount(ix[use],minlength=FRAMES)
                impulse=np.bincount(ix[use],weights=rows[use,12],minlength=FRAMES)
                require(np.array_equal(reconstructed>0,bits[:,col]) and np.allclose(impulse,mag[:,col]),
                        "Contact data inconsistent with recorded points")
        for pair in pairs:
            ends=pair.split("|")
            if len(ends)==2 and ends[0]=="/Item" and ends[1].rsplit("/",1)[0] in paths:
                ends[1]=ends[1].rsplit("/",1)[0]
            require(len(ends)==2 and ((ends[0] in sensors and ends[1] in filters)
                    or (ends[1] in sensors and ends[0] in filters)),"Unknown GPU contact pair")
    limits = np.array([rig.params(i) for i in range(2)])
    require(np.allclose(d["limits"], limits, rtol=1e-6, atol=1e-7),
            "Unexpected gain, joint limits or URDF metadata")
    require(np.allclose(d["maxeff"], limits[:,:,2], rtol=.0001, atol=1e-6),
            "PhysX effort caps do not match the trusted rig")


def classify(d):
    # All five shapes belong to the same payload body /Item. A finger
    # touching a table, the opposite arm, or a second payload cannot count.
    pad = np.zeros((FRAMES,2,2),bool)
    touch = np.zeros((FRAMES,2),bool)
    surfaces = np.zeros((FRAMES,3),bool)
    violations = []
    for j, pair in enumerate(d["pairs"].tolist()):
        parts = pair.split("|")
        require(len(parts) == 2 and parts[0] < parts[1], "Unordered or malformed collider pair")
        active = d["touch"][:,j].astype(bool)
        if not active.any():
            continue
        # GPU sensors identify the microphone body. The jaw patch is
        # independently classified from recorded contact positions above.
        item = [p for p in parts if (p=="/Item" if "sensor_paths" in d else re.fullmatch(r"/Item/s[0-4]",p))]
        if len(item) == 1:
            peer = parts[1] if item[0] == parts[0] else parts[0]
            match = re.fullmatch(r"/World/(i10H|i5H)/jaw([01])/(pad|stem)",peer)
            if match:
                i = rig.NAMES.index(match.group(1))
                touch[:,i] |= active
                if match.group(3) == "pad":
                    pad[:,i,int(match.group(2))] |= active
                continue
            if peer in ("/Bench/cart","/Bench/table_A","/Bench/table_B"):
                surfaces[:,("/Bench/cart","/Bench/table_A","/Bench/table_B").index(peer)] |= active
                continue
        violations.append("unexpected collision " + pair)
    if (surfaces.sum(axis=1) > 1).any():
        violations.append("multiple supports")
    if not surfaces[SETTLE-1,0] or touch[SETTLE-1].any():
        violations.append("item not free on source at reset")
    xyz = d["xyz"]
    # Loose footprint envelope for any orientation of a 154 mm rigid item.
    for i, (center,half) in enumerate(((-.455,.214),(0.,.202),(.385,.180))):
        if np.any(surfaces[:,i] & ((np.abs(xyz[:,0]-center) > half+.09)
                | (np.abs(xyz[:,1]) > .27) | (np.abs(xyz[:,2]-.7) > .09))):
            violations.append("support pose contradiction")
    if (xyz[:,2] < .64).any():
        violations.append("object dropped")
    return touch, pad.all(axis=2), surfaces, violations


def longest(mask):
    starts, ends = np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2).T
    if not len(starts):
        return dict(ticks=0, seconds=0., start_s=None, last_s=None)
    k = int(np.argmax(ends-starts))
    n = int(ends[k]-starts[k])
    return dict(ticks=n, seconds=round(n*DT,6),
                start_s=round((int(starts[k])+1)*DT,6), last_s=round(int(ends[k])*DT,6))


def actuator_stats(d, violations):
    p = d["limits"]
    v_abs = np.abs(d["v"])
    if np.any(v_abs > p[:,:,3] + 1e-4):
        violations.append("measured speed over configured limit")
    if np.any(np.abs(d["rate"]) > p[:,:,3] + 1e-4):
        violations.append("commanded speed over configured limit")
    for field in ("target", "q"):
        x = d[field]
        if np.any((x < p[:,:,4]-1e-5) | (x > p[:,:,5]+1e-5)):
            violations.append(field+" outside joint range")
    # This estimate uses post-step state. It is NOT measured joint force or
    # the implicit solver impulse. A capped drive may request more than its cap.
    estimate = np.abs((d["target"] - d["q"]) * p[:,:,0]
                      + (d["rate"] - d["v"]) * p[:,:,1])
    out = {"method": "Absolute post-step Kp*(target-q)+Kd*(rate-v), before clipping",
           "measured_efforts": None,
           "caps_checked": True,
           "peak_angular_speed_rad_s": float(v_abs[:,:,:6].max()),
           "peak_jaw_speed_m_s": float(v_abs[:,:,6:].max()),
           "peak_speed_fraction": float((v_abs / p[:,:,3]).max()),
           "rotary_demand_peak_fraction": float((estimate[:,:,:6] / p[:,:6,2]).max())}
    for i, name in enumerate(rig.NAMES):
        out[name] = {}
        for group, sl in (("rotary_Nm",slice(0,6)),("gripper_N",slice(6,8))):
            caps = d["maxeff"][i,sl]
            est = estimate[:,i,sl]
            out[name][group] = dict(
                physx_caps=caps.tolist(),
                peak_pd_request=est.max(axis=0).round(6).tolist(),
                ticks_request_at_or_above_cap=np.sum(est >= caps, axis=0).tolist(),
                peak_abs_speed=v_abs[:,i,sl].max(axis=0).astype(float).round(7).tolist())
    return out


def grade(data):
    """Accept a mapping of raw arrays. No file writes or controller dependencies."""
    try:
        d = dict(data)
        validate(d)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise InvalidEvidence(f"Malformed evidence {exc}") from exc
    touch, grip, supports, violations = classify(d)
    drive = actuator_stats(d, violations)
    airborne = ~supports.any(axis=1)
    # The shared judge stops checking for loss once the receiver's solo
    # grip is confirmed. Require uninterrupted transport up to first B
    # contact too. Subsequent bounce is subject to the final settling gate.
    reached_b = np.logical_or.accumulate(supports[SETTLE:,2])
    free = airborne[SETTLE:] & ~touch[SETTLE:].any(axis=1) & ~reached_b
    if free.any():
        violations.append(f"unsupported payload before B at tick {int(np.flatnonzero(free)[0])+1}")
    high = d["xyz"][:,2] > CENTER + .035
    speed = np.linalg.norm(d["lin"],axis=1)
    spin = np.linalg.norm(d["ang"],axis=1)
    err = np.abs(d["xyz"] - GOAL)
    quat = d["quat"].astype(float)
    quat_unit = quat / np.linalg.norm(quat,axis=1,keepdims=True)
    alignment = np.abs(quat_unit[:,0])
    # Catch gross discontinuities beyond measured endpoint speeds. Margin
    # allows contact impulses and post-step velocities that differ from the
    # step average. Bit-for-bit identity still requires the archived digest.
    motion = np.linalg.norm(np.diff(d["xyz"],axis=0),axis=1)
    turn = 2*np.arccos(np.clip(np.abs((quat_unit[1:]*quat_unit[:-1]).sum(axis=1)),0,1))
    if np.any(motion > .002 + DT*np.maximum(speed[1:],speed[:-1])):
        violations.append("unexplained payload displacement")
    if np.any(turn > np.deg2rad(2.) + DT*np.maximum(spin[1:],spin[:-1])):
        violations.append("unexplained payload rotation")
    at_goal = ((speed < .015) & (spin < .13)
               & (err < [.026,.022,.006]).all(axis=1)
               & (alignment > np.cos(np.deg2rad(1.5))))
    judge = ProcessJudge(Binding(), "direct", DT, SETTLE*DT)
    for k in range(SETTLE,FRAMES):
        source, mid, dest = supports[k]
        support = "source" if source else "intermediate" if mid else "destination" if dest else "air"
        contact = {name: (bool(touch[k,i]),bool(grip[k,i])) for i,name in enumerate(rig.NAMES)}
        judge.observe(Witness(contact, support, bool(high[k]), False, bool(at_goal[k]),
                              tuple(violations) if k == SETTLE else ()))
    result = judge.grade(fixture_ok=not violations)
    end_stable = supports[:,2] & at_goal & ~touch.any(axis=1)
    stable_ticks = int(np.argmax(~end_stable[::-1])) if not end_stable.all() else FRAMES
    result.update(
        protocol="bench/direct-018_microphone", frames=FRAMES, dt_s=DT, reset_s=SETTLE*DT,
        process_sha256=JUDGE_SHA,
        contact=dict(
            both=longest(grip.all(axis=1) & high & airborne),
            giver=longest(grip[:,0] & ~touch[:,1] & high & airborne),
            receiver=longest(grip[:,1] & ~touch[:,0] & high & airborne),
            table_A_ticks=int(supports[:,1].sum()),
            B_final_stable_s=round(stable_ticks*DT,6)),
        final=dict(xyz_m=d["xyz"][-1].tolist(), quat_wxyz=quat[-1].tolist(),
                   absolute_error_mm=(1000*err[-1]).round(5).tolist(),
                   angle_error_deg=round(float(np.rad2deg(2*np.arccos(alignment[-1]))),6),
                   speed_m_s=float(speed[-1]), spin_rad_s=float(spin[-1]),
                   table_B=bool(supports[-1,2]), fingers_clear=not touch[-1].any()),
        drive=drive)
    return result
