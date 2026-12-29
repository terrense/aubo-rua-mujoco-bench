"""Audit a sealed D01 full-speed baseline and optionally its native Linux counterpart."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paired_isaac.clock_breakdown import analyze, stats
from paired_isaac.exchange import checksums, digest, read, require
from paired_isaac.plans import digest as object_hash, write
from paired_isaac.readiness import review, LIMITS
from tools.step_compare import compare


def breakdown(requests):
    """Separate already measured intervals. Removing time is not a simulated speedup."""
    windows = []
    for r in requests:
        phase = r["phase_ms"]
        require(r["wait_ticks"] > 0 and phase["first_due"] == 2., "expected full-speed wait")
        budget = r["wall_budget_ms"] - phase["first_due"]
        other = sum(v for k,v in phase.items() if k not in ("first_due", "step"))
        windows.append(dict(obs_seq=r["obs_seq"], available_ms=budget,
                            world_step_ms=phase["step"], other_ms=round(other,6)))
    return dict(windows=windows,
                world_step_alone_over_budget=sum(w["world_step_ms"]>w["available_ms"] for w in windows),
                other_alone_over_budget=sum(w["other_ms"]>w["available_ms"] for w in windows),
                other_ms=stats(w["other_ms"] for w in windows))


def station(root):
    # analyze refuses missing seals and rechecks the exact request clock partition.
    timing, = analyze(root)
    case = review("full", root)
    env = read(root / "environment.json")
    runtime = case["runtime"]
    requests = timing["per_request"]
    missed = [r for r in requests if r["tracking_error_ms"] > LIMITS["max_tracking_error_ms"]]
    def request(r):
        return {k:r[k] for k in ("obs_seq", "sampled_tick", "wait_ticks", "wall_ms",
                                   "wall_budget_ms", "tracking_error_ms", "phase_ms")}
    telemetry = read(next(root.glob("*.telemetry.json")))
    resistance = case["resistance"]
    return dict(
        run=root.name, host=runtime["host"], gpu=case["hardware"]["gpu"],
        device=runtime["device"], driver=runtime["driver"], stack=runtime["versions"],
        dependencies=env["dependencies"], acquisition_sha256=object_hash(env["files"]),
        pack_sha256=digest(checksums(root / "pack")), plan_sha256=case["plan_sha256"],
        seal_sha256=case["seal_sha256"], transport=case["transport"],
        status=case["status"], accepted=case["accepted"], physics_passed=case["physics_passed"],
        control_replay=case["control_replay"], steps=case["steps"], requests=len(requests),
        wait_tick_counts=case["wait_tick_counts"], tracking_error_ms=case["tracking_error_ms"],
        first_violation=request(missed[0]) if missed else None,
        over_4ms=len(missed), over_50_ticks=timing["over_50_ticks"],
        breakdown=breakdown(requests), phase_ms_per_request=timing["per_request_stats"]["phase_ms"],
        wait_step_breakdown_ms=timing["per_tick_stats"], wall_s=telemetry["wall_s"],
        peak_MiB=telemetry["peak_MiB"], initial_util_pct=telemetry["samples"][0]["util_pct"],
        pad_contact_ticks=resistance["pad_contact_ticks"], residual_torque_ticks=resistance["torque_during_pad_ticks"],
        schedule=[(r["obs_seq"],r["sampled_tick"],r["wait_ticks"]) for r in requests])


def check_pair(left, right):
    a,b = left["host"],right["host"]
    require(a["kind"]=="windows" and b["kind"]=="linux" and b["native_linux"] is True
            and b["virtualization"]=="none" and not b["container"] and not b["wsl"],
            "require Windows and native Linux")
    require(a["cpu_model"] not in ("","unknown") and
            a["cpu_model"].split()==b["cpu_model"].split() and a["python"]==b["python"],
            "unmatched CPU model or Python")
    for key in ("device","gpu","stack","dependencies","acquisition_sha256","pack_sha256","plan_sha256"):
        require(left[key]==right[key], "unmatched "+key)
    require(left["seal_sha256"]!=right["seal_sha256"], "reused acquisition")
    def masks(case):
        affinity=case["transport"]["affinity"]
        if affinity is None:
            return None
        selected, inherited=affinity["selected"], affinity["inherited"]
        require(0 < selected and selected & inherited == selected, "invalid affinity")
        return (inherited.bit_count(),selected.bit_count())
    require(masks(left)==masks(right),"unmatched CPU affinity")
    return dict(same_physical_gpu=True, same_cpu_model=True,
                matched_wait_ticks=left["schedule"]==right["schedule"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", required=True, type=Path)
    parser.add_argument("--linux", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    require(not any(args.out.resolve().is_relative_to(p.resolve())
                    for p in (args.windows,args.linux) if p), "output inside acquisition")
    windows=station(args.windows)
    require(windows["host"]["kind"]=="windows", "expected Windows baseline")
    result=dict(scope="D01 full speed, host and driver together, diagnostic only",limits=LIMITS,
                windows=windows, linux=None, comparison=None)
    if args.linux:
        linux=station(args.linux)
        pair=check_pair(windows,linux)
        diff=compare(args.windows,args.linux)
        pair["physics_arrays"]=diff["arrays"]
        pair["matched_workload"]=pair["matched_wait_ticks"] and diff["all_identical"]
        if pair["matched_workload"]:
            pair["linux_minus_windows_step_median_ms"]=(
                linux["phase_ms_per_request"]["step"]["p50"]-windows["phase_ms_per_request"]["step"]["p50"])
        result.update(linux=linux,comparison=pair)
    for case in (windows,result["linux"]):
        if case:
            del case["device"]
            print(case["run"],case["status"],case["over_4ms"],"/",case["requests"])
    write(args.out,result)


if __name__=="__main__":
    main()
