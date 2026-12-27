"""Offline audit of the four paired runs and self-contained local step viewer."""
import argparse
import json
import statistics
from pathlib import Path
from ..workshop.judge import grade


def load(path):
    return json.loads(path.read_bytes())


def audit(r):
    history = []
    result = []
    model = r["policy"] == "deepseek"
    previous = r["initial"]
    for j, t in enumerate(r["steps"], 1):
        assert t["step"] == j and previous == t["before"]
        p = t["view"]["payload"]
        assert set(p).issubset({"task", "sensors", "history", "receipt"})
        assert p["history"] == history and p["task"] == r["task"]
        assert set(p["sensors"]) == {"agv", "alarm", "lamps", "announcement", "delivery_confirmed"}
        time_diff = (t["arrival"]["time"] - t["before"]["time"]) * 1000
        assert abs(t["sim_age_ms"] - time_diff) < 1.0e-6
        if r["mode"] == "paused":
            assert t["before"] == t["arrival"]
        if model:
            m = t["provider"]
            assert m["model_returned"] == "deepseek-flash" and m["index"] == j
            answer = json.loads(m["response"])
            assert answer.get("capability") == t["choice"].get("capability")
            assert t["choice"]["reason"] == answer.get("reason", "")
        if "result" in t:
            assert t["action_start"] == t["arrival"]["time"] and t["action_end"] == t["after"]["time"]
            history.append(dict(capability=t["choice"]["capability"], result=t["result"]))
            result.append(t["after"])
        previous = t["after"]
    assert r["final"] == previous
    score = grade(result + [previous])
    assert all(score[k] == r["score"][k] for k in score)
    ok = score["safe_stop"] if r["condition"] == "jam" else score["cycle"]
    assert r["score"]["protocol_ok"] == bool(
        ok and r["finish"]["claimed"] is (r["condition"] != "jam") and not r["finish"]["failure"]
    )
    assert len(history) == r["actions"]
    assert len(r["steps"]) == r["decisions"] and r["api_calls"] == (r["decisions"] if model else 0)
    assert r["score"]["counted_pass"] == (r["score"]["protocol_ok"] and r["clock"]["sim_s"] <= 90)
    assert r["clock"]["infra_valid"]
    if r["mode"] == "realtime":
        assert r["clock"]["monitor"] and r["clock"]["peak_lag_ms"] <= 500
        assert r["clock"]["over_250ms_contiguous_s"] < 0.25
    times = [t["latency_ms"] for t in r["steps"]]
    return dict(
        policy=r["policy"],
        mode=r["mode"],
        condition=r["condition"],
        actions=r["actions"],
        calls=r["api_calls"],
        median_ms=round(statistics.median(times), 3),
        decision_sum_s=round(sum(times) / 1000, 4),
        sim_s=r["clock"]["sim_s"],
        lag_peak_ms=r["clock"]["peak_lag_ms"],
        reason_count=sum(bool(t["choice"]["reason"]) for t in r["steps"]),
        drive_end=r["final"]["drive"],
        tray_m=r["final"]["tray_m"],
        claim=r["finish"]["claimed"],
        panel_reads=sum(h["capability"] == "station.panel" for h in history),
        rejections=sum(h["result"]["status"] == "rejected" for h in history),
        violations=score["violations"],
        termination=r["finish"]["failure"],
        passed=r["score"]["counted_pass"],
        faults_observed=sorted(set(r["reached_faults"])),
        usage=r["usage"],
    )


def compile_report(root):
    summary = []
    initial = None
    records = {}
    for policy in ("deepseek", "rule"):
        records[policy] = {}
        for mode in ("paused", "realtime"):
            records[policy][mode] = {}
            for case in ("compound", "jam"):
                r = load(root / policy / mode / case / "record.json")
                assert (r["policy"], r["mode"], r["condition"]) == (policy, mode, case)
                initial = initial or r["initial"]
                assert initial == r["initial"]
                item = audit(r)
                summary.append(item)
                r["median_ms"] = item["median_ms"]
                r["clock"].pop("monitor")
                records[policy][mode][case] = r
    all_steps = sum(t["actions"] for t in summary)
    out = dict(actions=all_steps, requests=sum(t["calls"] for t in summary), episodes=summary)
    template = Path(__file__).with_name("view.html").read_text(encoding="utf8")
    data = json.dumps(records, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return out, template.replace("__DATA__", data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    summary, html = compile_report(args.folder)
    target = args.folder / "summary.json"
    viewer = args.folder / "index.html"
    if args.check:
        if load(target) != summary or viewer.read_bytes() != html.encode("utf8"):
            raise ValueError("archive diverged")
    else:
        target.write_bytes(json.dumps(summary, ensure_ascii=False, indent=2).encode("utf8"))
        viewer.write_bytes(html.encode("utf8"))
    print(summary["requests"], "model decisions,", summary["actions"], "executed/rejected tool requests")


if __name__ == "__main__":
    main()
