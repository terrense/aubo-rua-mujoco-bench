"""Audit the local traces and build an offline comparison viewer. Never calls the provider."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from .run import CONDITIONS, RATES, NAMES, CASES, judge, dump

LABELS = dict(zip(NAMES, ("麦克风", "锤子", "遥控器", "牛奶盒", "水瓶")))


def load(path):
    return json.loads(path.read_bytes())


def audit(folder):
    d = load(folder / "record.json")
    s = judge(d["evidence"], d["condition"], d["finish"], d["clock"],
              provider_error=d.get("provider_error", False))
    if d["score"] != s or not d["evidence"] or d["evidence"][-1] != d["final"]:
        raise ValueError(f"score/evidence mismatch {folder}")
    steps = d["steps"]
    if len(steps) != d["decisions"] or len(steps) > 32:
        raise ValueError("length")
    hist = []
    for step in steps:
        p = step["view"]["payload"]
        if set(p) != ({"task", "history", "sensors"} | ({"receipt"} if hist else set())) or p["history"] != hist:
            raise ValueError("invalid public history")
        if hist and (p["receipt"]["execution_status"] != hist[-1]["result"]["status"]
                     or p["receipt"]["physical_effect_verified"] != steps[len(hist)-1]["verified"]):
            raise ValueError("receipt mismatch")
        if set(p["sensors"]) != {"agv", "lamps", "alarm", "announcement", "delivery_confirmed"}:
            raise ValueError("invalid public sensor keys")
        if d["policy"] == "deepseek":
            raw = json.loads(step["provider"]["response"])
            for field in ("capability", "finish", "claimed_success"):
                if raw.get(field) != step["choice"].get(field):
                    raise ValueError("unconfirmed model choice")
            if raw.get("arguments", {}) != step["choice"].get("arguments", {}):
                raise ValueError("unconfirmed arguments")
        if "result" in step:
            hist.append(dict(capability=step["choice"]["capability"], result=step["result"]))
        age = 1000 * (step["arrival"]["time"] - step["before"]["time"])
        if abs(age - step["sim_age_ms"]) > .01:
            raise ValueError("age")
    if len(hist) != d["actions"] or (d["policy"] == "deepseek" and d["api_calls"] != len(steps)):
        raise ValueError("incomplete action transcript")
    with np.load(folder / "motion.npz", allow_pickle=False) as f:
        if (not np.allclose(np.diff(f["time"]), .02) or f["qpos"].shape != (len(f["time"]), 31)
                or abs(d["final"]["time"] - f["time"][-1]) > .0201
                or any(not np.isfinite(f[k]).all() for k in f.files)):
            raise ValueError(f"incomplete physics {folder}")
    return d


def compact(d):
    fields = ("policy", "condition", "initial", "final", "steps", "finish", "score", "api_calls", "system")
    return {**{k: d.get(k) for k in fields}, "clock": {k: d["clock"][k] for k in ("wall_s", "sim_s")}}


def build(root):
    qual = []
    for obj in NAMES:
        q = {c: audit(root / "qualification" / obj / "rule" / "offline" / c) for c in CASES}
        g = q["compound"]["grasp_log"]
        qual.append(dict(item=q["compound"]["item"], label=LABELS[obj], widths=[s["width_mm"] for s in g],
                         cycle=sum(d["score"]["cycle"] for d in q.values()), safe=int(q["jam"]["score"]["safe_stop"]),
                         details={k: x["score"]["counted_pass"] for k, x in q.items()}))
    facts, runs, replay = [], {}, []
    for m in RATES:
        files = [root / f"replay-{m}.json", root / "replay-all.json"]
        mode_file = max((file for file in files if file.exists()), key=lambda f: f.stat().st_mtime_ns)
        replay.extend(x for x in load(mode_file) if x["mode"] == m)
        for c in CONDITIONS:
            for p in ("rule", "deepseek"):
                r = audit(root / "runs" / p / m / c)
                if (r["policy"], r["mode"], r["condition"], r["seed"], r["item"]) != (p, m, c, 11, "018_microphone"):
                    raise ValueError("incorrect run label")
                runs[f"{p}-{m}-{c}"] = compact(r)
                if p == "rule":
                    ref = r
                elif any(r[k] != ref[k] for k in ("task", "initial", "capabilities")):
                    raise ValueError("unmatched pair")
                if m == "realtime" and p == "deepseek":
                    folder = root / "counterfactual" / m / c / "early"
                    if (folder / "record.json").exists():
                        runs[f"counterfactual-{m}-{c}"] = compact(audit(folder))
                s, ck = r["score"], r["clock"]
                facts.append(dict(policy=p, mode=m, case=c, seed=r["seed"], passed=s["counted_pass"],
                                  delivery=s["delivery"], cycle=s["cycle"], safe_stop=s["safe_stop"],
                                  points=s["score"], AT=s["at_score"], failure=s["failure_class"],
                                  reached="+".join(r["reached_faults"]), final_drive=r["final"]["drive"],
                                  decisions=len(r["steps"]), calls=r["api_calls"], model=" ".join(r["model"]),
                                  sim_s=ck["sim_s"], wall_s=ck["wall_s"], peak_lag_ms=ck["peak_lag_ms"],
                                  median_decision_ms=median(t["latency_ms"] for t in r["steps"]), **r["usage"]))
    diagnostics = []
    for folder in sorted((root / "diagnostics").rglob("record.json")):
        d = audit(folder.parent)
        diagnostics.append(dict(folder=folder.relative_to(root).as_posix(), passed=d["score"]["counted_pass"],
                                sim_s=d["clock"]["sim_s"], peak_lag_ms=d["clock"]["peak_lag_ms"],
                                tray_after_stop_m=d["steps"][18]["after"]["tray_m"]))
        if "isolated/poll-1ms/" in folder.as_posix():
            runs["diagnostic-realtime-compound"] = compact(d)
    forks = [a for a in replay if a["variant"] != "replay"]
    repeats = [a for a in replay if a["variant"] == "replay"]
    if len(repeats) != 16 or any(t["passed"] != t["original_pass"] for t in repeats):
        raise ValueError("missing replays")
    with (root / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(facts[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(facts)
    dump(root / "summary.json", dict(comparison=facts, qualification=qual, replays=repeats, diagnostic_forks=forks, polling=diagnostics))
    raw = json.dumps(dict(runs=runs, qual=qual, forks=forks), ensure_ascii=False, allow_nan=False,
                     separators=(",", ":")).replace("<", r"\u003c")
    html = Path(__file__).with_name("view.html").read_text(encoding="utf8")
    html = html.replace("253 次模型调用", f"{sum(x['calls'] for x in facts)} 次模型调用")
    if any(f"counterfactual-realtime-{c}" not in runs for c in CONDITIONS):
        html = html.replace('<option value="counterfactual">实时反事实 · 规则接管</option>', '')
    if "diagnostic-realtime-compound" not in runs:
        html = html.replace('<option value="diagnostic">实时诊断 · 规则 1 ms 轮询</option>', '')
    (root / "index.html").write_text(html.replace("@@DATA@@", raw), encoding="utf8")
    print(len(facts), "runs", sum(x["calls"] for x in facts), "API calls",
          len(repeats), "exact replays", len(forks), "interventions", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--check-films", action="store_true")
    a = p.parse_args()
    build(a.root)
    if a.check_films:
        videos = [f"{who}-{mode}-{case}.mp4" for who in ("rule", "deepseek", "pair")
                  for mode in RATES for case in CONDITIONS]
        videos.extend(f"counterfactual-realtime-{case}.mp4" for case in CONDITIONS)
        diagnostic = "diagnostic-1ms-realtime-compound.mp4"
        if (a.root / "videos" / diagnostic).is_file():
            videos.append(diagnostic)
        sums = {x: hashlib.sha256((a.root / "videos" / x).read_bytes()).hexdigest() for x in videos}
        dump(a.root / "films.sha256.json", sums)
        print(len(sums), "films")


if __name__ == "__main__":
    main()
