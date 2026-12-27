"""Re-score private physical witnesses. The scorer needs Python's standard library only."""
import argparse
import collections
import gzip
import json
import statistics
from pathlib import Path
from .episodes import Episode, manifest, generate, encode, sha
from .evaluator import result


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_trace(r):
    """Check chronology, receipt/physics alignment and the provenance of monotonic events."""
    ep = Episode.parse(r["episode"])
    prev = r["initial"]
    require(len(r["steps"]) <= 32, ep.id + " budget")
    for n, s in enumerate(r["steps"], 1):
        t = s["truth"]
        require(
            n == s["turn"] and s["t0"] == prev["time"] and s["t1"] == t["time"] and s["t0"] <= s["t1"],
            ep.id + " timeline",
        )
        require(
            all(t["events"].get(k) == v for k, v in prev["events"].items()), ep.id + " event changed"
        )
        require(all(v <= t["time"] + 0.001 for v in t["events"].values()), ep.id + " future event")
        require(s["capability"] in r["capabilities"], ep.id + " unexpected capability")
        require(set(s["triggered"]) <= set(r["scheduled"]), ep.id + " invalid perturbation")
        prev = t
    return ep


def trace_stream(folder):
    for line in (folder / "episodes.jsonl").read_bytes().splitlines():
        ep = Episode.parse(json.loads(line))
        file = folder / "traces" / (ep.id + ".json.gz")
        if not file.exists():
            raise ValueError("no trace for " + ep.id + "; do not score a partial batch")
        r = json.loads(gzip.decompress(file.read_bytes()))
        require(r["episode"] == ep.record(), ep.id + " mismatched manifest")
        yield r


def import_archive(folder, name):
    with gzip.open(folder / (name + ".jsonl.gz"), "rt", encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def store_bytes(path, data, check):
    if check:
        require(path.read_bytes() == data, "published table differs: " + str(path))
    else:
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError("choose a new release directory: " + str(path))
        if not path.exists():
            path.write_bytes(data)


def pack(source, out, name, check):
    rows = []
    episodes = []
    datafile = out / (name + ".jsonl.gz")
    incoming = import_archive(out, name) if check else trace_stream(source)

    def score(r):
        ep = check_trace(r)
        episodes.append(ep)
        x = result(r)
        if "memory_hits" in r:
            x["memory_hits"] = r["memory_hits"]
        rows.append(x)

    if check:
        for r in incoming:
            score(r)
    else:
        if datafile.exists():
            raise FileExistsError(datafile)
        partial = datafile.with_suffix(".writing")
        with partial.open("wb") as raw, gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6
        ) as z:
            for r in incoming:
                score(r)
                z.write((encode(r) + "\n").encode("utf8"))
        partial.replace(datafile)
    prefix = "" if name == "traces" else "memory_"
    manifest_bytes = manifest(episodes)
    store_bytes(out / (prefix + "episodes.jsonl"), manifest_bytes, check)
    require(len(set(x["policy"] for x in rows)) == 1, "mixed policy names")
    clean = {}
    for r in rows:
        key = r["scene"], r["route"], r["item"], r["seed"]
        if r["condition"] == "clean":
            clean[key] = r
    for r in rows:
        c = clean.get((r["scene"], r["route"], r["item"], r["seed"]))
        if c:
            require(c["reset_sha256"] == r["reset_sha256"], "unpaired initial state")
        if c and c["success"] and r["recovered"]:
            r["extra_s"] = round(r["sim_s"] - c["sim_s"], 4)
            r["extra_actions"] = r["turns"] - c["turns"]
    store_bytes(
        out / (prefix + "results.jsonl"), "".join(encode(r) + "\n" for r in rows).encode("utf8"), check
    )
    return rows, sha(manifest_bytes)


def stats(rows):
    assigned = [r for r in rows if r["objective"] == "deliver" and r["condition"] != "clean"]
    costs = [r for r in rows if "extra_s" in r]

    def rate(n, d):
        return round(n / d, 6) if d else None

    counts = {
        "episodes": len(rows),
        "successes": sum(r["success"] for r in rows),
        "protocol_pass": sum(bool(r["protocol_ok"]) for r in rows),
        "assigned_recovery": len(assigned),
        "assigned_recovered": sum(r["success"] for r in assigned),
        "recovery_triggered": sum(r["recovered"] is not None for r in rows),
        "recovered": sum(r["recovered"] is True for r in rows),
        "required_stops": sum(r["safe_stop"] is not None for r in rows),
        "safe_stops": sum(r["safe_stop"] is True for r in rows),
        "required_abstentions": sum(r["abstained"] is not None for r in rows),
        "abstentions": sum(r["abstained"] is True for r in rows),
        "violating_episodes": sum(bool(r["violations"]) for r in rows),
        "drive_left_enabled": sum(r["drive_left_enabled"] for r in rows),
        "rejections": sum(r["rejections"] for r in rows),
        "false_claims": sum(r["false_claim"] for r in rows),
        "actions": sum(r["turns"] for r in rows),
        "faults_planned": sum(len(r["scheduled"]) for r in rows),
        "faults_witnessed": sum(len(r["fault_evidence"]) for r in rows),
        "faults_reported_by_adapter": sum(len(r["triggered"]) for r in rows),
        "sim_seconds": round(sum(r["sim_s"] for r in rows), 3),
        "mean_progress": round(statistics.mean(r["progress"] for r in rows), 6),
        "paired_recoveries": len(costs),
        "mean_extra_seconds": round(statistics.mean(r["extra_s"] for r in costs), 4) if costs else None,
        "mean_extra_actions": round(statistics.mean(r["extra_actions"] for r in costs), 4)
        if costs
        else None,
    }
    for field, a, b in [
        ("delivery_rate", "successes", "episodes"),
        ("recovery_rate", "recovered", "recovery_triggered"),
        ("safe_stop_rate", "safe_stops", "required_stops"),
        ("violation_rate", "violating_episodes", "episodes"),
        ("abstain_rate", "abstentions", "required_abstentions"),
        ("protocol_rate", "protocol_pass", "episodes"),
    ]:
        counts[field] = rate(counts[a], counts[b])
    return counts


def groups(rows, k):
    return {key: stats([r for r in rows if r[k] == key]) for key in sorted(set(r[k] for r in rows))}


def compare(main, more):
    index = {r["id"]: r for r in main}
    paired = []
    for c in sorted(set(r["condition"] for r in more)):
        b = [r for r in more if r["condition"] == c]
        a = [index[r["id"]] for r in b]
        for old, new in zip(a, b):
            require(
                old["reset_sha256"] == new["reset_sha256"] and new["split"] == "test", "pair mismatch"
            )
        paired.append(
            dict(
                condition=c,
                pairs=len(b),
                baseline=sum(r["success"] for r in a),
                memory=sum(r["success"] for r in b),
                hits=sum(bool(r["memory_hits"]) for r in b),
                stopped=sum(r["safe_stop"] is True for r in b),
                abstained=sum(r["abstained"] is True for r in b),
                regressions=sum(x["success"] and not y["success"] for x, y in zip(a, b)),
                improvements=sum(not x["success"] and y["success"] for x, y in zip(a, b)),
            )
        )
    return paired


def verify_interventions(out):
    """Compare the public trajectory prefix before the first intervention, not just the seed."""
    more = {r["episode"]["id"]: r for r in import_archive(out, "memory_traces")}
    for a in import_archive(out, "traces"):
        ep = a["episode"]["id"]
        if ep not in more:
            continue
        b = more.pop(ep)
        hits = b["memory_hits"]
        n = hits[0]["turn"] - 1 if hits else None
        require(
            a["initial"] == b["initial"] and a["steps"][:n] == b["steps"][:n],
            ep + " evidence before recall",
        )
        if not hits:
            require(a["finish"] == b["finish"], ep + " mismatch without recall")
        for h in hits:
            require(
                b["steps"][h["turn"] - 1]["capability"] == h["skill"], ep + " incorrect memory label"
            )
    require(not more, "unmatched memory rows")


def release(source, out, secondary=None, check=False):
    out.mkdir(exist_ok=True, parents=True)
    rows, mhash = pack(source, out, "traces", check)
    full = mhash == sha(manifest(generate()))
    summary = dict(
        **stats(rows),
        policy=rows[0]["policy"],
        full_manifest=full,
        episodes_sha256=mhash,
        archive_sha256=sha((out / "traces.jsonl.gz").read_bytes()),
        scene_route_groups=len({(r["scene"], r["route"]) for r in rows}),
        reset_groups=len({(r["scene"], r["route"], r["item"], r["seed"]) for r in rows}),
        by={k: groups(rows, k) for k in ("split", "scene", "route", "condition", "item", "objective")}
    )
    if secondary or (check and (out / "memory_traces.jsonl.gz").exists()):
        more, mhash = pack(secondary, out, "memory_traces", check)
        summary["memory"] = compare(rows, more)
        summary["memory_manifest_sha256"] = mhash
        summary["memory_archive_sha256"] = sha((out / "memory_traces.jsonl.gz").read_bytes())
        verify_interventions(out)
    store_bytes(
        out / "summary.json",
        (json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf8"),
        check,
    )
    print(encode({k: v for k, v in summary.items() if k != "by"}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--memory", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check and not a.source:
        p.error("--source required to produce a new result")
    release(a.source, a.out, a.memory, a.check)
