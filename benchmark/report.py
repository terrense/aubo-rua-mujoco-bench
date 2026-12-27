"""Build an offline HTML explorer from an already evaluated release.

Run python -m benchmark.report benchmark_release/v1. A demo-only directory
containing cases/*.json is also valid. No policy, simulator, model service,
or browser server is needed to open the resulting index.html.
"""
import argparse
import base64
import json
from pathlib import Path
from urllib.parse import urlsplit


TEMPLATES = Path(__file__).with_name("report_assets")
ITEMS = Path(__file__).resolve().parents[1] / "v1" / "assets" / "items.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def example(path):
    case = read(path)
    if not case.get("steps"):
        raise ValueError(f"No recorded step in {path.name}")
    # The player only consumes relative filesystem paths, never external URLs.
    video = str(case.get("video") or "").replace("\\", "/")
    if video:
        parts = urlsplit(video)
        if parts.scheme or parts.netloc or video.startswith("/"):
            raise ValueError(f"Expected a relative movie path in {path.name}")
    case["video"] = video
    poster = path.with_suffix(".jpg")
    if poster.exists():
        case["poster"] = "data:image/jpeg;base64," + base64.b64encode(poster.read_bytes()).decode(
            "ascii"
        )
    return case


def build(root):
    root = Path(root).resolve()
    cases = [example(p) for p in sorted((root / "cases").glob("*.json"))]
    summary_file, scores_file = root / "summary.json", root / "results.jsonl"
    if cases and not summary_file.exists() and not scores_file.exists():
        summary, rows = {}, []
    else:
        summary = read(summary_file)
        with scores_file.open(encoding="utf-8-sig") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    if summary.get("episodes", len(rows)) != len(rows):
        raise ValueError("summary.json and results.jsonl disagree on episode count")
    if summary.get("successes", sum(r["success"] for r in rows)) != sum(r["success"] for r in rows):
        raise ValueError("summary.json and results.jsonl disagree on delivery count")
    if not rows and not cases:
        raise ValueError("Nothing to report")
    cases.sort(key=lambda c: {"rua_replay": 0, "reference": 1}.get(c["id"], 2))
    names = {}
    for item in read(ITEMS):
        names[item["object_id"]] = names[item["object_id"].split("_")[0]] = item["label"]
    data = json.dumps(
        dict(rows=rows, cases=cases, names=names, summary=summary),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    html = (TEMPLATES / "page.html").read_text(encoding="utf-8")
    for name in ("style.css", "explore.js"):
        html = html.replace("{{" + name + "}}", (TEMPLATES / name).read_text(encoding="utf-8"))
    dest = root / "index.html"
    dest.write_text(html.replace("{{data}}", data.replace("<", r"\u003c")), encoding="utf-8")
    print(f"Offline report: {len(cases)} traces, {len(rows)} scored episodes. {dest}")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("benchmark_release/v1"))
    build(parser.parse_args().root)
