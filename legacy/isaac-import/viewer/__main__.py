"""Build the self-contained Stage 3 task explorer. Run from the repository root."""
from collections import defaultdict
import json
import math
from pathlib import Path

from catalog import UPSTREAM_COMMIT, cases, objects, resolve, tasks

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load(path):
    return json.loads(path.read_bytes())


def layout_results(folder, layout, codes):
    """One first-seed sample per task. Reject blended, graded or incomplete summaries."""
    source = folder / "summary.json"
    if not source.exists():
        return {}
    sample = load(source)
    if (sample["kind"] != "paired_reset" or sample["task_grade"] is not None
            or sample["duration_s"] != 0.5 or sample["starts"] != len(codes)):
        raise ValueError(f"L{layout} 静置记录类型、时长或样本量不符")
    backend = folder / "backend.json"
    if backend.exists() and load(backend)["contact"] != "passive":
        raise ValueError(f"L{layout} 接触模型不符")
    rows = defaultdict(dict)
    for entry in sample["measurements"]:
        key, name = entry["case_id"], entry["body"]
        if not name or name in rows[key]:
            raise ValueError(f"重复或空刚体 {key} {name}")
        fields = ["initial_mm", "peak_mm", "peak_deg", "end_mm", "end_mm_s"]
        data = {field: entry[field] for field in fields}
        if not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in data.values()):
            raise ValueError(f"无效测量 {key} {name}")
        if max(data["initial_mm"], data["end_mm"]) > data["peak_mm"]:
            raise ValueError(f"位移峰值不符 {key} {name}")
        rows[key][name] = data
    expected = {f"{code}/L{layout}-{1000+10*layout}" for code in codes}
    if set(rows) != expected:
        raise ValueError(f"L{layout} 工单或初态不匹配")
    result = {k: sorted((dict(body=name, **values) for name, values in rows[k].items()),
                        key=lambda r: (-r["peak_mm"], r["body"])) for k in sorted(rows)}
    if max(records[0]["peak_mm"] for records in result.values()) != sample["worst_mm"]:
        raise ValueError(f"L{layout} 峰值汇总不符")
    return result


def page_data():
    specs = tasks()
    labels = load(ROOT / "vendor/stage3/benchmark/factory/assets/catalog.json")
    names = {x["id"]: x["label"] for x in labels}
    inventory = objects()
    if len(names) != len(labels) or set(names) != {o["id"] for o in inventory}:
        raise ValueError("物体中文名与固定目录不匹配")
    parts = {o["id"]: dict(label=names[o["id"]], scale=o["scale"],
                           dimensions=o["dimensions_mm"], mass=o["mass_g"]) for o in inventory}
    starts = {}
    for item in cases():
        source = resolve(item["code"], item["layout"], item["seed"])
        starts[item["case_id"]] = {k: source[k] for k in ("assets", "initial", "t0")}
    samples = {}
    for layout in range(5):
        folder = ROOT / "evidence/resets" / f"L{layout}"
        samples.update(layout_results(folder, layout, [t["code"] for t in specs]))
    for demo in ("handoff", "workshop"):
        for filename in ("wide.mp4", "frame.png"):
            path = ROOT / "examples" / demo / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"请补全历史样板 {demo}/{filename}")
    return dict(revision=UPSTREAM_COMMIT, tasks=specs, parts=parts, starts=starts, samples=samples)


def main():
    data = page_data()
    template = (HERE / "template.html").read_text(encoding="utf-8")
    if template.count("{{SNAPSHOT}}") != 1:
        raise ValueError("模板数据占位符异常")
    blob = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = template.replace("{{SNAPSHOT}}", blob.replace("<", "\\u003c"))
    (HERE / "index.html").write_bytes(html.encode("utf-8"))
    print(f"viewer/index.html | tasks {len(data['tasks'])} | source starts {len(data['starts'])}"
          f" | measured resets {len(data['samples'])} | no task grades")


if __name__ == "__main__":
    main()
