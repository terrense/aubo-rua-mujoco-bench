"""Offline audit of frozen Stage 3 category shortcuts. No execution credit."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import json

from benchmark.stage3 import bench, logistics
from benchmark.stage3.run import CODES, DEST, ids, load, pathof


def majority(targets):
    """Binary; 0=reload (C04) or left (H02). Resolve ties to 0."""
    return int(sum(targets)*2 > len(targets))


def classify(rows, field):
    folds = {}
    correct = hits = 0
    for layout in range(5):
        other = [r for r in rows if r["layout"] != layout]
        table = defaultdict(list)
        for r in other:
            table[r[field]].append(r["label"])
        fallback = majority([r["label"] for r in other])
        lookup = {key: majority(trg) for key,trg in table.items()}
        folds[layout] = dict(lookup=lookup, fallback=fallback, train=len(other))
        for r in rows:
            if r["layout"] == layout:
                pred = lookup.get(r[field],fallback)
                hits += r[field] in lookup
                correct += pred == r["label"]
                r[field+"_prediction"] = pred
    return dict(correct=correct, total=len(rows), known_keys=hits, folds=folds)


def color(m,geom):
    return "/".join(str(round(float(x),4)) for x in m.geom(geom).rgba)


def audit():
    tables = {}
    texts = {}
    for c in CODES:
        rows = []
        patterns = Counter()
        trajectories = set()
        for k in ids([c]):
            r=load(pathof(DEST,*k))
            patterns[tuple(label for t,label in r["events"])] += 1
            trajectories.add(r["trajectory_sha256"])
            if c not in ("C04","H02"):
                continue
            e=r["evidence"]
            item=r["assets"][0]
            m=(logistics if c=="C04" else bench).model(*k)
            if c=="C04":
                columns=dict(category=item,color=color(m,"render_item"),left_right="one_slot",
                             catalog_order="one_asset",appearance="one_mesh",open="constant")
                label=int(e["mass_ref_g"]>60)
                assert label==int(e["mass_g"]>60)
                measures=[e["mass_g"]/1000]
                masses=[float(m.body("payload").mass[0])]
            else:
                # No image classifier. Inspect rendered shell vs plain block metadata
                # to bound leakage from appearance, separately from color or list order.
                pos=int(next(n[-1] for n in e["workpieces"]))
                colors=[color(m,"load"+str(j)+("_shell" if j==pos else "")) for j in range(2)]
                columns=dict(category=item,color="|".join(colors),left_right="both_occupied",
                             catalog_order="one_asset",appearance=f"mesh_at_{pos}",open="constant")
                label=int(e["support_N"][0]>e["support_N"][1])
                masses=[float(m.body("load"+str(j)).mass[0]) for j in range(2)]
                measures=e["support_N"]
                assert label==int(masses[0]>masses[1])==e["true_light"]
            rows.append(dict(code=c,layout=k[1],seed=k[2],mass_kg=masses,
                             reading_kg_or_N=measures,label=label,**columns))
        texts[c]=dict(count=sum(patterns.values()),distinct_paths=len(patterns),
                      distinct_trajectory_digests=len(trajectories),
                      frequency=sorted(patterns.values(),reverse=True))
        if rows:
            for field in columns:
                tables[c+"_"+field]=classify(rows,field)
            for pred in (0,1):
                tables[c+"_always_"+str(pred)]=dict(total=len(rows),
                    correct=sum(int(r["label"]==pred) for r in rows))
            for r in rows:
                yield "row",r
    yield "summary",dict(measure="prediction_only",split="leave_one_layout_out",
        fields="category, shape identity, and color from private metadata; no visual recognition",
        binary_labels=dict(C04=["reload","retain"],H02=["left","right"]),
        classifiers=tables,texts=texts,
        same_text_tasks=[k for k,v in texts.items() if v["distinct_paths"]==1])


def main():
    run=Path("runs")/("weight-history-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    run.mkdir(parents=True,exist_ok=False)
    rows=[]
    for name,item in audit():
        if name=="row":
            rows.append(item)
        else:
            (run/"summary.json").write_text(json.dumps(item,indent=2,ensure_ascii=False),encoding="utf-8")
            print("historical only", run)
            print({k:v["correct"] for k,v in item["classifiers"].items()})
            print("same text count",len(item["same_text_tasks"]))
    with (run/"predictions.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()