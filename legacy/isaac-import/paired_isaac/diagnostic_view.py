"""One offline evidence viewer. Render only measured, separate populations."""
import argparse
from pathlib import Path
from .plans import ROOT, canonical, read


def render(resets, gate, join):
    rows=resets["rows"]
    cases=gate["cases"]
    if not (len(rows)==35 and resets["steps"]==250 and resets["sample_period_ms"]==2 and
            resets["task_grade"] is None and gate["limits"]["max_tracking_error_ms"]==4):
        raise ValueError("incompatible experiment")
    data=dict(resets=rows,clock=cases,pairs=join["counts"])
    for k in ("full","eighth","quarter"):
        if not cases[k]["per_request"] or len(cases[k]["per_request"])!=cases[k]["tracking_error_ms"]["n"]:
            raise ValueError("incomplete single-station request stream")
    page=Path(__file__).with_name("diagnostic-view.html").read_text("utf-8-sig")
    return page.replace("__MEASUREMENTS__",canonical(data).decode().replace("<",r"\u003c"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reset",type=Path,default=ROOT/"reports/paired/reset-onset.json")
    p.add_argument("--gate",type=Path,required=True)
    p.add_argument("--join",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    html=render(read(a.reset),read(a.gate),read(a.join))
    with a.out.open("xb") as target:
        target.write(html.encode("utf8"))


if __name__=="__main__":
    main()
