"""Render the paired A01 study from its two public CSV files, without Kit."""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs" / "paired-results"
TARGET = ROOT / "a01-engines.svg"
RUNS = ("oracle", "oracle-retest", "lift")
ENGINES = ("mujoco", "isaac")
SEEDS = range(1010, 1040)


def load():
    cells = {}
    for name in ("a01-engines.csv", "a01-lift.csv"):
        with (ROOT / name).open(encoding="utf8", newline="") as stream:
            for row in csv.DictReader(stream):
                key = row.get("run", "lift"), row.get("engine") or row["backend"], int(row["seed"])
                if key in cells or row["passed"] not in ("True", "False"):
                    raise ValueError(f"bad outcome or duplicate {key}")
                cells[key] = row["passed"] == "True"
    expected = {(run, engine, seed) for run in RUNS for engine in ENGINES for seed in SEEDS}
    if set(cells) != expected:
        raise ValueError("incomplete or unexpected cohort")
    return [[cells[run, engine, seed] for seed in SEEDS] for run in RUNS for engine in ENGINES]


def render(matrix):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="476" '
        'viewBox="0 0 1240 476" role="img" aria-labelledby="title desc">',
        '<title id="title">A01 paired grasp and placement, 30 initial states</title>',
        '<desc id="desc">MuJoCo and Isaac Sim passes by iteration: '
        + ", ".join(f"{sum(a)} and {sum(b)}" for a, b in zip(matrix[::2], matrix[1::2]))
        + ' out of 30.</desc>',
        '<rect width="1240" height="476" fill="#101c2c" rx="15"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def text(x, y, label, font=17, color="#eaf2fa", weight=400, align="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{font}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{align}">{label}</text>')

    def left(n):
        return 204 + 30*n + 16*(n//10)

    text(30, 40, "A01    /    Pick and place", 25, weight=700)
    text(1210, 38, "ORACLE    ·    30 PAIRED STARTS    ·    2 ms / STEP", 15, "#9ab3cc", 600, "end")
    for k in range(3):
        text(left(10*k)+147, 80, f"LAYOUT 0{k+1}", 14, "#a1bbd0", 600, "middle")
    for i, seed in enumerate(SEEDS):
        text(left(i)+13, 107, str(seed)[2:], 14, "#c4d1df", 400, "middle")
    text(30, 107, "SEED   10xx", 14, "#a1bbd0", 600)
    for i, row in enumerate(matrix):
        y = 122 + i*39 + 27*(i//2)
        if i and i % 2 == 0:
            svg.append(f'<path d="M30 {y-20}H1210" stroke="#466076"/>')
        text(30, y+21, ("MuJoCo", "Isaac Sim")[i % 2], 18, weight=600)
        text(1210, y+21, f"{sum(row)} / 30", 18, weight=600, align="end")
        for j, passed in enumerate(row):
            color = "#43c6ad" if passed else "#ff9978"
            svg.append(f'<rect x="{left(j)}" y="{y}" width="26" height="29" rx="4" fill="{color}"/>')
            if not passed:
                text(left(j)+13, y+21, "×", 21, "#331e21", 700, "middle")
    for x, label in [(30, "TOP   First run"), (221, "MIDDLE   Grasp correction"), (490, "BOTTOM   Lift correction")]:
        text(x, 446, label, 16, "#c4d1df")
    text(874, 446, "■   Pass", 17, "#43c6ad", 600)
    text(985, 446, "×   Failed physical check", 17, "#ff9978", 600)
    return ("\n".join(svg + ["</g></svg>"]) + "\n").encode("utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the published plot differs")
    chart = render(load())
    if parser.parse_args().check:
        if TARGET.read_bytes() != chart:
            raise SystemExit("stale A01 plot")
    else:
        TARGET.write_bytes(chart)
