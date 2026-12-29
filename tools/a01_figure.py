"""Rebuild the A01 paired-start vector figure from the pinned engine records."""
import argparse
from html import escape

from a01_analysis import ENGINES, LAYOUTS, PINS, ROOT, RUNS, read_records, require

OUT = ROOT / "a01-paired.svg"
# Each class also carries a text or shape code for grayscale printing.
KEY = {
    (True, True): ("#c7e9e1", "#155e56", "Both pass", "+"),
    (True, False): ("#1b5585", "#ffffff", "MuJoCo only", "M"),
    (False, True): ("#fed58e", "#694014", "Isaac Sim only", "I"),
    (False, False): ("#783754", "#ffffff", "Both fail", "×"),
}


def svg(rows):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1230 418" width="1230" height="418"'
             ' role="img" aria-labelledby="title desc">',
             '<title id="title">A01 paired outcomes by starting state</title>',
             '<desc id="desc">Plus denotes two passes, M or I one pass, and a cross two failures. '
             'Each column follows the same start across three controller revisions.</desc>',
             '<rect width="1230" height="418" fill="white"/>',
             '<g font-family="Arial, Helvetica, sans-serif" fill="#162d44">']

    def text(x, y, label, size=16, anchor="start", bold=False, color="#162d44"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" '
                     f'text-anchor="{anchor}" fill="{color}">{escape(str(label))}</text>')

    def cell(x, y, pair, size, title):
        fill, ink, _, code = KEY[pair]
        parts.append(f'<g><title>{escape(title)}</title><rect x="{x-size//2}" y="{y-size//2}" '
                     f'width="{size}" height="{size}" rx="3" fill="{fill}"/>')
        text(x, y+6, code, 19, "middle", True, ink)
        parts.append('</g>')

    text(20, 36, "A01    /    Paired grasp and placement", 26, bold=True)
    text(1210, 35, "ORACLE CALIBRATION     /     30 REUSED STARTS", 16, "end", True, "#476376")
    parts.append('<path stroke="#b8c9d1" d="M20 57H1210 M20 298H1210"/>')
    text(20, 102, "Controller", 17, bold=True)
    text(1155, 102, "Both pass", 17, "middle", True)
    xs = {}
    for group, seeds in LAYOUTS.items():
        x0 = 192 + 305*(group-1)
        text(x0+130, 91, f"Layout {group}", 18, "middle", True)
        for offset, seed in enumerate(seeds):
            x = xs[seed] = x0 + 29*offset
            text(x, 128, str(seed)[-2:], 16, "middle", color="#476376")
    for i, (run, name) in enumerate(zip(RUNS, ("Initial", "Grip revision", "Lift revision"), strict=True)):
        y, both = 162 + i*52, 0
        text(20, y+6, name, 18, bold=True)
        for seed, x in xs.items():
            pair = tuple(rows[run, e, seed]["passed"] == "True" for e in ENGINES)
            both += int(all(pair))
            cell(x, y, pair, 26, f"{seed} / {name} / {KEY[pair][2]}")
        text(1155, y+7, f"{both} / {len(xs)}", 21, "middle", True)
    for (pair, (_, _, title, _)), x in zip(KEY.items(), (35, 242, 463, 689), strict=True):
        cell(x, 335, pair, 26, title)
        text(x+24, 341, title, 18)
    text(1210, 341, "Column 27 = start 1027", 17, "end", False, "#476376")
    text(20, 390, "One column per initial state. Every row reuses the same 30 states. "
         "The controllers were revised after observing failures.", 18, color="#476376")
    parts.append("</g></svg>")
    return ("\n".join(parts)+"\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = svg(read_records({key: (ROOT/key).read_bytes() for key in PINS}))
    if args.check:
        require(OUT.read_bytes() == data, "stale A01 figure")
    else:
        OUT.write_bytes(data)
