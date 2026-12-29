"""Generate the two time-history panels from all recorded B01 samples."""
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factorybench.drift_review import ROWS, unit, orientation
from factorybench import ROOT

folder = ROOT / "evidence/drift"
with np.load(folder / "trace.npz", allow_pickle=False) as a:
    travel = np.linalg.norm(a["p"][:, :, :2] - a["xyz0"][None, :, :2], axis=-1) * 1000
    attitude = orientation(unit(a["r"]), unit(a["quat0"]))
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 420" width="1060" height="420">',
     '<rect width="1060" height="420" fill="#f5f8fb" rx="14"/>',
     '<g font-family="Segoe UI,Arial,sans-serif" font-size="16" fill="#18344c">']
def text(x,y,label,size=16,col="#18344c",align="start",weight=400):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{col}" font-weight="{weight}">{label}</text>')
text(30,40,"B01   /   018 microphone   ·   62 g",22,weight=700)
text(1030,39,"PhysX GPU     500 Hz     |     L0-1000     |     2.5 mm rolling resistance",16,align="end")
for i,(data,top,title) in enumerate(((travel,6,"Horizontal displacement (mm)"),
                                      (attitude,18,"Orientation change (deg)"))):
    x0=70+518*i
    text(x0,99,title,18,weight=600)
    for k in range(4):
        y=319-62*k
        text(x0-12,y+5,f"{k*top//3}",14,"#536c80","end")
        svg.append(f'<path d="M{x0} {y}h407" stroke="#c8d5df"/>')
    for j in range(5):
        text(x0+j*100,345,f"{j*.5:g} s",14,"#536c80","middle")
    for j,(shape,color,label) in enumerate((("source","#a84218","Original hulls"),("round","#007267","Curved ends"))):
        d=data[:,ROWS.index(("B01",shape,.0025))]
        points=" ".join(f"{x0+.4*k:.1f},{319-186*v/top:.2f}" for k,v in enumerate(d))
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.7" stroke-linejoin="round"/>')
        text(x0+200*j,390,f"{label}   {d.max():.3f}",15,color,weight=600)
svg.append("</g></svg>")
(folder/"b01.svg").write_bytes(("\n".join(svg)+"\n").encode())
