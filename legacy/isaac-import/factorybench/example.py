"""Restore a pinned local GPU recording and re-evaluate its physical evidence offline."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile
from . import ROOT


def restore(kind, folder):
    if kind not in ("handoff","workshop"):
        raise ValueError(kind)
    src=ROOT/"examples"/kind
    files=json.loads((src/"files.json").read_bytes())
    folder.mkdir(parents=True,exist_ok=False)
    with ZipFile(src/"evidence.zip") as z:
        if set(z.namelist()) != set(files)-{"wide.mp4"} or len(z.namelist()) != len(files)-1:
            raise ValueError("incomplete archive")
        for key,digest in files.items():
            path=(folder/key).resolve()
            if not path.is_relative_to(folder.resolve()) or path.is_file():
                raise ValueError(key)
            data=(src/key).read_bytes() if key=="wide.mp4" else z.read(key)
            if sha256(data).hexdigest()!=digest:
                raise ValueError("digest "+key)
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(data)


def verify(kind,dst):
    restore(kind,dst)
    cmd=([ROOT/"handoff/replay.py","--dir",dst,"--require-success"] if kind=="handoff"
         else [ROOT/"workshop/verify.py",dst])
    subprocess.run([sys.executable,"-B","-X","utf8",*cmd],check=True)
    if kind=="workshop":
        score=json.loads((dst/"case.json").read_bytes())["score"]
        if not (score["cycle"] and score["delivery"] and score["protocol_ok"]
                and len(score["milestones"])==19 and not score["violations"]):
            raise ValueError("unexpected cycle result")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=["handoff","workshop"])
    p.add_argument("--out",type=Path,help="retain raw files in a new directory")
    a=p.parse_args()
    if a.out:
        verify(a.kind,a.out.resolve())
    else:
        with tempfile.TemporaryDirectory() as d:
            verify(a.kind,Path(d)/a.kind)
