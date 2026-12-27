"""Optional source audit. Requires trimesh and the original selected GLBs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def measure(root):
    import trimesh
    provenance=Path(__file__).parents[1]/"factory"/"assets"/"provenance.json"
    data={}
    for it in json.loads(provenance.read_bytes())["objects"]:
        k=it["id"]
        f=root/k/"collision"/("base%d.glb"%it["variant"])
        m=root/k/("model_data%d.json"%it["variant"])
        for path,key in ((f,"glb_sha256"),(m,"metadata_sha256")):
            if hashlib.sha256(path.read_bytes()).hexdigest()!=it[key]:
                raise ValueError(str(path))
        meta=json.loads(m.read_bytes())
        size=np.ptp(trimesh.load(f,force="scene",process=False).to_geometry().vertices,axis=0)
        data[k]=np.round(size*np.array(meta.get("scale",1)),8).tolist()
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("originals",type=Path)
    data=measure(p.parse_args().originals)
    if data!=json.loads(Path(__file__).with_name("sizes.json").read_bytes()):
        raise ValueError("catalogue dimensions differ")
    print(len(data),"source pairs confirmed")
