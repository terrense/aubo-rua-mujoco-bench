"""Offline mesh conversion. Place RoboTwin-OD folders under objects/selected/."""
from pathlib import Path
import numpy as np
import trimesh as tm
import json, shutil

LABELS={'018':'麦克风','001':'水瓶','032':'螺丝刀','058':'记号笔','079':'遥控器','083':'刷子',
        '095':'胶水瓶','038':'牛奶盒','109':'润肤油','118':'牙膏','065':'酱油瓶'}
COLORS=['.24 .26 .32','.1 .62 .75','.9 .29 .05','.56 .22 .77','.22 .3 .4','.17 .62 .53',
        '.94 .56 .04','.92 .83 .59','.89 .53 .36','.12 .63 .62','.59 .23 .1']
def prep(assets,out):
    items=[]
    out.mkdir(exist_ok=True,parents=True)
    for short,label in LABELS.items():
        src=next((assets/'selected').glob(short+'_*'))
        data=json.loads((src/'model_data0.json').read_text(encoding='utf-8'))
        mesh=tm.load(src/'collision'/'base0.glb',force='mesh',process=False)
        mesh.apply_scale(data.get('scale',1.0))
        ori=np.argsort(-mesh.extents)
        # The long axis lies along X. Preserve local handedness.
        M=np.eye(3)[ori]
        if np.linalg.det(M)<0:M[1]*=-1
        v=mesh.vertices@M.T
        mesh.vertices=v-(v.max(0)+v.min(0))/2
        ext=mesh.extents.copy()
        # Keep source dimensions. Capture the jaw widths from cross sections.
        ratios=np.array([-.5,-.39,-.095,.095,.39,.5])
        widths=[]
        for l,r in zip(ratios[:-1],ratios[1:]):
            sections=[]
            for s in np.linspace(l,r,9)[1:-1]:
                pts=tm.intersections.mesh_plane(mesh,[1.,0,0],[s*ext[0],0,0]).reshape(-1,3)
                if len(pts): sections.append([np.ptp(pts[:,1]),(pts[:,1].max()+pts[:,1].min())*.5])
            width,cy=np.median(sections,0) if sections else [ext[1],0.]
            widths.append([float(width),float(cy)])
        path=out/(src.name+'.obj')
        mesh.export(path,include_normals=False,include_color=False,include_texture=False)
        cfg=dict(object_id=src.name,label=label,variant=0,extents=ext.tolist(),ratios=ratios.tolist(),sections=widths,
                 rgba=COLORS[len(items)]+' 1',mass_kg=round(.055+.075*min(1,ext.prod()/.00072),3),
                 original_scale=data.get('scale',1.),axes=M.tolist())
        print(src.name, (ext*1e3).round(1), (np.array(widths).T*1000).round(1).tolist())
        items.append(cfg)
    (out/'items.json').write_text(json.dumps(items,ensure_ascii=False,indent=2),encoding='utf8')
    s=json.loads((assets/'provenance.json').read_text())
    s['files']=[f for f in s['files'] if f['zip_path'].split('/')[1][:3] in LABELS and '/visual/' not in f['zip_path']]
    (out/'provenance.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':prep(Path('raw'),Path('assets'))

