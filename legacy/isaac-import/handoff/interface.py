"""Policy-facing protocol, with no phase, tick, episode or physics oracle."""
from pathlib import Path
import numpy as np
import base64,hashlib,json,secrets
SKILLS=('pick','present','approach','close_receiver','transfer','carry','place')
ACTIONS=SKILLS+('abort',)
CUTS=(0,980,2860,3880,4080,5580,7160,8293)
SEGMENTS=dict(zip(SKILLS,zip(CUTS,CUTS[1:])))
def instruction(kind):
    noun={'mic':'microphone','probe':'test probe'}[kind]
    return f'Pick the {noun} with i10H, transfer it in the air to i5H, place it on B and retract both grippers.'
def sha(b):return hashlib.sha256(b).hexdigest()
def wire(x):return json.dumps(x,allow_nan=False,ensure_ascii=False,separators=(',',':')).encode()
def canonical(x):return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def read(p):return json.loads(p.read_bytes())
def img(folder,k,mode):return (folder/f'{k:05d}-{mode}.png').read_bytes()
def data(folder,k):
    return (img(folder,k,'rgb'),img(folder,k,'depth'),read(folder/'camera.json')['K'])
def obs(kind,q,v,load,history,camera,uid=None):
    rgb,z,matrix=camera
    return dict(request_id=uid or secrets.token_hex(12),instruction=instruction(kind),
           q=q.reshape(16).tolist(),qd=v.reshape(16).tolist(),load_N=load.reshape(4).tolist(),
           history=list(history),rgb_png=base64.b64encode(rgb).decode(),depth_mm_png=base64.b64encode(z).decode(),K=matrix)
def state_digest(*args):
    h=hashlib.sha256()
    for x in args:
        a=np.ascontiguousarray(x)
        h.update(canonical([a.dtype.str,a.shape]))
        h.update(a.tobytes())
    return h.hexdigest()
