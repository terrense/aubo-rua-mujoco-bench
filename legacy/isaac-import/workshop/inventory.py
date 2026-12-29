"""Pinned workshop runtime inventory, shared by GPU runner and CPU verifier."""
from pathlib import Path
import hashlib,json

HERE=Path(__file__).resolve().parent
UPSTREAM='3a0ea6003c8d2487e0b31c519880aedf611036a4'
LOCAL=('controller.py','run.py','plant.py','record.py','rig.py','scene.py',
       'inventory.py','preflight.py','VENDOR.json','rig_data/links.npz','rig_data/sources.json')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fingerprint():
    document=json.loads((HERE/'VENDOR.json').read_bytes())
    if document['commit']!=UPSTREAM:
        raise ValueError('Unexpected upstream commit')
    result={k:sha(HERE/k) for k in LOCAL}
    for k,record in document['files'].items():
        p=HERE/'vendor'/k
        if not p.resolve().is_relative_to(HERE/'vendor'):
            raise ValueError('Invalid vendor entry')
        digest=sha(p)
        if digest!=record['sha256']:
            raise ValueError('Modified vendor file '+k)
        result['vendor/'+k]=digest
    return result

