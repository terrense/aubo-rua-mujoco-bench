"""Maintainer utility. Regenerate only when intentionally cutting a reviewed evidence release."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
out=root/"evidence/sha256.json"
paths=(root/name for name in ("catalog/data","vendor","factorybench","qualification","examples","evidence",
                              "workshop/vendor","workshop/rig_data","handoff/rig_data","calibration/template"))
files={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
       for d in paths for p in d.rglob("*") if p.is_file() and p!=out and "__pycache__" not in p.parts}
out.write_bytes((json.dumps(files,indent=1,sort_keys=True)+"\n").encode())
print(len(files),"pinned files")
