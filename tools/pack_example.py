"""Create a deterministic example archive. Keep its original MP4 independently viewable."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=["handoff","workshop"])
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=False,parents=True)
    files={}
    with ZipFile(a.out/"evidence.zip","x") as z:
        for path in sorted(a.run.rglob("*")):
            if not path.is_file():
                continue
            name=path.relative_to(a.run).as_posix()
            if path.is_symlink() or len(name)>180 or not re.fullmatch("[A-Za-z0-9_./-]+",name):
                raise ValueError(name)
            if a.kind=="workshop" and name.startswith("wide-"):
                continue
            data=path.read_bytes()
            if path.suffix not in (".mp4",".npz",".npy",".png") and re.search(
                    rb'(?i)([a-z]:[/\\]|/Users/|/home/|authorization:|api_key|%TSD-Header-)',data):
                raise ValueError(f"review nonportable text {name}")
            files[name]=sha256(data).hexdigest()
            if name=="wide.mp4":
                shutil.copyfile(path,a.out/name)
            else:
                z.writestr(ZipInfo(name),data,compress_type=ZIP_DEFLATED,compresslevel=6)
    (a.out/"files.json").write_text(json.dumps(files,indent=2,sort_keys=True)+"\n",encoding="utf8")
    print(a.kind,len(files),(a.out/"evidence.zip").stat().st_size)

if __name__=="__main__":
    main()
