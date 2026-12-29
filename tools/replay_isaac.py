"""Replay the frozen d9903ac controller in isolation and verify published bytes via Git."""
from pathlib import Path
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "legacy/isaac-import"
HOME = ROOT / PREFIX
SOURCE = "d9903ac6ac29cf801b576f66e721586263739600"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def main():
    if git("rev-parse", "HEAD:"+PREFIX) != git("rev-parse", SOURCE+"^{tree}"):
        raise RuntimeError("historical tree changed")
    if git("status", "--porcelain", "--", PREFIX):
        raise RuntimeError("historical files changed")
    os.chdir(HOME)
    sys.path.insert(0, str(HOME))
    from factorybench import qualify as q
    if Path(q.__file__).resolve().parent != HOME / "factorybench":
        raise RuntimeError("wrong historical package")
    if "--reports-only" not in sys.argv:
        folders = sorted(q.BASE.glob("live[0-9][0-9]"))
        subprocess.run([sys.executable, "-E", "-s", "-B", "-X", "utf8", "-m", "factorybench.qualify",
                        "--only-replay", *map(str, folders)], check=True, cwd=HOME)
        q.decode()
    data, summary = q.audit()
    blob = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    expected = {"README.md": q.table(data),
                "index.html": q.PAGE.replace("{{REPORT}}", blob).encode("utf8"),
                "summary.json": (json.dumps(summary, indent=2, ensure_ascii=False)+"\n").encode("utf8")}
    for name, raw in expected.items():
        path = "qualification/"+name
        item = SOURCE+":"+path
        if (git("show", item) != raw or git("hash-object", "--no-filters", PREFIX+"/"+path)
                != git("rev-parse", item)):
            raise ValueError("release drift "+name)
        print("Verified frozen Git bytes", path)
    print({k:v for k,v in summary.items() if k != "history"})


if __name__ == "__main__":
    main()
