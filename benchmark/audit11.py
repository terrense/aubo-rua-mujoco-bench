"""Validate all archived 1.1 bytes with the standard library. Does not rerun physics."""
import hashlib
import json
from . import ROOT

RELEASE = ROOT / "benchmark_release" / "v1_1"
MANIFEST = RELEASE / "manifest.json"


def inventory():
    files = {}
    for path in sorted(RELEASE.rglob("*")):
        if path.is_file() and path != MANIFEST:
            files[path.relative_to(RELEASE).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    return dict(release="mujoco-v1.1.0", engine="mujoco==3.3.7", files=files)


def main():
    expected = json.loads(MANIFEST.read_bytes())
    actual = inventory()
    if expected != actual:
        names = actual["files"].keys() | expected["files"].keys()
        changed = sorted(n for n in names if actual["files"].get(n) != expected["files"].get(n))
        raise SystemExit(f"Release or file mismatch: {changed}")
    print(actual["release"], len(actual["files"]), "archive files match")


if __name__ == "__main__":
    main()
