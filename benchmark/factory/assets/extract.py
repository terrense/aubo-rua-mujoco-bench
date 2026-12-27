"""Stage the exact 100 GLBs and 100 JSONs from a local RoboTwin objects.zip."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from . import ROOT


def extract(archive: Path, out: Path) -> None:
    manifest = json.loads((ROOT / "provenance.json").read_bytes())
    if out.exists():
        raise FileExistsError("Use a fresh output directory " + str(out))
    # Hash individual members so an upstream repack with identical payloads also works.
    with zipfile.ZipFile(archive) as handle:
        for item in manifest["objects"]:
            key, var = item["id"], item["variant"]
            for field, rel in (("glb", f"{key}/collision/base{var}.glb"),
                               ("metadata", f"{key}/model_data{var}.json")):
                src = "objects/" + rel
                if src != item["source_" + field]:
                    raise ValueError(f"Manifest mismatch for {src}")
                dest = (out / rel).resolve()
                if not dest.is_relative_to(out.resolve()):
                    raise ValueError(f"Invalid path {rel}")
                data = handle.read(src)
                if sha256(data).hexdigest() != item[field + "_sha256"]:
                    raise ValueError(f"Different source bytes for {src}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as target:
                    target.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    extract(args.archive, args.out)
