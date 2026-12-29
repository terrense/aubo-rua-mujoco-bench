"""Inspect the active GPU interpreter. Does not start Kit or accept a license."""
import importlib.metadata as md
import importlib.util
import json
from pathlib import Path
import sys

if sys.version_info[:2]!=(3,11):
    raise SystemExit("Expected Python 3.11")
expected={"isaacsim":"5.1.0.0","torch":"2.7.0+cu128","numpy":"1.26.0","pillow":"11.3.0",
          "opencv-python-headless":"4.11.0.86","imageio-ffmpeg":"0.6.0","scipy":"1.15.3"}
info={}
for package,ver in expected.items():
    try:
        info[package]=md.version(package)
    except md.PackageNotFoundError:
        info[package]=None
spec=importlib.util.find_spec("isaaclab")
lab=next((p/"VERSION" for p in Path(spec.origin).parents if (p/"VERSION").is_file()),None) if spec and spec.origin else None
info["IsaacLab"]=lab.read_text().strip() if lab else None
expected["IsaacLab"]="2.3.0"
if info["torch"]:
    import torch
    info["CUDA"]=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
print(json.dumps(info,indent=2))
diff=[k for k in expected if expected[k]!=info[k]]
if diff or not info.get("CUDA"):
    raise SystemExit("Environment differs from reference. Check CUDA and "+", ".join(diff))
