"""Resolve the explicitly selected canonical checkout before importing RUA."""
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "RUA_CORE_LOCK.json"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args],
                                   text=True, encoding="utf8").strip()


def artifact(root):
    """Hash the relative names and bytes of the tracked source, including non-Python data."""
    digest = sha256()
    names = git(root, "ls-tree", "-rz", "--name-only", "HEAD", "agent_harness").split("\0")
    for name in filter(None, names):
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise RuntimeError("external link in core")
        digest.update(name.encode() + b"\0" + sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def verify_imports(root):
    package = root / "agent_harness"
    for p in sys.path:
        path = Path(p or ".").resolve()
        if path != root and ((path / "agent_harness").exists()
                             or (path / "agent_harness.py").exists()):
            raise RuntimeError(f"shadow Core search path: {path}")
        if (path.is_relative_to(ROOT / "legacy") or
                path.is_relative_to(ROOT / "llm/upstream") or "vendor" in path.parts):
            raise RuntimeError("legacy or vendor search path")
    for key, mod in tuple(sys.modules.items()):
        if key == "agent_harness" or key.startswith("agent_harness."):
            file = getattr(mod, "__file__", None)
            if not file or not Path(file).resolve().is_relative_to(package):
                raise RuntimeError(f"unexpected Core import: {key}")


def load():
    config = json.loads(LOCK.read_bytes())
    root = Path(os.environ.get("RUA_CORE_ROOT", ROOT.parent / "RUA-Core")).resolve()
    if not (root / ".git").exists() or root.is_relative_to(ROOT):
        raise RuntimeError("RUA_CORE_ROOT must be a separate pinned Git checkout")
    verify_imports(root)
    head = git(root, "rev-parse", "HEAD")
    if head != config["commit"] or git(root, "status", "--porcelain", "-uall"):
        raise RuntimeError("Core pin mismatch or dirty checkout")
    if artifact(root) != config["source_sha256"]:
        raise RuntimeError("Core source digest mismatch")
    if git(ROOT, "show", "HEAD:RUA_CORE_LOCK.json") != LOCK.read_text("utf8").strip():
        raise RuntimeError("uncommitted provider configuration")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    package = importlib.import_module("agent_harness")
    contracts = importlib.import_module("agent_harness.contracts")
    verify_imports(root)
    if contracts.CONTRACT_VERSION != config["schema"]:
        raise RuntimeError("Core API drift")
    return dict(core_path=package.__file__, core_sha=head, core_sha256=config["source_sha256"],
                lock_sha256=sha256(LOCK.read_bytes()).hexdigest(),
                provider=config["provider"], schema=config["schema"],
                bench_sha=git(ROOT, "rev-parse", "HEAD"),
                adapter_tree=git(ROOT, "rev-parse", "HEAD:benchmark/adapters"),
                bench_dirty=bool(git(ROOT, "status", "--porcelain", "-uall")))
