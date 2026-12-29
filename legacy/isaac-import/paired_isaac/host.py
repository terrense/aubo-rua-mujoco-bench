"""Platform evidence and unambiguous physical GPU selection without importing Kit."""
import csv
import ctypes as C
import hashlib
import importlib.metadata as md
import importlib.util
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import uuid


def executable_path(path):
    """Keep the venv/bin/python symlink, which selects the interpreter's prefix."""
    p = Path(path).expanduser().absolute()
    if not p.is_file():
        raise FileNotFoundError(p)
    if not os.access(p, os.X_OK):
        raise PermissionError(p)
    return p


def _read(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _windows_cpu():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        return platform.processor() or "unknown"


def _vm(cpu):
    product = " ".join(_read("/sys/class/dmi/id/" + name) for name in
                       ("sys_vendor", "product_name", "bios_vendor")).lower()
    hints = ("vmware", "virtualbox", "kvm", "qemu", "xen", "virtual machine",
             "bochs", "parallels", "openstack", "bhyve", "google compute engine")
    if ("hypervisor" in cpu.lower().split() or any(h in product for h in hints)
            or _read("/sys/hypervisor/type")):
        return "vm"
    try:
        result = subprocess.run(["systemd-detect-virt", "--vm"], capture_output=True,
                                text=True, timeout=3, check=False)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if result.returncode == 0:
        return "vm"
    if result.returncode == 1 and result.stdout.strip() == "none":
        return "none"
    return "unknown"


def platform_info():
    """Conservatively identify WSL, container and VM indicators. No hostname or user."""
    system, release = platform.system(), platform.release()
    wsl = container = False
    virtualization = "unknown"
    kind = "other"
    model = "unknown"
    if system == "Windows":
        kind, model = "windows", _windows_cpu()
    elif system == "Linux":
        cpu = _read("/proc/cpuinfo")
        names = re.search(r"^(?:model name|Hardware)\s*:\s*(.+)$", cpu, re.M)
        model = names.group(1).strip() if names else "unknown"
        kernel = " ".join((release, _read("/proc/sys/kernel/osrelease"),
                           _read("/proc/version"))).lower()
        wsl = bool("microsoft" in kernel or "wsl" in kernel or Path("/dev/dxg").exists()
                   or os.getenv("WSL_INTEROP") or os.getenv("WSL_DISTRO_NAME"))
        container = bool(Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()
                         or _read("/run/systemd/container") or os.getenv("container")
                         or re.search("docker|kubepods|containerd|libpod|lxc",
                                      _read("/proc/1/cgroup"), re.I))
        virtualization = "wsl" if wsl else _vm(cpu)
        kind = ("wsl" if wsl else "linux-container" if container else
                "linux-vm" if virtualization == "vm" else "linux")
    return dict(kind=kind, system=system, release=release, wsl=wsl, container=container,
                virtualization=virtualization, native_linux=kind=="linux" and virtualization=="none",
                cpu_model=model, machine=platform.machine(), python=platform.python_version())


def _gpu_id(value):
    if not re.fullmatch(r"GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}", value):
        raise ValueError("expected a complete physical GPU UUID")
    identity = uuid.UUID(value[4:])
    if not identity.int:
        raise ValueError("missing physical GPU UUID")
    return identity


def _cuda_library():
    return C.WinDLL("nvcuda.dll") if sys.platform == "win32" else C.CDLL("libcuda.so.1")


def cuda_uuid_sha256(ordinal=0):
    """Identify a CUDA-visible ordinal without creating a context or submitting work."""
    if type(ordinal) is not int or not 0 <= ordinal < 2**31:
        raise ValueError("invalid CUDA ordinal")
    api = _cuda_library()
    uid = (C.c_ubyte * 16)()
    device = C.c_int()

    def call(name, signature, *args):
        fn = getattr(api, name)
        fn.argtypes = signature
        fn.restype = C.c_int
        status = fn(*args)
        if status:
            raise RuntimeError(f"{name} returned CUDA error {status}")

    call("cuInit", (C.c_uint,), 0)
    call("cuDeviceGet", (C.POINTER(C.c_int), C.c_int), C.byref(device), ordinal)
    call("cuDeviceGetUuid_v2", (C.POINTER(type(uid)), C.c_int), C.byref(uid), device.value)
    if not any(uid):
        raise ValueError("missing CUDA device UUID")
    return hashlib.sha256(bytes(uid)).hexdigest()


def sim_versions():
    """Check the active GPU interpreter and Isaac Lab source checkout without starting Kit."""
    spec = importlib.util.find_spec("isaaclab")
    if not spec or not spec.origin:
        raise RuntimeError("Isaac Lab not importable")
    # A .pth checkout has no isaaclab distribution metadata, unlike a wheel.
    version = next((p/"VERSION" for p in Path(spec.origin).parents if (p/"VERSION").is_file()), None)
    try:
        info = dict(isaacsim=md.version("isaacsim"),
                    isaaclab=version.read_text(encoding="utf8").strip() if version else md.version("isaaclab"),
                    torch=md.version("torch"), python=platform.python_version())
    except md.PackageNotFoundError as exc:
        raise RuntimeError("missing simulator package metadata") from exc
    expected = dict(isaacsim="5.1.0.0", isaaclab="2.3.0", torch="2.7.0+cu128")
    different = [k for k, v in expected.items() if info[k] != v]
    if not re.fullmatch(r"3\.11\.\d+", info["python"]):
        different.append("python")
    loaded_torch = sys.modules.get("torch")
    if loaded_torch is not None and str(loaded_torch.__version__) != info["torch"]:
        different.append("loaded torch")
    if different:
        raise RuntimeError("unexpected simulator versions: " + ", ".join(different))
    return info


def gpu_sample():
    """Read the selected GPU. CUDA ordinal 0 cannot identify a card on a multi-GPU host."""
    query = "index,uuid,name,driver_version,memory.total,memory.used,utilization.gpu"
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=" + query,
                                   "--format=csv,noheader,nounits"], text=True, timeout=10)
    cards = {}
    indices = set()
    for row in csv.reader(raw.splitlines(), skipinitialspace=True):
        if not row:
            continue
        if len(row) != 7:
            raise ValueError("invalid GPU inventory")
        index, token, *data = (part.strip() for part in row)
        identity = _gpu_id(token)
        if not index.isdecimal() or int(index) in indices or identity in cards:
            raise ValueError("ambiguous GPU inventory")
        cards[identity] = data
        indices.add(int(index))
    selector = os.getenv("CUDA_VISIBLE_DEVICES")
    if selector is None or selector == "0":
        if len(cards) != 1 or (selector == "0" and indices != {0}):
            raise ValueError("set CUDA_VISIBLE_DEVICES to one complete physical GPU UUID")
        identity, = cards
    else:
        identity = _gpu_id(selector)
        if identity not in cards:
            raise ValueError("selected GPU absent from telemetry")
    name, driver, total, used, util = cards[identity]
    total, used, util = int(total), int(used), int(util)
    if not name or not driver or total <= 0 or not 0 <= used <= total or not 0 <= util <= 100:
        raise ValueError("invalid GPU telemetry")
    return dict(gpu=name, driver=driver, total_MiB=total, used_MiB=used, util_pct=util,
                gpu_uuid_sha256=hashlib.sha256(identity.bytes).hexdigest())
