"""CPU-only host identity tests. No driver, Kit or process inventory is accessed."""
import hashlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from paired_isaac import host


FIRST = "GPU-00112233-4455-6677-8899-aabbccddeeff"
SECOND = "GPU-ffeeddcc-bbaa-9988-7766-554433221100"
CARD = f"0, {FIRST}, NVIDIA RTX, 591.74, 12227, 3111, 3\n"
CARDS = CARD + f"1, {SECOND}, NVIDIA RTX, 591.74, 12227, 9494, 97\n"


class HostTest(unittest.TestCase):
    def test_executable_keeps_link_and_checks_permission(self):
        with patch.object(Path, "resolve", side_effect=AssertionError("dereferenced venv")):
            self.assertEqual(host.executable_path(sys.executable), Path(sys.executable).absolute())
        with patch("paired_isaac.host.os.access", return_value=False):
            with self.assertRaises(PermissionError):
                host.executable_path(sys.executable)
        with self.assertRaises(FileNotFoundError):
            host.executable_path(Path(__file__).parent)

    def classify(self, files=None, exists=(), env=None, system="Linux", release="6.8"):
        files = files or {}
        with patch.dict(os.environ, env or {}, clear=True), \
             patch.object(host.platform, "system", return_value=system), \
             patch.object(host.platform, "release", return_value=release), \
             patch.object(host, "_windows_cpu", return_value="Windows CPU"), \
             patch.object(host, "_read", side_effect=lambda p: files.get(p, "")), \
             patch.object(Path, "exists", lambda p: p.as_posix() in exists), \
             patch.object(host.subprocess, "run", return_value=SimpleNamespace(returncode=1,stdout="none\n")):
            return host.platform_info()

    def test_host_signals(self):
        windows = self.classify(system="Windows")
        self.assertEqual(windows["kind"], "windows")
        self.assertFalse(windows["native_linux"])
        native = self.classify({"/proc/cpuinfo":"model name  : Example CPU\n"})
        self.assertTrue(native["native_linux"])
        self.assertEqual(native["cpu_model"], "Example CPU")
        self.assertFalse({"hostname","host","username","user"}.intersection(native))
        self.assertEqual(self.classify({"/proc/cpuinfo":"flags : fpu hypervisor sse"})["kind"], "linux-vm")
        self.assertEqual(self.classify({"/sys/class/dmi/id/product_name":"Virtual Machine"})["kind"], "linux-vm")
        self.assertEqual(self.classify(exists={"/.dockerenv"})["kind"], "linux-container")
        self.assertTrue(self.classify({"/proc/1/cgroup":"2:/kubepods/pod"})["container"])

    def test_wsl_inside_container(self):
        for kwargs in (dict(release="6.8-microsoft-standard-WSL2"),
                       dict(files={"/proc/version":"Microsoft Linux"}),
                       dict(env={"WSL_INTEROP":"/run/WSL/a"}),
                       dict(exists={"/dev/dxg","/.dockerenv"})):
            info = self.classify(**kwargs)
            self.assertEqual(info["kind"], "wsl")
            self.assertFalse(info["native_linux"])
        self.assertTrue(info["container"])

    def test_uncertain_virtualization_stays_unknown(self):
        with patch.object(host,"_read",return_value=""), \
             patch.object(host.subprocess,"run",side_effect=FileNotFoundError):
            self.assertEqual(host._vm(""), "unknown")

    def sample(self, data, selector=None):
        settings = {} if selector is None else {"CUDA_VISIBLE_DEVICES":selector}
        with patch.dict(os.environ, settings, clear=True), \
             patch.object(host.subprocess,"check_output",return_value=data):
            return host.gpu_sample()

    def test_single_card_and_cuda_uuid_bytes(self):
        s = self.sample(CARD)
        self.assertEqual(s, self.sample(CARD, "0"))
        self.assertEqual(s, self.sample(CARD, FIRST))
        self.assertEqual(s["gpu_uuid_sha256"], hashlib.sha256(bytes.fromhex("00112233445566778899aabbccddeeff")).hexdigest())
        self.assertNotIn(FIRST, str(s))
        self.assertEqual(s["util_pct"], 3)

    def test_matching_physical_gpu_on_two_card_host(self):
        s = self.sample(CARDS, SECOND)
        self.assertEqual(s["used_MiB"], 9494)
        self.assertEqual(s["util_pct"], 97)
        self.assertNotEqual(s["gpu_uuid_sha256"], self.sample(CARDS,FIRST)["gpu_uuid_sha256"])

    def test_driver_and_telemetry_use_same_uuid_bytes(self):
        calls = []

        def init(flags):
            calls.append(("init", flags))
            return 0

        def get(device, ordinal):
            calls.append(("get", ordinal))
            device._obj.value = 15
            return 0

        def get_uuid(uid, device):
            calls.append(("uuid", device))
            uid._obj[:] = bytes.fromhex("00112233445566778899aabbccddeeff")
            return 0

        api = SimpleNamespace(cuInit=init, cuDeviceGet=get, cuDeviceGetUuid_v2=get_uuid)
        with patch.object(host, "_cuda_library", return_value=api):
            self.assertEqual(host.cuda_uuid_sha256(2), self.sample(CARD)["gpu_uuid_sha256"])
            self.assertEqual(calls, [("init", 0), ("get", 2), ("uuid", 15)])
            api.cuDeviceGetUuid_v2 = lambda uid, device: 0
            with self.assertRaisesRegex(ValueError, "missing CUDA"):
                host.cuda_uuid_sha256()
            api.cuInit = lambda flags: 42
            with self.assertRaisesRegex(RuntimeError, "cuInit.*42"):
                host.cuda_uuid_sha256()
            for ordinal in (True, -1, 2**31, 0.0):
                with self.subTest(ordinal=ordinal), self.assertRaises(ValueError):
                    host.cuda_uuid_sha256(ordinal)

    def versions(self, lab="2.3.0", python="3.11.12", torch="2.7.0+cu128",
                 sim="5.1.0.0", wheel=False, loaded=None):
        spec = SimpleNamespace(origin="checkout/source/isaaclab/isaaclab/__init__.py")
        metadata = dict(isaacsim=sim, torch=torch)
        if wheel:
            metadata["isaaclab"] = lab
        with patch.dict(sys.modules, {"torch": loaded}), \
             patch.object(host.importlib.util, "find_spec", return_value=spec), \
             patch.object(Path, "is_file", lambda p: not wheel and p.as_posix()=="checkout/VERSION"), \
             patch.object(Path, "read_text", return_value=lab+"\n"), \
             patch.object(host.md, "version", side_effect=metadata.__getitem__), \
             patch.object(host.platform, "python_version", return_value=python):
            return host.sim_versions()

    def test_versions_checkout_and_wheel(self):
        expected = dict(isaacsim="5.1.0.0", isaaclab="2.3.0", python="3.11.12", torch="2.7.0+cu128")
        self.assertEqual(self.versions(), expected)
        self.assertEqual(self.versions(wheel=True), expected)

    def test_version_mismatch_fails_closed(self):
        for settings in (dict(sim="5.0.0.0"), dict(lab="2.3.1"), dict(torch="2.7.0+cpu"),
                         dict(python="3.10.12"), dict(loaded=SimpleNamespace(__version__="2.8.0"))):
            with self.subTest(settings=settings), self.assertRaises(RuntimeError):
                self.versions(**settings)
        with patch.object(host.importlib.util, "find_spec", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Isaac Lab"):
                host.sim_versions()

    def test_never_guess_device_or_utilization(self):
        with self.assertRaises(ValueError):
            self.sample(CARD.replace(FIRST, "GPU-00000000-0000-0000-0000-000000000000"))
        for selector in (None,"0","1","0,1",FIRST+","+SECOND,FIRST[:11],"MIG-"+FIRST,"","-1"):
            with self.subTest(selector=selector), self.assertRaises(ValueError):
                self.sample(CARDS,selector)
        for data in ("",CARD+CARD,CARD.replace("3111","N/A"),CARD.replace(", 3\n",", 101\n"),
                     CARDS.replace(SECOND,FIRST),CARDS.replace("1, GPU-","0, GPU-")):
            with self.assertRaises(ValueError):
                self.sample(data,FIRST)
        with self.assertRaises(ValueError):
            self.sample(CARD,SECOND)
