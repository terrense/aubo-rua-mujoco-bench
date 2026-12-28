"""Native platform controls and safety checks. No GPU or simulator required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from paired_isaac.gpu import compact_station
from paired_isaac.launch import linux_kit_busy
from paired_isaac.plans import matrix, validate
from paired_isaac.readiness import verify_identity
from paired_isaac.transport import linux_performance_mask
from tools.platform_timing import check_pair, breakdown


class StationTests(unittest.TestCase):
    def test_partition_at_deadline(self):
        def request(step,other):
            return dict(obs_seq=0,wait_ticks=6,wall_budget_ms=16,
                        phase_ms=dict(first_due=2.,step=step,drive=other,query=4.))
        out=breakdown([request(14.,10.),request(14.000001,10.000001)])
        self.assertEqual(out["world_step_alone_over_budget"],1)
        self.assertEqual(out["other_alone_over_budget"],1)
        self.assertEqual(out["windows"][0]["available_ms"],14.)

    def test_timing_assets(self):
        rows = validate(matrix("timing"))
        self.assertEqual(len(rows),720)
        self.assertEqual(sum(compact_station([s]) for s in rows),144)
        for r in rows:
            self.assertEqual(compact_station([r]),r["assets"]==["018_microphone"])
        self.assertFalse(compact_station(rows[:2]))
        self.assertFalse(compact_station([dict(rows[0],code="C04")]))

    def test_topology(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertIsNone(linux_performance_mask(root))
            for pmu,cpus in (("cpu_core","0-3,5,7"),("cpu_atom","4,6")):
                (root/pmu).mkdir()
                (root/pmu/"cpus").write_text(cpus)
            self.assertEqual(linux_performance_mask(root),{0,1,2,3,5,7})
            (root/"cpu_atom"/"cpus").write_text("1-7")
            with self.assertRaises(RuntimeError):linux_performance_mask(root)

    def test_busy(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaises(RuntimeError):linux_kit_busy(root)
            for folder in ("self","7999999"):
                (root/folder).mkdir()
                (root/folder/"comm").write_text("python3")
            cmd=root/"7999999"/"cmdline"
            cmd.write_bytes(b"python\0-X\0utf8\0-B\0-m\0paired_isaac.gpu\0")
            self.assertTrue(linux_kit_busy(root))
            cmd.write_bytes(b"python\0-c\0print('paired_isaac.gpu')\0")
            self.assertFalse(linux_kit_busy(root))
            (cmd.parent/"comm").write_text("kit")
            self.assertTrue(linux_kit_busy(root))

    def test_selected_physical_card(self):
        host=dict(kind="linux",system="Linux",virtualization="none",native_linux=True,
                  wsl=False,container=False)
        card=dict(gpu_uuid_sha256="a"*64,driver="590",gpu="RTX",total_MiB=12000)
        stack=dict(python="3.11.15",torch="2.7.0+cu128",isaacsim="5.1.0.0",isaaclab="2.3.0")
        def check(platform=host,sample=card,v=stack,token=card["gpu_uuid_sha256"]):
            return verify_identity(dict(host=platform,hardware=card),dict(versions=v,gpu_uuid_sha256=token),
                                   dict(host=platform,samples=[card,sample]))
        self.assertEqual(check()["device"],card["gpu_uuid_sha256"])
        for kwargs in (dict(platform=dict(host,virtualization="unknown")),
                       dict(platform=dict(host,container=True)),dict(platform=dict(host,wsl=True)),
                       dict(sample=dict(card,driver="other")),dict(sample=dict(missing=True)),
                       dict(v=dict(stack,torch="2.6.0")),dict(token="b"*64)):
            with self.assertRaises(ValueError):check(**kwargs)

    def test_pair(self):
        host=dict(cpu_model="X",python="3.11.15",kind="windows")
        windows=dict(host=host,device="a"*64,gpu="RTX",stack={},dependencies={},acquisition_sha256="A",
                     plan_sha256="B",pack_sha256="C",seal_sha256="D",schedule=[(0,0,6)],
                     transport=dict(affinity=dict(inherited=7,selected=3)))
        native=dict(host,kind="linux",native_linux=True,virtualization="none",container=False,wsl=False)
        linux=dict(windows,host=native,seal_sha256="E",transport=dict(affinity=dict(inherited=7,selected=6)))
        self.assertTrue(check_pair(windows,linux)["matched_wait_ticks"])
        self.assertFalse(check_pair(windows,dict(linux,schedule=[(0,0,7)]))["matched_wait_ticks"])
        for change in (dict(host=dict(native,wsl=True)),dict(host=dict(native,kind="linux-vm")),
                       dict(host=dict(native,cpu_model="unknown")),dict(device="b"*64),
                       dict(gpu="H20"),dict(stack={"torch":"different"}),dict(plan_sha256="B2"),
                       dict(transport=dict(affinity=None)),dict(pack_sha256="C2"),dict(seal_sha256="D")):
            with self.assertRaises(ValueError):check_pair(windows,dict(linux,**change))
