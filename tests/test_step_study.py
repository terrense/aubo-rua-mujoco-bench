"""Fail closed on unmatched platform probes and missing observations."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from paired_isaac.plans import write
from paired_isaac.step_study import compare_arrays,driver_table


class Characterization(unittest.TestCase):
    def test_equivalence_checks_all_bits(self):
        keys=("tick","q0","v0","q","v","ctrl","drives","contacts","detail",
              "roll","roll_clearance_m","roll_blocked","roll_jaws")
        with TemporaryDirectory() as tmp:
            a,b=Path(tmp)/"a.npz",Path(tmp)/"b.npz"
            values={k:np.zeros((2,2)) for k in keys}
            values["ctrl"][1,0]=.02
            np.savez(a,**values)
            self.assertTrue(compare_arrays(a,a)["moving"])
            values["roll"][0,0]=-0.
            np.savez(b,**values)
            self.assertEqual(compare_arrays(a,b)["byte_differences"],["roll"])
            values.pop("contacts")
            np.savez(b,**values)
            with self.assertRaises(ValueError):compare_arrays(a,b)

    def test_driver_windows_match(self):
        timings={k:dict(n=500,p50=2,p95=4) for k in
                 ("launch_sync","batch_sync","empty_sync","batch_event","batch_submit")}
        r=dict(timings=timings,unit="us_per_operation",scope="diagnostic_only",gpu_name="test",
               gpu_uuid_sha256="A",ptx_sha256="abc",driver_api_version=13010,batch=64,
               warmup=40,cuda_launch_blocking=False)
        with TemporaryDirectory() as tmp:
            files=[Path(tmp)/str(i) for i in range(5)]
            for i,path in enumerate(files):
                write(path,dict(r,platform="Linux" if i in (1,2,4) else "Windows",
                                wsl=i in (1,2),gpu_uuid_sha256="A" if i<4 else "B"))
            self.assertEqual(len(driver_table(files[:4])),4)
            self.assertNotIn("gpu_uuid_sha256",driver_table(files[:4])[0])
            with self.assertRaises(ValueError):driver_table(files[:3]+files[-1:])
            with self.assertRaises(ValueError):driver_table(files[:3])
            native=Path(tmp)/"linux"
            write(native,dict(r,platform="Linux",wsl=False))
            with self.assertRaises(ValueError):driver_table(files[:3]+[native])
