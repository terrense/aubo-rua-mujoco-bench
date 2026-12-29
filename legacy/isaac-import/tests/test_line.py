"""Read joint channels on CPU. Optional USD checks never launch Kit or PhysX."""
from pathlib import Path
from copy import deepcopy
import json
import unittest
import numpy as np
from factorybench import line

try:
    from pxr import Usd, UsdGeom, UsdPhysics as P, PhysxSchema
except ImportError:
    Usd = None


def compiled(code, layout):
    from factorybench.compile import build
    return build((code, layout, 1000 + 10 * layout))[0]


class LineChannels(unittest.TestCase):
    def test_order_and_absolute_targets(self):
        names = ("agv_x", "belt_x", "button0", "button1", "button2", "button3",
                 "agv_y", "agv_yaw")
        for code in ("C01", "C02", "C06", "D01", "D05", "D06"):
            s = compiled(code, 2)
            idx, base = line.ordered(s, names)
            np.testing.assert_array_equal(idx, [16,19,20,21,22,23,17,18])
            q = np.array(s["qpos"])
            np.testing.assert_array_equal(q[idx], base)
            command = q[:20].copy()
            if code == "D05":
                self.assertAlmostEqual(command[19], .578)
            expected = np.zeros((2, 8))
            expected[1, [0, 1, 6, 7]] = [.4, -.2, -.4, .1]
            shifted = command.copy()
            shifted[16:] += [.4, -.4, .1, -.2]
            np.testing.assert_allclose(line.targets([command, shifted], idx, base), expected)

    def test_duplicate_or_missing_channel(self):
        s = compiled("C03", 3)
        with self.assertRaisesRegex(ValueError, "DOFs"):
            line.ordered(s, ["agv_x"] * 8)
        with self.assertRaisesRegex(ValueError, "20-channel"):
            line.targets(np.zeros(24), *line.ordered(s))

    def test_inconsistent_start_and_active_switch(self):
        s = compiled("D02", 0)
        changed = deepcopy(s)
        changed["qpos"][19] += .005
        with self.assertRaisesRegex(ValueError, "belt_x"):
            line.ordered(changed)
        button = next(b for b in s["bodies"] if b["name"]=="push0")
        button["joints"][0]["motor"] = 19
        with self.assertRaisesRegex(ValueError, "button0"):
            line.ordered(s)


def check_usd(s, pack, offset=(14., 28., .35)):
    """Compare each resulting USD rigid transform, collider, drive and joint frame."""
    offset = np.asarray(offset)
    stage = Usd.Stage.CreateInMemory()
    path, body_paths, idx, q0 = line.build(stage, "/World/Test", s, pack, offset)
    assert stage.GetPrimAtPath(path).HasAPI(P.ArticulationRootAPI)
    np.testing.assert_array_equal(idx, np.arange(16,24))
    np.testing.assert_array_equal(q0, s["qpos"][16:24])
    cache = UsdGeom.XformCache()

    def matrix(p):
        return np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(p))).T

    assert len(body_paths) == 6
    for b in s["bodies"]:
        if b["name"] not in line.BODIES:
            continue
        child = body_paths[b["id"]]
        prim = stage.GetPrimAtPath(child)
        assert prim.HasAPI(P.RigidBodyAPI)
        np.testing.assert_allclose(P.MassAPI(prim).GetMassAttr().Get(), b["mass"], rtol=1e-6)
        np.testing.assert_allclose(matrix(child)[:3,3], offset+b["xyz"], atol=1e-6)
        for g in b["geoms"]:
            p = child + "/g%d" % g["id"]
            geom = stage.GetPrimAtPath(p)
            assert bool(geom) and geom.HasAPI(P.CollisionAPI) == any(g["mask"])
            np.testing.assert_allclose(matrix(p)[:3,3], (matrix(child) @ np.r_[g["xyz"], 1.])[:3],
                                       atol=1e-6)
        for j in b["joints"]:
            node = stage.GetPrimAtPath(path + "/" + j["name"])
            angular = j["kind"] == "angular"
            joint = (P.RevoluteJoint if angular else P.PrismaticJoint)(node)
            assert joint and joint.GetAxisAttr().Get()=="Z"
            for k in range(2):
                part = getattr(joint, f"GetBody{k}Rel")().GetTargets()[0]
                local = getattr(joint, f"GetLocalPos{k}Attr")().Get()
                frame = getattr(joint, f"GetLocalRot{k}Attr")().Get()
                world = matrix(part)
                np.testing.assert_allclose((world @ np.r_[local, 1.])[:3],
                                           offset+j["anchor"], atol=1.e-6)
                np.testing.assert_allclose(world[:3,:3] @ frame.Transform((0.,0.,1.)),
                                           j["axis"], atol=1.e-6)
            drive = P.DriveAPI(node,"angular" if angular else "linear")
            scale = 180/np.pi if angular else 1.
            np.testing.assert_allclose(drive.GetStiffnessAttr().Get()*scale, j["kp"], rtol=1.e-6)
            np.testing.assert_allclose(drive.GetDampingAttr().Get()*scale, j["kd"], rtol=1.e-6)
            np.testing.assert_allclose(drive.GetTargetPositionAttr().Get()/scale + j["q"], j["target"])
            if j["limits"]:
                limits = [joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]
                np.testing.assert_allclose(np.array(limits)/scale+j["q"], j["limits"], atol=1.e-6)


@unittest.skipUnless(Usd is not None, "requires USD and PhysX USD schemas")
class LineUSD(unittest.TestCase):
    def test_dock_and_rework(self):
        for code in ("C01", "D05", "D06"):
            check_usd(compiled(code, 4), Path("."))


if __name__ == "__main__":
    unittest.main()
