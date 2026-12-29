"""Live A01 overhead RGB sensor for an initialized native Isaac station.

Set ENABLE_CAMERAS=1 in the Kit worker before constructing Native. Only the
trusted runner calls this module. Expose just rgb.png and calibration.json.
The RGB-only render loop follows factorybench/film.py at Isaac d9903ac6.
"""
import json
from pathlib import Path

import numpy as np

WIDTH, HEIGHT = 960, 720
EYE = (-.22, 0., 1.97)
VFOV_DEG = 55.
APERTURE_MM = 36., 27.
FOCAL_MM = .5 * APERTURE_MM[1] / np.tan(.5 * np.deg2rad(VFOV_DEG))


def _calibration(bodies):
    """Static, public station frames only. Dynamic geometry never sets the lens."""
    f = .5 * HEIGHT / np.tan(.5 * np.deg2rad(VFOV_DEG))
    K = np.array([[f, 0., .5 * (WIDTH-1)], [0., f, .5 * (HEIGHT-1)], [0., 0., 1.]])
    # USD +X right, +Y up, -Z forward to OpenCV +X right, +Y down, +Z forward.
    T = np.diag([1., -1., -1., 1.])
    T[:3, 3] = EYE
    bases = {}
    for name in ("i10H_base_link", "i5H_base_link"):
        base = next(b for b in bodies if b["name"] == name)
        if (base["parent"] != 0 or base["joints"]
                or not np.allclose(base["quat"], [1., 0., 0., 0.])):
            raise ValueError("expected a fixed, unrotated AUBO base")
        pose = np.eye(4)
        pose[:3, 3] = base["xyz"]
        bases[name] = pose.tolist()
    world = next(b for b in bodies if b["id"] == 0)
    bench = next(g for g in world["geoms"] if g["name"] == "bench")
    if bench["kind"] != "box" or not np.allclose(bench["quat"], [1., 0., 0., 0.]):
        raise ValueError("expected a horizontal static bench")
    public = dict(profile="A01-overhead-rgb-v1", source="native optical sensor",
                  renderer="Isaac Sim RTX", camera_id="overhead", width=WIDTH, height=HEIGHT,
                  format="RGB8", projection="pinhole", distortion="none",
                  pixels="centres, top-left (0,0)", frame="OpenCV: +X right, +Y down, +Z forward",
                  units="m", K=K.tolist(), world_T_camera=T.tolist(),
                  table_z_m=float(bench["xyz"][2] + bench["size"][2]), world_T_base=bases)
    return K, T, public


def _rgb(world, offset, K):
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom, UsdLux

    stage = world.stage
    path = "/FactoryBenchOverhead"
    if stage.GetPrimAtPath(path).IsValid():
        raise RuntimeError("overhead sensor path already in use")
    UsdGeom.Xform.Define(stage, path)
    try:
        camera = UsdGeom.Camera.Define(stage, path + "/Camera")
        camera.CreateProjectionAttr(UsdGeom.Tokens.perspective)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.025, 4.))
        camera.CreateFStopAttr(0.)
        camera.AddTranslateOp().Set(Gf.Vec3d(*map(float, np.asarray(EYE) + offset)))
        h = camera.CreateHorizontalApertureAttr(APERTURE_MM[0]).Get()
        v = camera.CreateVerticalApertureAttr(APERTURE_MM[1]).Get()
        f = camera.CreateFocalLengthAttr(float(FOCAL_MM)).Get()
        if not np.allclose([WIDTH*f/h, HEIGHT*f/v], [K[0,0], K[1,1]], rtol=0., atol=1e-4):
            raise RuntimeError("USD camera intrinsics mismatch")
        # Neutral illumination shared by every seed. No object-specific shaders.
        sky = UsdLux.DomeLight.Define(stage, path + "/Sky")
        sky.CreateIntensityAttr(650.)
        key = UsdLux.DistantLight.Define(stage, path + "/Key")
        key.CreateIntensityAttr(850.)
        key.CreateAngleAttr(5.)
        key.AddRotateXYZOp().Set(Gf.Vec3f(24., -16., 0.))
        product = rep.create.render_product(path + "/Camera", (WIDTH, HEIGHT),
                                            force_new=True, render_vars=["LdrColor"])
        try:
            sensor = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu", do_array_copy=True)
            sensor.attach([product])
            try:
                # World.render flushes GPU transforms to Fabric and runs an app
                # update with /app/player/playSimulations disabled.
                for _ in range(24):
                    world.render()
                image = np.asarray(sensor.get_data())
                if (image.shape not in ((HEIGHT, WIDTH, 4), (HEIGHT, WIDTH, 3))
                        or image.dtype != np.uint8 or image[::12, ::12, :3].std() <= 1.):
                    raise RuntimeError("empty or malformed RTX RGB frame")
                return image[..., :3].copy()
            finally:
                # Replicator 1.12 converts a single texture but not list members.
                sensor.detach([product.path])
        finally:
            product.destroy()
    finally:
        stage.RemovePrim(path)


def capture(native, output):
    """Return RGB8, K, world_T_camera, public calibration without stepping physics."""
    from PIL import Image

    root = Path(output)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("sensor exchange must be a dedicated empty directory")
    sim, station = native._sim, native.station
    if station.code != "A01" or len(sim.cells) != 1 or sim.cells[0] is not station:
        raise ValueError("overhead RGB requires a single A01 station")
    world = sim.world
    K, T, public = _calibration(station.bodies)

    def clock():
        return world.current_time_step_index, world.current_time, sim.ticks, native.observe()

    before = clock()
    rgb = _rgb(world, station.offset, K)
    if clock() != before:
        raise RuntimeError("physics advanced during optical readback")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "rgb.png").open("xb") as stream:
        Image.fromarray(rgb).save(stream, format="PNG")
    with (root / "calibration.json").open("x", encoding="utf-8") as stream:
        json.dump(public, stream, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")
    return rgb, K, T, public
