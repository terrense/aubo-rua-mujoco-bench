"""RTX footage from saved Stage 3 PhysX joint positions. No physics replay.

Run from the repository root with the Isaac Python interpreter:
python -B -m factorybench.film --cpu-python CPU_PYTHON --run runs/active
  --pack runs/first48 --out runs/film --tasks B01 D01 --fps 10

The CPU interpreter only unpacks compiled geometry and evaluates FK. Each
rendered frame corresponds to one original 500 Hz sample. Nothing is tweened.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from . import DT, ROOT

LINKS = ROOT / "handoff/rig_data/links.npz"
VIEWS = {"cut": "film", "wide": "wide", "detail": "detail"}
SOURCE = "Saved PhysX GPU trajectory | Isaac RTX re-render | not a task grade"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)


def sample_indices(count, fps):
    # Index zero is the first completed integration step, t = 2 ms.
    require(count > 0 and 1 <= fps <= 500, "invalid count or fps")
    return [(i * 500) // fps for i in range((count * fps + 499) // 500)]


def arm_mesh(g):
    m = re.fullmatch(r"(i10H|i5H)_link([0-6])", g["name"])
    if m and g["kind"] == "mesh":
        return f"a{int(m[1]=='i5H')}l{m[2]}"
    return None


def sample_poses(model, q, frames):
    """mj_kinematics computes link frames only. Never step or integrate."""
    import mujoco as mj
    import numpy as np
    require(q.ndim == 2 and q.shape[1] == model.nq and q.dtype.kind == "f"
            and np.isfinite(q).all(), "invalid q track")
    for j in range(model.njnt):
        if model.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
            k = model.jnt_qposadr[j] + 3
            require(np.allclose(np.linalg.norm(q[:, k:k+4], axis=1), 1, atol=1.e-4),
                    "invalid free joint quaternion")
    d = mj.MjData(model)
    poses = np.empty((len(frames), model.nbody, 7), dtype=np.float64)
    for i, frame in enumerate(frames):
        d.qpos[:] = q[frame]
        mj.mj_kinematics(model, d)
        poses[i, :, :3] = d.xpos
        poses[i, :, 3:] = d.xquat
    require(np.isfinite(poses).all() and np.allclose(np.linalg.norm(poses[:, :, 3:], axis=2), 1,
            atol=1.e-5), "invalid world pose")
    return poses


def pad_center(body, track):
    import numpy as np
    pad = next((g for g in body["geoms"] if g["name"].endswith("_pad")), None)
    local = np.array(pad["xyz"] if pad else [0., 0., .1675])
    v = track[:, 4:7]
    cross = np.cross(v, local)
    return track[:, :3] + local + 2 * (track[:, 3:4] * cross + np.cross(v, cross))


def camera_plan(scene, poses, fps):
    """Compose shots from recorded poses, independent of any success or label."""
    import numpy as np
    ids = {b["name"]: b["id"] for b in scene["bodies"]}
    family = scene["code"][0]
    mobile = family in "CD"
    def jaws(prefix):
        js = [ids[prefix + "_jaw" + str(i)] for i in (0, 1)]
        return np.mean([pad_center(scene["bodies"][j], poses[:, j]) for j in js], axis=0)
    left = jaws("i10H")
    right = jaws("i5H") if "i5H_jaw0" in ids else np.full_like(left,1.e3)
    # Select the workpiece nearest the active jaws for multi-object workcells.
    parts = [b["id"] for b in scene["bodies"][1:] if not b["name"].startswith(
             ("i10H_", "i5H_", "agv", "carrier", "push", "spring_lid", "cover"))]
    if "payload" in ids and family != "F":
        parts = [ids["payload"]]
    require(parts, "no workpiece for framing")
    centers = poses[:, parts, :3]
    distance = lambda x: np.linalg.norm(x, axis=-1)
    nearest = np.minimum(distance(centers - left[:, None]), distance(centers - right[:, None]))
    obj = centers[np.arange(len(poses)), np.argmin(nearest, axis=1)]
    close_l, close_r = distance(left-obj) < .135, distance(right-obj) < .135
    both = close_l & close_r
    # Only the lens target is smoothed, never a recorded body transform.
    focus = obj.copy()
    if family in "AHGEF":
        focus = .55*obj + .45*np.where((distance(left-obj) < distance(right-obj))[:,None], left, right)
    if mobile:
        # Capture hand operations even while the payload is waiting on the tray.
        buttons = [i for n, i in ids.items() if n.startswith("push")]
        if buttons:
            caps = poses[:, buttons, :3]
            for hand in (left, right):
                on_switch = (distance(caps-hand[:,None]).min(axis=1) < .105) & ~(close_l | close_r)
                focus[on_switch] = hand[on_switch]
    radius = max(1, round(.20*fps))
    target = np.stack([focus[max(i-radius,0):i+radius+1].mean(axis=0) for i in range(len(poses))])
    if mobile:
        wide = (-1.42, -2.76, 5.65, -1.42, -.77, .53, 24.)
        station = (-.27, -2.76, 2.17, -.16, -.02, .85, 31.)
    else:
        wide = (-.30, -3.01, 1.85, -.105, .06, .84, 37.)
        station = wide
    lens, detail, shot = [], [], []
    for i, (x,y,z) in enumerate(target):
        arm_near = close_l[i] or close_r[i]
        if mobile:
            blend = float(np.clip(max(-x-1.18,-y-.64)/.58,0.,1.))
            blend = blend*blend*(3-2*blend)
            offset = ((1.-blend)*.32*math.tanh(x/.19)+blend*.12, -.74-.13*blend, .75+.63*blend)
            focal = 43.-9.*blend
        elif family == "B":
            offset = (.2*math.tanh(4*x), -.67, .33)
            focal = 49.
        else:
            offset = (-.24, -.92, .66)
            focal = 39.
        ex, ey, ez = np.array(offset) + [x, y, z]
        if mobile:
            ex, ey = np.clip(ex, -3.84, 2.8), np.clip(ey, -2.79, 2.76)
        detail.append([ex, ey, ez, x, y, z+.038, focal])
        # Separate establishing views and detail shots. Retain dropped articles.
        travel = mobile and (x < -1.45 or y < -.9)
        edge = min(i, len(poses)-1-i)/fps
        mode = 0 if edge < .7 else (1 if travel else 2)
        if edge >= .7 and (arm_near or (family == "B" and abs(x) < .25) or
                          (not travel and (i/fps) % 6 < 3.0)):
            mode = 3
        if shot and mode != shot[-1] and edge >= .7 and not both[i]:
            if i - last_cut < fps*1.05:
                mode = shot[-1]
        if not shot or mode != shot[-1]:
            last_cut = i
        shot.append(mode)
        lens.append(detail[-1] if mode == 3 else (station if mode == 2 else wide))
    focus_idx = np.flatnonzero(both)
    if not len(focus_idx):
        focus_idx = np.flatnonzero(close_l | close_r)
    hero = int(focus_idx[len(focus_idx)//2]) if len(focus_idx) else len(poses)//2
    return dict(cut=np.array(lens), detail=np.array(detail), wide=np.tile(wide,(len(poses),1)),
                shot=np.array(shot,dtype=np.int16), hero=hero)


def prepare(a):
    import numpy as np
    from .compile import build
    from .reference import canonical_sha, engine
    from catalog import cases
    meta = read(a.pack/"manifest.json")
    require(not meta["audit_only"] and meta["format"] == "rua-factorybench/paired-0.2", "not a scene pack")
    refs = {item["case_id"]: item["sha256"] for item in meta["starts"]}
    require(len(refs) == len(meta["starts"]), "duplicate scene in pack")
    expected = {r["code"] for r in cases(layout=0,seed=1000)}
    for code in a.tasks:
        require(code in expected, "unknown task")
        path = a.run / code / "physics.npz"
        data_hash = digest(path)
        with np.load(path, allow_pickle=False) as z:
            q = z["q"]
            if "dt" in z:
                require(math.isclose(float(z["dt"].item()), DT, abs_tol=1.e-9), "expected 500 Hz")
        require(digest(path)==data_hash, "trajectory changed while reading")
        case_id = code + "/L0-1000"
        scene = read(a.pack / (code+"-L0-1000.json"))
        spec, _ = build((code,0,1000))
        require(canonical_sha(spec)==canonical_sha(scene)==refs[case_id], "scene pairing mismatch")
        input_path = path.parent/"input.json"
        env_path = a.run/"backend.json"
        end_path = path.parent/"end.json"
        if input_path.exists():
            src = read(input_path)
            require(src["case_id"]==case_id and src["sha256"]==refs[case_id],"mismatched simulation input")
        if end_path.exists():
            require(read(end_path)["steps"]==len(q),"trace length differs from run metadata")
        if env_path.exists():
            report = read(env_path)
            require(report["dynamics"] and report["pipeline"] and report["device"].startswith("cuda")
                    and math.isclose(report["dt_s"],DT,abs_tol=1.e-8) and code in report["tasks"],
                    "simulation backend mismatch")
        model = engine(code).model(code,0,1000)
        require([model.body(i).name for i in range(model.nbody)] ==
                [b["name"] for b in scene["bodies"]], "body order")
        frames = sample_indices(len(q),a.fps)
        poses = sample_poses(model, q, frames)
        plans = camera_plan(scene, poses, a.fps)
        out = a.out / code
        out.mkdir(exist_ok=False)
        np.savez_compressed(out/"poses.npz", xyz_wxyz=poses, indices=frames, **plans)
        info = dict(case_id=case_id, source=SOURCE, physics_sha256=data_hash,
                    scene_sha256=refs[case_id], links_sha256=digest(LINKS), pose_sha256=digest(out/"poses.npz"),
                    dt_s=DT, physics_samples=len(q), frames=len(frames), fps=a.fps,
                    frame_time_s="(indices + 1) * 0.002", video_time_s="frame_index / fps",
                    body_names=[b["name"] for b in scene["bodies"]], hero_frame=plans["hero"],
                    camera="per frame [eye_xyz, target_xyz, focal_mm] in poses.npz",
                    views=a.views, width=a.width, height=a.width*9//16,
                    method="MuJoCo FK from measured q only, no dynamics or interpolation",
                    appearance="arm link DAE cache, compiled visual geometry, illustrative PBR and lighting",
                    task_grade=None, run_metadata_sha256={p.name:digest(p) for p in
                          (input_path,env_path,end_path) if p.exists()})
        save(out/"source.json",info)
        print("POSES",case_id,len(frames),flush=True)


def encoder(folder, view):
    """CPU subprocess. Read one tightly packed RGB frame per recorded sample."""
    import imageio_ffmpeg
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    info = read(folder/"source.json")
    with np.load(folder/"poses.npz", allow_pickle=False) as z:
        ticks = z["indices"]+1
    w,h = info["width"],info["height"]
    movie = folder/(VIEWS[view]+".mp4")
    require(not movie.exists(), "existing movie")
    size = max(12, round(w/77))
    fonts = [Path(os.environ.get("WINDIR", "C:/Windows"))/"Fonts/consola.ttf",
             Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")]
    font = next((ImageFont.truetype(str(p), size) for p in fonts if p.is_file()), None)
    if font is None:
        font = ImageFont.load_default(size=size)
    stream = imageio_ffmpeg.write_frames(str(movie), (w,h), fps=info["fps"],
            codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1,
            quality=None, output_params=["-preset","veryfast","-crf","16","-movflags","+faststart"])
    stream.send(None)
    try:
        for i,tick in enumerate(ticks):
            raw = sys.stdin.buffer.read(w*h*3)
            require(len(raw)==w*h*3, "truncated RTX stream")
            image = Image.frombytes("RGB",(w,h),raw)
            overlay = ImageDraw.Draw(image,"RGBA")
            px = max(8,size//2)
            title = info["case_id"]+"   |   PhysX GPU trace  /  RTX re-render"
            stamp = f"t = {tick*DT:07.3f} s"
            for text,right in [(title,False),(stamp,True)]:
                width = math.ceil(overlay.textlength(text,font=font))+px*2
                x = w-width-px if right else px
                y = h - size - px*3
                overlay.rounded_rectangle((x,y,x+width,h-px),radius=4,fill=(9,22,32,210))
                overlay.text((x+px,y+px-2),text,font=font,fill=(229,242,248,255))
            if i == info["hero_frame"]:
                image.save(folder/(VIEWS[view]+".png"))
                if view == info["views"][0]:
                    image.save(folder/"frame.png")
            stream.send(image.tobytes())
        require(not sys.stdin.buffer.read(1), "surplus frames")
    finally:
        stream.close()
    count,_ = imageio_ffmpeg.count_frames_and_secs(str(movie))
    require(count == len(ticks), "encoded frame count mismatch")


class Look:
    """Visual-only station. Body transforms are absolute and have no physics APIs."""
    def __init__(self, stage, pack):
        self.stage, self.pack = stage, pack
        self.materials = {}
        self.links = np.load(LINKS, allow_pickle=False)
        for path in ("/Film", "/Film/Materials", "/Film/Shop", "/Film/Lights"):
            UsdGeom.Xform.Define(stage, path)
        self.shop()

    def material(self, color, rough=.42, metal=.12, opacity=1.):
        key = tuple(map(float,color)), rough, metal, opacity
        if key not in self.materials:
            path = "/Film/Materials/M%d"%len(self.materials)
            surf = UsdShade.Shader.Define(self.stage,path+"/surface")
            surf.CreateIdAttr("UsdPreviewSurface")
            surf.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(usd.vec(color))
            for name,val in (("roughness",rough),("metallic",metal),("opacity",opacity)):
                surf.CreateInput(name,Sdf.ValueTypeNames.Float).Set(float(val))
            surf.CreateOutput("surface",Sdf.ValueTypeNames.Token)
            mat = UsdShade.Material.Define(self.stage,path)
            mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(),"surface")
            self.materials[key] = mat
        return self.materials[key]

    def bind(self, prim, color, rough=.42, metal=.12, opacity=1.):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.material(color,rough,metal,opacity))

    def shop(self):
        stage = self.stage
        sky = UsdLux.DomeLight.Define(stage,"/Film/Lights/Sky")
        sky.CreateColorAttr(usd.vec([.78,.86,1.]))
        sky.CreateIntensityAttr(465.)
        panels = (
            ((-.14,-.92,1.04),(-.08,.02,.84),(.75,.22),1460.,(1.,.95,.88)),
            ((-1.15,-1.30,2.79),(-.27,.05,.69),(1.75,.89),2200.,(1.,.936,.84)),
            ((.22,-1.65,1.68),(.03,0.,.82),(2.1,.63),1320.,(.97,.986,1.)),
            ((1.62,.05,2.39),(.17,.13,.98),(1.45,.81),1420.,(.75,.91,1.)),
            ((.05,1.54,2.48),(-.09,.11,.81),(2.2,.48),2020.,(.84,.94,1.)),
            ((-2.84,-1.28,3.35),(-2.74,-1.38,.47),(1.73,1.11),1520.,(.91,.94,1.)))
        for i,(eye,aim,wh,power,tint) in enumerate(panels):
            panel = UsdLux.RectLight.Define(stage,"/Film/Lights/Panel%d"%i)
            panel.AddTransformOp().Set(view_matrix(eye,aim))
            panel.CreateWidthAttr(wh[0])
            panel.CreateHeightAttr(wh[1])
            panel.CreateIntensityAttr(power)
            panel.CreateColorAttr(usd.vec(tint))
        # Factory fixtures beyond the workcell. Thin floor paint is display only.
        ink = (.05,.088,.128)
        lathe = (.20,.273,.329)
        trim = (.40,.48,.54)
        teal = (.025,.45,.46)
        amber = (.94,.53,.065)
        seq = 0
        def box(p, size, color, metal=.24):
            nonlocal seq
            seq += 1
            cube = UsdGeom.Cube.Define(stage,f"/Film/Shop/p{seq}")
            cube.CreateSizeAttr(1.)
            cube.AddTranslateOp().Set(Gf.Vec3d(*map(float,p)))
            cube.AddScaleOp().Set(usd.vec(size))
            self.bind(cube.GetPrim(),color,.49,metal)
        box((0,3.33,2.5),(11.8,.10,5.),(.64,.71,.77))
        for x in range(-5,6):
            box((x,3.255,2.4),(.037,.052,4.8),trim,.72)
            box((x,3.225,1.75),(.89,.037,.84),(.16,.26,.33),.58)
            box((x,3.193,1.75),(.84,.03,.79),(.31,.48,.57),.63)
            box((x,3.16,1.75),(.018,.045,.83),trim,.75)
            box((x,3.19,1.27),(.92,.12,.05),ink)
        box((0,3.24,.48),(11.8,.07,.96),ink)
        box((0,3.19,.944),(11.8,.012,.05),teal)
        for x in (-2.05,1.96):
            box((x,2.12,.56),(.74,.48,1.12),lathe)
            for z in np.arange(.23,1.06,.16):
                box((x,1.87,z),(.66,.03,.142),(.33,.42,.47))
                box((x,1.843,z+.035),(.34,.025,.018),ink)
            box((x,2.12,1.14),(.8,.50,.04),trim)
        for i in range(-5,6):
            box((i+.42,0,.00005),(.003,11.,.0001),(.16,.21,.24),.02)
            box((0,i+.32,.00005),(11.,.003,.0001),(.16,.21,.24),.02)
        for y in (-.91,1.03):
            box((-.14,y,.00014),(2.56,.031,.00015),amber,.03)
            box((-.14,y+.04,.00014),(2.56,.012,.00015),ink,.03)

    def arm(self, path, key):
        paints = [(.055,.092,.129) if key[-1] in "06" else (.69,.745,.79),
                  (.015,.208,.647) if key[1]=="0" else (.97,.19,.024)]
        for i, color in enumerate(paints):
            k = key+"v"+str(i)
            if k not in self.links:
                require(i!=0, "missing arm visual "+k)
                continue
            data = self.links[k]
            mesh = UsdGeom.Mesh.Define(self.stage,path+"v"+str(i))
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(data[:,:3],dtype="f4")))
            mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(data[:,3:],dtype="f4")))
            mesh.SetNormalsInterpolation("vertex")
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(data)//3,3,dtype="i4")))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(data),dtype="i4")))
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateDisplayColorAttr([usd.vec(color)])
            self.bind(mesh.GetPrim(),color,.31,.26)

    def microphone(self, prim, g):
        # Material subsets on the real mesh only. No surrogate shell or pose edits.
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get(),float)
        tri = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
        # Split only the grille faces in their own planes for woven material
        # shading. Barycentric subdivision preserves every measured facet.
        local = pts @ usd.rotation(g).T + g["xyz"]
        grille = local[tri,0].max(axis=1) < -.038
        n = 9
        uv = []
        for i in range(n):
            for j in range(n-i):
                uv.append(((i,j),(i+1,j),(i,j+1)))
                if i+j+1<n:
                    uv.append(((i+1,j),(i+1,j+1),(i,j+1)))
        uv=np.asarray(uv).reshape(-1,2)/n
        bary=np.column_stack((1.-uv.sum(axis=1),uv))
        fine=(bary @ pts[tri[grille]]).reshape(-1,3)
        whole=np.vstack((pts[tri[~grille]].reshape(-1,3),fine))
        expanded=whole.reshape(-1,3,3)
        normals=np.cross(expanded[:,1]-expanded[:,0],expanded[:,2]-expanded[:,0])
        normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1.e-15)
        with Sdf.ChangeBlock():
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(whole.astype("f4")))
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.arange(len(whole),dtype="i4")))
            mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(expanded),3,dtype="i4")))
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.repeat(normals.astype("f4"),3,axis=0)))
        mesh.SetNormalsInterpolation("vertex")
        x,y,z = (expanded.mean(axis=1) @ usd.rotation(g).T + g["xyz"]).T
        angle=np.arctan2(z,y)*28/math.pi
        weave=np.maximum(np.cos(2*math.pi*(angle+x/.0034)),np.cos(2*math.pi*(angle-x/.0034)))
        head=x<-.043
        bands = [
            (head & (weave>.38), (.54,.59,.64),.34,.74),
            (head & (weave<=.38), (.108,.14,.17),.52,.46),
            ((x>=-.043)&(x<-.022), (.17,.205,.25),.28,.67),
            ((x>=-.022)&(x<-.014), (.56,.62,.68),.26,.71),
            (x>.062, (.13,.16,.20),.32,.64)]
        self.bind(prim,(.048,.07,.095),.39,.28)
        for i,(mask,color,rough,metal) in enumerate(bands):
            ix = np.flatnonzero(mask).astype("i4")
            if len(ix):
                subset = UsdGeom.Subset.Define(self.stage,prim.GetPath().AppendChild("band%d"%i))
                subset.CreateElementTypeAttr("face")
                subset.CreateFamilyNameAttr("materialBind")
                subset.CreateIndicesAttr(Vt.IntArray.FromNumpy(ix))
                self.bind(subset.GetPrim(),color,rough,metal)

    def station(self, scene, refresh=None):
        # Do not alias Hydra's old mesh buffer or mutate a cached prim type.
        # Let the renderer retire the old station before adding the next one.
        self.ops = []
        if getattr(self, "station_path", None):
            self.stage.RemovePrim(self.station_path)
            if refresh is not None:
                refresh()
                refresh()
        self.serial = getattr(self,"serial",0)+1
        root = f"/Film/Station_{self.serial:03d}_{scene['code']}"
        self.station_path = root
        UsdGeom.Xform.Define(self.stage,root)
        self.ops = []
        for b in scene["bodies"]:
            path = root+"/B"+str(b["id"])
            xf = UsdGeom.Xform.Define(self.stage,path)
            self.ops.append((xf.AddTranslateOp(), xf.AddOrientOp()))
            for g in b["geoms"]:
                if g["rgba"][3] <= 0:
                    continue
                name = g["name"]
                stem = path+"/G"+str(g["id"])
                key = arm_mesh(g)
                if key:
                    # Compiled mesh geoms use MuJoCo's mesh centroid offset.
                    # DAE vertices are already in the URDF link's body frame.
                    self.arm(stem,key)
                    continue
                prim = usd.geo(self.stage,stem,g,self.pack)
                color, alpha = g["rgba"][:3], g["rgba"][3]
                if name=="render_item" and b["name"]=="payload" and (
                    abs(b["mass"]-.062)<1.e-5 or g.get("mesh")==
                    "9d15aeff5fec95e395fd7836e084b5f2440fffdf409766b034fcf7e10bc771d6") :
                    self.microphone(prim,g)
                elif g["kind"]=="plane":
                    self.bind(prim,(.29,.35,.395),.61,.085)
                elif "_jaw" in b["name"]:
                    if name.endswith("_pad"):
                        self.bind(prim,(.027,.035,.044),.73,0.)
                    else:
                        self.bind(prim,(.47,.51,.57),.24,.86)
                elif b["name"].endswith("_tool"):
                    self.bind(prim,(.112,.157,.21),.34,.48)
                elif name.startswith("table_") or name=="cart":
                    self.bind(prim,np.multiply(color,.84),.58,.09)
                elif alpha < 1:
                    self.bind(prim,color,.22,.06,float(alpha))
                elif name.startswith("rib"):
                    self.bind(prim,color,.31,.76)
                else:
                    self.bind(prim,color,.49,.12)

    def move(self, sample):
        for (t,q), xyzq in zip(self.ops,sample):
            t.Set(Gf.Vec3d(*map(float,xyzq[:3])))
            q.Set(usd.quat(xyzq[3:]))


def view_matrix(eye, aim):
    return Gf.Matrix4d(1).SetLookAt(Gf.Vec3d(*map(float,eye)), Gf.Vec3d(*map(float,aim)),
                                   Gf.Vec3d(0,0,1)).GetInverse()


def render(a, app, env):
    global np, usd, UsdGeom, UsdShade, UsdLux, Gf, Sdf, Vt
    import numpy as np
    import carb
    import omni.replicator.core as rep
    from pxr import UsdGeom, UsdShade, UsdLux, Gf, Sdf, Vt
    from isaacsim.core.api import World
    from . import usd

    settings = carb.settings.get_settings()
    settings.set_bool("/rtx/post/dlss/execModeEnabled",False)
    settings.set_int("/rtx/post/aa/op",0)
    settings.set_int("/rtx/directLighting/sampledLighting/samplesPerPixel",2)
    for opt in ("ambientOcclusion","shadows","reflections","indirectDiffuse"):
        settings.set_bool("/rtx/"+opt+"/enabled",True)
    world = World(stage_units_in_meters=1.)
    look = Look(world.stage,a.pack)
    cam = UsdGeom.Camera.Define(world.stage,"/Film/Camera")
    cam.CreateHorizontalApertureAttr(36.)
    cam.CreateVerticalApertureAttr(20.25)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.025,35.))
    cam.CreateFStopAttr(0.)
    camera_op = cam.AddTransformOp()
    focal = cam.CreateFocalLengthAttr(38.)
    width,height = a.width,a.width*9//16
    target = rep.create.render_product("/Film/Camera",(width,height))
    sensor = rep.AnnotatorRegistry.get_annotator("rgb",device="cpu",do_array_copy=True)
    sensor.attach([target])
    world.reset()
    for code in a.tasks:
        folder = a.out/code
        meta = read(folder/"source.json")
        scene = read(a.pack/(code+"-L0-1000.json"))
        require(digest(folder/"poses.npz")==meta["pose_sha256"] and
                digest(a.run/code/"physics.npz")==meta["physics_sha256"] and
                digest(LINKS)==meta["links_sha256"], "pairing changed after FK")
        scene_id=hashlib.sha256(json.dumps(scene,ensure_ascii=False,sort_keys=True,
                                separators=(",",":"),allow_nan=False).encode()).hexdigest()
        require(scene_id==meta["scene_sha256"],"pack changed after FK")
        with np.load(folder/"poses.npz",allow_pickle=False) as z:
            poses = z["xyz_wxyz"]
            camera = {name:z[name] for name in a.views}
        look.station(scene, world.render)
        require(poses.shape==(meta["frames"],len(look.ops),7),"frame or body count")
        movies={}
        print("STATION",code,len(poses),flush=True)
        for view in a.views:
            worker = [str(a.cpu_python),"-B","-m","factorybench.film","--encode",str(folder),view]
            process = subprocess.Popen(worker,stdin=subprocess.PIPE,cwd=ROOT,env=env)
            last = None
            try:
                for j,(sample, lens) in enumerate(zip(poses,camera[view])):
                    look.move(sample)
                    camera_op.Set(view_matrix(lens[:3],lens[3:6]))
                    focal.Set(float(lens[6]))
                    cut = last is not None and np.linalg.norm(lens[:3]-last[:3])>.32
                    for _ in range(24 if last is None else max(a.samples,4) if cut else a.samples):
                        world.render()
                    image = np.asarray(sensor.get_data())[:,:,:3]
                    require(image.shape==(height,width,3) and image.dtype==np.uint8 and
                            image[::12,::12].std()>1., "empty or malformed RTX data")
                    process.stdin.write(image.tobytes())
                    last = lens
                    if j%100==0:
                        print("FRAME",code,view,j,flush=True)
                process.stdin.close()
                require(process.wait(timeout=150)==0,"encoder failed")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
            video = folder/(VIEWS[view]+".mp4")
            movies[video.name] = digest(video)
        save(folder/"manifest.json",dict(**meta,movies=movies,poster_sha256=digest(folder/"frame.png"),
                    renderer="Isaac Sim RTX", repetitions_per_pose=a.samples,
                    pipeline="Recorded poses only, no simulation stepping or external control"))
        print("FILM",code,movies,flush=True)
    look.links.close()
    print("RTX_COMPLETE",len(a.tasks),flush=True)


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cpu-python", type=Path, required=True)
    p.add_argument("--pack", type=Path, default=Path("runs/first48"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", default=["B01","D01"],help="task codes or ALL")
    p.add_argument("--views", nargs="+", choices=tuple(VIEWS), default=["cut"])
    p.add_argument("--fps",type=int,default=10,help="native 500 Hz sample selection")
    p.add_argument("--width",type=int,default=1280,help="16:9 image width, multiple of 32")
    p.add_argument("--samples",type=int,default=2,help="RTX refreshes per recorded pose")
    p.add_argument("--prepare-only",action="store_true",help="validate pack and compute FK without Kit")
    a=p.parse_args(argv)
    if a.tasks==["ALL"]:
        from catalog import tasks
        a.tasks=[x["code"] for x in tasks()]
    if (len(set(a.tasks))!=len(a.tasks) or len(set(a.views))!=len(a.views) or
            not all(re.fullmatch("[A-H]0[1-6]",t) for t in a.tasks) or
            not 1<=a.fps<=500 or not 1<=a.samples<=32 or a.width%32 or not 640<=a.width<=3840):
        p.error("invalid or duplicate task, view, fps, samples or size")
    for k in ("out","run","pack","cpu_python"):
        setattr(a,k,getattr(a,k).resolve())
    return a


def main():
    if len(sys.argv)==4 and sys.argv[1]=="--encode":
        encoder(Path(sys.argv[2]),sys.argv[3])
        return
    a=arguments(sys.argv[1:])
    if a.prepare_only and Path(sys.executable).resolve()==a.cpu_python:
        a.out.mkdir(parents=True,exist_ok=False)
        prepare(a)
        return
    if not a.prepare_only:
        require(os.environ.get("OMNI_KIT_ACCEPT_EULA")=="YES","confirm the Isaac Sim license first")
    env=os.environ.copy()
    cmd=[str(a.cpu_python),"-B","-m","factorybench.film","--prepare-only",
         "--cpu-python",str(a.cpu_python),"--pack",str(a.pack),"--run",str(a.run),
         "--out",str(a.out),"--tasks",*a.tasks,"--views",*a.views,
         "--fps",str(a.fps),"--width",str(a.width),"--samples",str(a.samples)]
    subprocess.run(cmd,cwd=ROOT,env=env,check=True)
    if a.prepare_only:
        return
    sys.argv=sys.argv[:1]
    from isaaclab.app import AppLauncher
    launcher=AppLauncher(headless=True,device="cuda:0",enable_cameras=True)
    try:
        render(a,launcher.app,env)
    finally:
        launcher.app.close()


if __name__=="__main__":
    main()
