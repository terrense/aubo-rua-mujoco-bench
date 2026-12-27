"""Render the 100 real meshes from their glTF collision surfaces, without network access."""
import argparse
import os
from pathlib import Path

import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

from . import catalog, surface_mesh


def view(item, angle, size=260):
    p, f = surface_mesh(item["id"])
    rgba = ("0.37 0.78 0.81", "0.95 0.68 0.32", "0.44 0.68 0.98", "0.60 0.82 0.52")[int(item["id"][:3]) % 4]
    xml = f"""
    <mujoco>
      <visual>
        <headlight ambient=".52 .52 .52" diffuse=".55 .55 .55" specular=".10 .10 .10"/>
        <global offwidth="{size}" offheight="{size}" fovy="33"/>
      </visual>
      <asset>
        <mesh name="a" inertia="convex" vertex="{' '.join(map(str,p.flat))}" face="{' '.join(map(str,f.flat))}"/>
        <texture name="bg" type="skybox" builtin="flat" rgb1=".055 .14 .20" width="64" height="64"/>
      </asset>
      <worldbody>
        <light pos=".06 -.15 .15" dir="-.1 .1 -1" diffuse=".38 .38 .38"/>
        <geom name="shape" type="mesh" mesh="a" rgba="{rgba} 1"/>
      </worldbody>
    </mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = 0
    cam.azimuth = angle
    cam.elevation = -26
    cam.distance = .179
    with mj.Renderer(model, size, size) as renderer:
        renderer.update_scene(data, camera=cam)
        return Image.fromarray(renderer.render())


def build_sheet(out, font):
    canvas = Image.new("RGB", (1854, 1994), "#081725")
    title, label, number = (ImageFont.truetype(font, s) for s in (36, 20, 16))
    d = ImageDraw.Draw(canvas)
    d.text((28, 42), "ROBOTWIN-OD    /    100 个类别的实物网格", anchor="lm", font=title, fill="#9beccb")
    d.text((1827, 45), "MuJoCo   ·   单类单件   ·   最长边 68 mm   ·   展示色", anchor="rm", font=label, fill="#b7cfe2")
    for i, item in enumerate(catalog()):
        x, y = 18 + (i % 10) * 182, 86 + (i // 10) * 189
        pic = view(item, 66).resize((164, 164), Image.Resampling.LANCZOS)
        canvas.paste(pic, (x, y))
        d.rectangle((x, y, x + 163, y + 19), fill="#0e2433")
        d.text((x + 7, y + 9), item["id"][:3], font=number, anchor="lm", fill="#a9cbd8")
        d.text((x + 82, y + 170), item["label"], font=label, anchor="mm", fill="#eaf4fa")
    canvas.save(out, quality=93, subsampling=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--font", default=os.environ.get("RUA_FONT", "C:/Windows/Fonts/msyh.ttc"))
    args = p.parse_args()
    build_sheet(args.out, args.font)
