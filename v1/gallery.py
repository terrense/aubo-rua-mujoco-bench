"""Render the first cart frame of each direct/fault replay and one co-grasp detail."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from cell import ITEMS, model_for, mj
from render import BG, WHITE, CARD, MUTED, TEAL, GOLD, txt


def frame(renderer, model, qpos, length, midair=False):
    data = mj.MjData(model)
    data.qpos[:] = qpos
    mj.mj_forward(model, data)
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.azimuth = 86 if midair else 79
    camera.elevation = -20 if midair else -57
    camera.distance = (1.15 if midair else .92) * length
    camera.lookat[:] = data.qpos[-7:-4]
    if midair:
        camera.lookat[2] += .025
    renderer.update_scene(data, camera=camera)
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
    return Image.fromarray(renderer.render()).resize((390, 212), Image.Resampling.LANCZOS)


def gallery(folder):
    board = Image.new("RGB", (1680, 1065), BG)
    draw = ImageDraw.Draw(board)
    txt(draw, (40, 54), "11 类递送物体", 40, WHITE, True)
    txt(draw, (1640, 53), "RoboTwin-OD    /    MuJoCo 实验回放", 26, TEAL, True, "rm")
    txt(draw, (40, 107), "小车料筐内的初始姿态，另附麦克风空中交接特写", 23, MUTED)
    txt(draw, (1640, 107), "各图独立取景，长度为仿真模型的长轴尺寸", 22, MUTED, False, "rm")
    col = 0
    for item in ITEMS:
        key = item["object_id"]
        with np.load(folder / "motion" / (key + "__direct__fault.npz")) as z:
            poses, flags, times = z["qpos"], z["flags"], z["time"]
        model = model_for(item)
        length = item["extents"][0]
        with mj.Renderer(model, 424, 780) as renderer:
            x, y = 39 + 404 * (col % 4), 151 + (col // 4) * 302
            is_mic = key == "018_microphone"
            width = 794 if is_mic else 390
            draw.rounded_rectangle((x, y, x + width - 1, y + 284), 10, CARD)
            framing = max(length, item["extents"][1]*2.7)
            board.paste(frame(renderer, model, poses[0], framing), (x, y))
            txt(draw, (x + 15, y + 249), key[:3], 23, TEAL, True)
            txt(draw, (x + 82, y + 249), item["label"], 26, WHITE, True)
            txt(draw, (x + 373, y + 249), f"{length*1000:.0f} mm", 21, MUTED, False, "rm")
            col += 1
            if is_mic:
                both = np.flatnonzero((flags[:, 0] > 0) & (flags[:, 1] > 0) & (flags[:, 2] == 0))
                if not len(both):
                    raise ValueError("Microphone co-grasp frame missing")
                idx = both[len(both) // 2]
                board.paste(frame(renderer, model, poses[idx], length, True), (x + 404, y))
                txt(draw, (x + 421, y + 249), "麦克风 · 双臂共持", 24, GOLD, True)
                txt(draw, (x + 778, y + 249), f"{times[idx]:.2f} s", 21, MUTED, False, "rm")
                col += 1
    if col != 12:
        raise ValueError("Expected 11 object categories and a microphone detail")
    board.save(folder / "objects.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    gallery(parser.parse_args().folder)
