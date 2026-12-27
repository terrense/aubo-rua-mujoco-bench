"""轻量 MuJoCo 双臂交接示例。Python 3.11，numpy，mujoco==3.3.7。

python scara_demo.py                 以三个尺寸模板、两种方向测试六次
python scara_demo.py --case 1 --view 打开图形界面观看一次（本地使用）
python scara_demo.py --case 0 --rgb  每 50 ms 离屏渲染一帧 320x240 图像
python scara_demo.py --case 0 --csv example.csv   保存专家控制与物体位姿

这是独立的两台简化 SCARA 机械臂和水平夹爪，无需 RoboTwin。每臂有两个
旋转关节，一个竖直移动关节，一个腕部偏航关节以及两个指节移动关节。
夹爪经摩擦力持物。仅在初始时设置关节位置，没有吸附约束或改写方块位姿。
假设桌上无障碍，方块直立且与坐标轴对齐。接触事件用于演示流程，不代替
完整的承重判据、安全校验或真实机器人动力学校准。
"""
import argparse
import csv
import math
import time
from contextlib import ExitStack

import mujoco as mj
import numpy as np


def numbers(values):
    return " ".join(f"{x:.9g}" for x in values)


def scene(half, start, end):
    # 世界坐标 x 向右，z 向上。腕轴分别位于抓点外侧 10 cm，避免交接时相撞。
    bodies, motors = [], []
    for sign, label, tint in [(-1, "L", ".11 .42 .65"), (1, "R", ".87 .44 .14")]:
        fingers = ""
        for k, sy in enumerate([-1, 1]):
            fingers += f"""
            <body name="{label}f{k}" gravcomp="1">
              <joint name="{label}{4+k}" type="slide" axis="0 {sy} 0" damping="10"/>
              <geom name="{label}tip{k}" type="box" pos="{-sign*.055} 0 0"
                    size=".068 .006 .012" mass=".025" friction="1.15 .012 .0001" rgba=".18 .22 .28 1"/>
            </body>"""
        bodies.append(f"""
        <body pos="{sign*.53} -.13 0">
          <geom type="cylinder" pos="0 0 .2" size=".038 .20" rgba=".26 .30 .36 1"/>
          <body pos="0 0 .40" gravcomp="1">
            <joint name="{label}0"/>
            <geom type="capsule" fromto="0 0 0 .30 0 0" size=".022" mass=".32" rgba="{tint} 1"/>
            <body pos=".30 0 0" gravcomp="1">
              <joint name="{label}1"/>
              <geom type="capsule" fromto="0 0 0 .30 0 0" size=".018" mass=".24" rgba="{tint} 1"/>
              <body pos=".30 0 0" gravcomp="1">
                <joint name="{label}2" type="slide" axis="0 0 1" damping="85"/>
                <joint name="{label}3" armature=".002" damping="1.6"/>
                <geom type="cylinder" pos="0 0 .18" size=".012 .18" mass=".14" rgba=".48 .53 .62 1"/>
                <geom type="box" size=".015 .067 .018" mass=".08" rgba="{tint} 1"/>
                {fingers}
              </body>
            </body>
          </body>
        </body>""")
        for k, gain in enumerate([520, 390, 6800, 95, 1250, 1250]):
            motors.append(f'<position joint="{label}{k}" kp="{gain}"/>')
    xml = f"""<mujoco>
      <visual>
        <quality shadowsize="2048" offsamples="4"/>
        <headlight ambient=".46 .46 .48" diffuse=".40 .40 .40" specular=".16 .16 .16"/>
        <map znear=".01"/>
      </visual>
      <asset>
        <texture type="skybox" builtin="gradient" rgb1=".14 .21 .31" rgb2=".34 .45 .57" width="128" height="512"/>
        <texture name="tile" type="2d" builtin="checker" rgb1=".22 .29 .36" rgb2=".235 .31 .38" width="64" height="64"/>
        <material name="floor" texture="tile" texuniform="true" texrepeat="3 3"/>
      </asset>
      <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
      <default>
        <joint damping="9" armature=".001"/>
        <geom friction="1 .004 .0001" condim="4" solref=".005 1"/>
      </default>
      <worldbody>
        <light pos="-.3 -.6 1.7" dir=".1 .3 -1" diffuse=".47 .47 .47"/>
        <geom type="plane" size="0 0 .1" pos="0 0 -.062" material="floor"/>
        <camera name="front" pos="0 -1.35 .85" xyaxes="1 0 0 0 .44 .9" fovy="45"/>
        <geom name="table" type="box" size=".66 .43 .025" pos="0 0 -.025" rgba=".76 .79 .80 1"/>
        <geom type="box" size=".07 .07 .0002" pos="{numbers(end)} .0002"
              contype="0" conaffinity="0" rgba=".08 .48 .83 1"/>
        {''.join(bodies)}
        <body name="block" pos="{numbers(start)} {half[2]+.0001}">
          <freejoint/>
          <geom name="parcel" type="box" size="{numbers(half)}" mass=".14" rgba=".78 .15 .14 1"/>
        </body>
      </worldbody>
      <actuator>{''.join(motors)}</actuator>
    </mujoco>"""
    return mj.MjModel.from_xml_string(xml)


def ik(sign, pose):
    """末端抓取中心 (x,y,z) 和单指中心偏移量 → 关节位置。两连杆各 30 cm。"""
    x, y, z, opening = pose
    dx, dy = x + sign*.10 - sign*.53, y + .13
    elbow = sign * math.acos((dx*dx + dy*dy - .18)/.18)
    shoulder = math.atan2(dy, dx) - elbow/2
    return [shoulder, elbow, z-.4, -shoulder-elbow, opening, opening]


def rollout(case, options):
    # 奇数为右递左。改动这三项会重算上、下抓点及交接时的双臂位置。
    h = case // 2
    giver = -1 if case % 2 == 0 else 1
    half = [(.030, .030, .100), (.027, .024, .085), (.024, .026, .110)][h]
    start = (giver*(.19+.02*h), .015+.018*h)
    end = (-giver*(.23-.02*h), .056-.014*h)
    meet = (.015*(h-1), .022+.01*h)
    z, dz = half[2], .70*half[2]
    # 交接点指方块底面中心。保证底面离桌 8 cm。
    high, low = z+dz, z-dz
    wide, tight = .052, half[1]+.006-.005
    a = [start[0]+.10*giver, start[1], high, wide]
    b = [meet[0]-.19*giver, meet[1], low+.08, wide]
    sequence = []

    def go(seconds, first=None, second=None):
        nonlocal a, b
        a, b = first or a, second or b
        sequence.append((seconds, np.array(a+b, dtype=float)))

    go(.2)
    go(.65, [*start, high, wide])
    go(.25, [*start, high, tight])
    go(.25)
    go(.65, [*start, high+.08, tight])
    go(1.55, [*meet, high+.08, tight])
    go(.90, second=[*meet, low+.08, wide])
    go(.22, second=[*meet, low+.08, tight])
    go(.20)
    go(.22, [*meet, high+.08, wide])
    go(.8, [meet[0]+.19*giver, meet[1], high+.08, wide])
    go(1.55, second=[*end, low+.08, tight])
    go(.75, second=[*end, low, tight])
    go(.20, second=[*end, low, wide])
    go(.65, second=[end[0]-.095*giver, end[1], low, wide])
    go(1.5)  # 留出释放后消除摆动及验证连续稳定的时间
    model = scene(half, start, end)
    data = mj.MjData(model)
    dt = model.opt.timestep

    def action(pair):
        left, right = (pair[:4], pair[4:]) if giver < 0 else (pair[4:], pair[:4])
        return ik(-1, left) + ik(1, right)

    prev = sequence[0][1]
    data.qpos[:12] = action(prev)
    mj.mj_forward(model, data)
    obj = model.geom("parcel").id
    tips = [{model.geom(f"{arm}tip{i}").id for i in range(2)} for arm in ("L","R")]
    if giver == 1:
        tips.reverse()
    table = model.geom("table").id
    stage, count, images = 0, 0, 0
    invalid = False
    landed = False
    milestones = []
    with ExitStack() as stack:
        if options.view:
            from mujoco import viewer
            v = stack.enter_context(viewer.launch_passive(model, data))
            v.cam.lookat[:] = [0,0,.17]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.55, 90, -22
        if options.rgb:
            renderer = stack.enter_context(mj.Renderer(model, height=240, width=320))
        if options.csv:
            out = csv.writer(stack.enter_context(open(options.csv, "x", newline="")))
            out.writerow(["time_s"]+[f"ctrl_{i}" for i in range(12)]
                         +["x","y","z","qw","qx","qy","qz","giver","receiver","on_table","stage"])
        t0 = time.perf_counter()
        step = 0
        for seconds, target in sequence:
            n = round(seconds/dt)
            for i in range(n):
                s = (i+1)/n
                blend = s*s*s*(10+s*(-15+6*s))
                data.ctrl[:] = action(prev+(target-prev)*blend)
                mj.mj_step(model, data)
                step += 1
                touching = set()
                for c in data.contact:
                    if obj in c.geom and c.dist <= 0:
                        touching.add(int(c.geom1 if c.geom2 == obj else c.geom2))
                give, take = (g.issubset(touching) for g in tips)
                on_table = table in touching
                pos = data.qpos[-7:-4]
                lifted = pos[2] > z+.03 and not on_table
                # 连续共持等里程碑要求每爪双指同时接触。运动中个别指尖可短时
                # 离开物体，若物体脱离全部手指或在接收方确认前落桌，则为失败。
                if stage in (1,2) and (on_table or touching.isdisjoint(tips[0] | tips[1])):
                    invalid = True
                if stage == 3:
                    if not landed and not on_table and touching.isdisjoint(tips[1]):
                        invalid = True
                    landed = landed or on_table
                good = (give and not take and lifted, give and take and lifted,
                        take and not give and lifted, on_table and touching.isdisjoint(tips[0] | tips[1])
                        and np.linalg.norm(pos[:2]-end)<.025 and abs(pos[2]-z)<.003
                        and np.linalg.norm(data.qvel[-6:-3])<.02 and np.linalg.norm(data.qvel[-3:])<.1)
                if stage < 4:
                    count = count+1 if good[stage] else 0
                    if count*dt >= (.10,.08,.10,.50)[stage]:
                        milestones.append(round(data.time,3))
                        stage += 1
                        count = 0
                if options.csv:
                    out.writerow([data.time,*data.ctrl,*data.qpos[-7:],give,take,on_table,stage])
                if options.rgb and step % 25 == 0:
                    renderer.update_scene(data, camera="front")
                    rgb = renderer.render()
                    if rgb.max() == rgb.min():
                        raise RuntimeError("uniform RGB frame")
                    images += 1
                if options.view and step % 8 == 0:
                    if not v.is_running():
                        return False
                    v.sync()
                    time.sleep(max(0,t0+data.time-time.perf_counter()))
            prev = target
    ok = stage == 4 and not invalid and good[-1]
    print("case",case,"PASS" if ok else "FAIL","events_s",milestones,
          "end_m",pos.round(4),"frames",images,"loop_s",round(time.perf_counter()-t0,3))
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=range(6))
    parser.add_argument("--view", action="store_true")
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--csv")
    args = parser.parse_args()
    if (args.csv or args.view) and args.case is None:
        parser.error("Please select one --case for --csv or --view")
    runs = [rollout(i,args) for i in (range(6) if args.case is None else [args.case])]
    raise SystemExit(0 if all(runs) else 1)
