"""Load AuboRobot/aubo_description URDF frames, inertias and OEM collision STL.

Use an MJCF compiler with angle="radian". The returned body is the original
wrist3_Link flange. Tooling and control are intentionally external.
"""
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET


HERE = Path(__file__).resolve().parent


def _fmt(v):
    return " ".join(format(float(k), ".16g") for k in v)


def _quat(rpy):
    # URDF fixed-axis RPY = Rz(yaw) @ Ry(pitch) @ Rx(roll), MJCF order wxyz.
    a,b,c = (0.5*float(x) for x in rpy)
    sa,sb,sc = map(math.sin,(a,b,c))
    ca,cb,cc = map(math.cos,(a,b,c))
    return _fmt([ca*cb*cc+sa*sb*sc, sa*cb*cc-ca*sb*sc,
                 ca*sb*cc+sa*cb*sc, ca*cb*sc-sa*sb*cc])


def _pose(node):
    return dict(pos=node.get("xyz"), quat=_quat(node.get("rpy").split()))


def add_arm(root, name, pos, base_yaw):
    """Append a fixed-base 6R arm. Return flange element and ordered joint names."""
    if name not in ("i10H","i5H"):
        raise ValueError(name)
    model = "aubo_" + name
    doc = ET.parse(HERE / "urdf" / (model+".urdf")).getroot()
    assert doc.get("name") == model
    links = {l.get("name"): l for l in doc.findall("link")}
    joints = {j.find("parent").get("link"): j for j in doc.findall("joint[@type='revolute']")}
    joint_names = []
    link_name = "base_link"
    body = ET.SubElement(root.find("worldbody"), "body", name=name+"_"+link_name,
                         pos=_fmt(pos), quat=_quat((0,0,base_yaw)))
    accent = ".065 .405 .69 1" if name == "i10H" else ".94 .39 .065 1"
    for k in range(7):
        link = links[link_name]
        inertial = link.find("inertial")
        com = inertial.find("origin")
        assert not any(map(float, com.get("rpy").split()))
        inertia = inertial.find("inertia")
        ET.SubElement(body, "inertial", pos=com.get("xyz"),
                      mass=inertial.find("mass").get("value"),
                      fullinertia=" ".join(inertia.get(k) for k in
                                         ["ixx","iyy","izz","ixy","ixz","iyz"]))
        collision = link.find("collision")
        rel = collision.find("geometry/mesh").get("filename").split("package://aubo_description/")[1]
        mesh_name = name + "_link" + str(k)
        # MuJoCo 3.3 on Windows cannot open an absolute path containing CJK names.
        # For from_xml_string the working directory is the implicit model root.
        file = HERE / rel
        if os.name == "nt" and not str(file).isascii() and Path.cwd().drive == file.drive:
            file = Path(os.path.relpath(file))
        ET.SubElement(root.find("asset"), "mesh", name=mesh_name, file=file.as_posix())
        color = accent if k in (1,4) else (".24 .29 .34 1" if k in (0,6) else ".80 .85 .88 1")
        ET.SubElement(body, "geom", name=mesh_name, type="mesh", mesh=mesh_name,
                      rgba=color, contype="2", conaffinity="1", group="2",
                      **_pose(collision.find("origin")))
        if k == 6:
            break
        joint = joints[link_name]
        link_name = joint.find("child").get("link")
        body = ET.SubElement(body, "body", name=name+"_"+link_name, gravcomp="1",
                             **_pose(joint.find("origin")))
        limit = joint.find("limit")
        jname = name + "_" + joint.get("name")
        joint_names.append(jname)
        ET.SubElement(body, "joint", name=jname, type="hinge", limited="true",
                      range=limit.get("lower")+" "+limit.get("upper"),
                      axis=joint.find("axis").get("xyz"))
    return body, joint_names
