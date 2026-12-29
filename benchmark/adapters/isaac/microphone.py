"""Curved contact for the archived Stage 3 018 shell; SI, local +X points to tail."""


def refine(scene, shape="round"):
    """Retain archived body frames, task meshes, density model, mass and inertia."""
    bodies=scene["bodies"]
    part=next((b for b in bodies if b["name"]=="payload"),None)
    if not part or not .06199 < part["mass"] < .06201 or len(part["geoms"])!=14:
        return False
    shell=[g for g in part["geoms"] if any(g["mask"])]
    if len(shell)!=13 or not shell[0]["name"].startswith(("band","slice")):
        return False
    if shape=="source":
        return True
    def ball(i,x,y,z,r):
        shell[i].update(kind="sphere",xyz=[x,y,z],size=[r,0.,0.],quat=[1.,0.,0.,0.])
    # The ball grille is fit to the front 37 mm of the scanned visual mesh.
    if shape in ("round","grille"):
        ball(1,-.054004,.0000053,-.00006187,.022750)
        for i in (0,2):
            shell[i]["mask"]=[0,0]
    if shape in ("round","tail"):
        ball(12,.06871,-.00001,-.011065,.00822)
    return True
