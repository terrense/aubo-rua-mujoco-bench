"""Common task scene with two physical layouts. No changes to robot effort or item pose after reset."""
import scene,objects
import numpy as np
from pxr import Gf,UsdPhysics,PhysxSchema,UsdGeom
def display(stage,kind,delta):
    cell=scene._Model()
    scene._bench(cell)
    if delta:
        for key,(pts,nor,tri) in cell.batches.items():
            # Shift components in the wheeled cart region, never the arm bases.
            for i,(x,y,z) in enumerate(pts):
                if -.698 < x < -.222 and abs(y)<.194:pts[i]=(x,y+delta,z)
    cell.commit(stage,'/Workcell')
    room=scene._Model();scene._room(room);room.commit(stage,'/Room')
    if kind=='probe':
        m=scene._Model()
        m.box('ochre',(-.044,0,0),(.0658,.0456,.0456),.002)
        m.box('dark',(.009,0,0),(.0402,.028,.028),.0012)
        m.box('blue',(.053,0,0),(.0478,.0246,.0246),.001)
        m.box('dark',(-.048,0,.02286),(.041,.029,.00045),.00015)
        m.box('green',(-.048,0,.0231),(.037,.026,.00015))
        for i in range(7):
            m.box('glow',(-.062+i*.0043,.002,.02324),(.002,.009+i*.001,.0001))
        for y in (-.007,0,.007):m.disk('joint',(-.020,y,.02292),.0024,.0005)
        for x in np.linspace(.034,.073,9):m.box('black',(x,0,.01234),(.0004,.023,.00008))
    else:
        m=scene._round_microphone()
        # Round the shoulder of the grille to match the analytic contact envelope.
        for start,direction in [(-.0541,-1),(-.017,1)]:
            for i in range(18):
                a=i*.001;b=a+.001
                m.tube('graphite',(start+direction*a,0,0),(start+direction*b,0,0),
                       (.0228**2-a*a)**.5,72,(.0228**2-b*b)**.5)
    m.commit(stage,'/Item/Appearance')
    scene.lights(stage)
    if delta:
        stage.GetPrimAtPath('/RigLights/key').GetAttribute('inputs:color').Set(Gf.Vec3f(.66,.82,1.))
        stage.GetPrimAtPath('/RigLights/fill').GetAttribute('inputs:intensity').Set(2200.)
        stage.GetPrimAtPath('/BenchMaterials/foam/surface').GetAttribute('inputs:diffuseColor').Set(Gf.Vec3f(.155,.118,.081))
        stage.GetPrimAtPath('/BenchMaterials/pad/surface').GetAttribute('inputs:diffuseColor').Set(Gf.Vec3f(.073,.168,.196))
def create(stage,kind,bay,render,dy,yaw):
    scene.ORIGIN=(scene.ORIGIN[0],scene.ORIGIN[1]+dy*.001,scene.ORIGIN[2])
    scene.YAW_DEG+=yaw
    mat=scene._physics_material(stage)
    scene._static(stage,mat)
    delta=.036 if bay=='bay2' else 0.
    if delta:
        for shape in ('cart','bin_x0','bin_x1','bin_y0','bin_y1'):
            attr=stage.GetPrimAtPath('/Bench/'+shape).GetAttribute('xformOp:translate')
            attr.Set(attr.Get()+Gf.Vec3d(0,delta,0))
    scene._item(stage,mat,True)
    objects.revise(stage,'/Item',kind,mat)
    if render:display(stage,kind,delta)
    scene.cameras(stage)
