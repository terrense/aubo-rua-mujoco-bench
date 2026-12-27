"""Revised rigid assets. SI. No physics-state setters or attachment constraints."""
import numpy as np
from pxr import UsdGeom,UsdPhysics,PhysxSchema,Gf
import scene
def revise(stage,path,mode,mat):
    o=stage.GetPrimAtPath(path)
    if mode not in ('mic','probe'):raise ValueError(mode)
    mass=UsdPhysics.MassAPI(o)
    if mode=='probe':
        # Engineering surrogate, electronics enclosure and hand grip.
        boxes=[(-.044,.0658,.0456,.0456,.080),(.009,.0402,.028,.028,.026),
               (.053,.0478,.0246,.0246,.026)]
        com=sum(x*m for x,a,b,h,m in boxes)/.132
        inertia=np.sum([m*np.array([(b*b+h*h)/12,(a*a+h*h)/12+(x-com)**2,(a*a+b*b)/12+(x-com)**2]) for x,a,b,h,m in boxes],axis=0)
        mass.GetMassAttr().Set(.132)
        for i in range(5):stage.RemovePrim(path+'/s'+str(i))
        for i,(x,a,b,h,m) in enumerate(boxes):
            scene._collision(scene._box(stage,path+'/s'+str(i),(x,0.,0.),(a,b,h)),mat,True)
    else:
        com=-.01949994266
        inertia=(1.65464025486e-5,.0001432859135,.0001432859135)
        for i in range(5):
            v=stage.GetPrimAtPath(path+'/s'+str(i)).GetAttribute('xformOp:translate')
            v.Set(Gf.Vec3d(v.Get()[0],0.,0.))
        stage.RemovePrim(path+'/s1')
        g=UsdGeom.Cylinder.Define(stage,path+'/s1')
        g.CreateAxisAttr('X');g.CreateHeightAttr(.04536);g.CreateRadiusAttr(.02245)
        scene._pose(g,(-.03731,0.,0.));scene._collision(g,mat,True)
        for i,x in enumerate((-.0541,-.04555,-.03695,-.02750,-.017)):
            g=UsdGeom.Sphere.Define(stage,path+'/ball'+str(i))
            g.CreateRadiusAttr(.0228);scene._pose(g,(x,0.,0.));scene._collision(g,mat,True)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(com,0.,0.))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(x) for x in inertia]))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(1.))
