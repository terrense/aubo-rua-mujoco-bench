"""AUBO transfer cell. Z up, metres, kilograms. Import after Kit initialization.

Mic sections, inertia and nominal dimensions are derived from the v1.1
018_microphone reference. Surface treatment, optics and materials are estimates.
There is no runtime position writer, attachment, or grip constraint on the item.
"""
import math
from math import sin, cos, pi
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, PhysxSchema, UsdShade, UsdLux, Vt

ORIGIN = (-.43396278, -.01912796, .700 + .045619814396 / 2 + .0004)
YAW_DEG = 19.15477
L, H = .1538295888900757, .04561981439590454
EDGE = (-.50, -.39, -.095, .095, .39, .50)
WIDTH = (.03480550656, .03578201783, .02468674014, .02032469145, .01664301856)
CENTER = (8.97393e-8, -6.57650e-7, -9.40396e-7, -9.40136e-7, -2.01390e-7)
TABLES = (("cart", -.455, .214), ("table_A", 0., .202), ("table_B", .385, .180))
PLINTHS = ((-.89,.37), (.65,.30))
# position, aim point, focal length on a 36 mm gate
CAMERAS = {
    "wide": ((-.10, -2.97, 1.75), (-.10,.08,.896), 39.),
    "detail": ((.135, -.88, 1.103), (0.,0.,.873), 62.),
    "pick": ((-.83,-.67,1.12), (-.44,0.,.795), 50.),
    "place": ((.665,-.69,1.06), (.385,0.,.786), 49.),
    "oblique": ((1.49,-2.82,2.07), (-.10,.06,.81), 38.),
    "overhead": ((-.11,.18,3.00), (-.11,.18,.700), 26.)
}


def _pose(g, pos, size=None):
    g.AddTranslateOp().Set(Gf.Vec3d(*[float(a) for a in pos]))
    if size is not None:
        g.AddScaleOp().Set(Gf.Vec3f(*[float(a) for a in size]))


def _box(stage, path, pos, size):
    g=UsdGeom.Cube.Define(stage,path)
    g.CreateSizeAttr(1.)
    _pose(g,pos,size)
    return g


def _physics_material(stage):
    mat=UsdShade.Material.Define(stage,"/BenchMaterials/itemSurface")
    api=UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(.85)
    api.CreateDynamicFrictionAttr(.75)
    api.CreateRestitutionAttr(0.)
    opt=PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
    opt.CreateFrictionCombineModeAttr("max")
    opt.CreateRestitutionCombineModeAttr("min")
    return mat


def _collision(shape, mat, moving=False):
    prim=shape.GetPrim()
    shape.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(prim)
    p=PhysxSchema.PhysxCollisionAPI.Apply(prim)
    p.CreateContactOffsetAttr(.0005)
    p.CreateRestOffsetAttr(0.)
    if moving:
        p.CreateTorsionalPatchRadiusAttr(.010)
        p.CreateMinTorsionalPatchRadiusAttr(.0015)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def _static(stage,mat):
    UsdGeom.Xform.Define(stage, "/Bench")
    def box(name,p,d):
        _collision(_box(stage,"/Bench/"+name,p,d),mat)
    box("floor",(0.,0.,-.025),(7.,7.,.05))
    for name,x,dx in TABLES:
        box(name,(x,0.,.682),(2*dx,.36,.036))
    for i,sgn in enumerate((-1,1)):
        box("bin_x"+str(i),(-.455+sgn*.207,0.,.738),(.014,.36,.076))
        box("bin_y"+str(i),(-.455,sgn*.173,.736),(.40,.014,.072))
    for i,(x,y) in enumerate(PLINTHS):
        box("plate"+str(i),(x,y,.6906),(.310,.310,.0172))
        box("pillar"+str(i),(x,y,.341),(.245,.245,.682))


def _item(stage,mat,round_mic):
    item=UsdGeom.Xform.Define(stage,"/Item")
    _pose(item,ORIGIN)
    t=math.radians(YAW_DEG)/2
    item.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(cos(t),0.,0.,sin(t)))
    body=item.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    mass=UsdPhysics.MassAPI.Apply(body)
    mass.CreateMassAttr(.088)
    if not round_mic:
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0.,-6.62303518e-7,0.))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1.88794539e-4,1.79245932e-4,2.09751824e-5))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(.50000069,.50000069,.49999931,.49999931))
    px=PhysxSchema.PhysxRigidBodyAPI.Apply(body)
    px.CreateSleepThresholdAttr(0.)
    px.CreateSolverPositionIterationCountAttr(32)
    px.CreateSolverVelocityIterationCountAttr(8)
    px.CreateLinearDampingAttr(.015)
    px.CreateAngularDampingAttr(.025)
    PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.)
    for i,(w,cy) in enumerate(zip(WIDTH,CENTER)):
        a,b=L*EDGE[i],L*EDGE[i+1]
        path="/Item/s"+str(i)
        if round_mic:
            # A cylinder-based compound, with the collar and tail supporting the handle.
            g=UsdGeom.Cylinder.Define(stage,path)
            g.CreateAxisAttr("X")
            g.CreateHeightAttr(b-a)
            g.CreateRadiusAttr((.0180,.0228,.0140,.0123,.0112)[i])
            _pose(g,((a+b)*.5,cy,0.))
        else:
            g=_box(stage,path,((a+b)*.5,cy,0.),(b-a,w,H))
        _collision(g,mat,True)


def _look(node,eye,target):
    up=Gf.Vec3d(0,1,0) if eye[:2]==target[:2] else Gf.Vec3d(0,0,1)
    xf=Gf.Matrix4d(1).SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),up).GetInverse()
    node.AddTransformOp().Set(xf)


def cameras(stage):
    UsdGeom.Xform.Define(stage,"/Cameras")
    for name,(eye,target,f) in CAMERAS.items():
        cam=UsdGeom.Camera.Define(stage,"/Cameras/"+name)
        _look(cam,eye,target)
        # Equivalent gate and focal length scaled together to avoid the RTX 0.5
        # focal length clamp. Pinhole magnification is unchanged, aperture disabled.
        cam.CreateHorizontalApertureAttr(36.)
        cam.CreateVerticalApertureAttr(20.25)
        cam.CreateFocalLengthAttr(f)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.03,30.))
        cam.CreateFStopAttr(0.)
        cam.CreateFocusDistanceAttr(math.dist(eye,target))


def lights(stage):
    UsdGeom.Xform.Define(stage,"/RigLights")
    skylight=UsdLux.DomeLight.Define(stage,"/RigLights/sky")
    skylight.CreateColorAttr(Gf.Vec3f(.77,.865,1.))
    skylight.CreateIntensityAttr(480.)
    for name,p,aim,wh,watts,tint in (
        ("key",(-1.16,-1.10,2.73),(-.18,0.,.68),(1.65,.75),2400.,(1.,.932,.84)),
        ("bounce",(-.22,-1.48,1.24),(-.12,.04,.76),(2.25,1.03),1850.,(1.,.962,.92)),
        ("product",(.82,-.56,1.045),(-.03,.012,.80),(.55,.36),1050.,(.94,.98,1.)),
        ("fill",(1.64,-.68,2.22),(.21,0.,.84),(1.2,.68),1200.,(.8,.90,1.)),
        ("edge",(.12,1.16,2.39),(0.,.11,.91),(1.96,.30),2200.,(.87,.94,1.))):
        panel=UsdLux.RectLight.Define(stage,"/RigLights/"+name)
        _look(panel,p,aim)
        panel.CreateWidthAttr(wh[0])
        panel.CreateHeightAttr(wh[1])
        panel.CreateIntensityAttr(watts)
        panel.CreateColorAttr(Gf.Vec3f(*tint))


def build_scene(stage, round_mic=False, visuals=True, lighting=True):
    mat=_physics_material(stage)
    _static(stage,mat)
    _item(stage,mat,round_mic)
    if visuals:
        build_appearance(stage,round_mic)
    if lighting:
        lights(stage)
    cameras(stage)
    return "/Item"




# The decorative layer is batched by finish; no triangle here is a collider.
FINISHES = {
  # RGB is scene-linear. Metallic / roughness / emissive strength.
  "paint": ((.40,.47,.49),.13,.48),
  "resin": ((.22,.265,.273),.02,.54),
  "floor": ((.159,.181,.185),.05,.50),
  "dark": ((.029,.046,.060),.23,.38),
  "joint": ((.042,.050,.056),.15,.46),
  "poly": ((.116,.203,.247),.08,.55),
  "foam": ((.063,.094,.114),.01,.86),
  "navy": ((.055,.104,.136),.28,.39),
  "silver": ((.51,.56,.60),.80,.29),
  "steel": ((.29,.32,.35),.74,.37),
  "machined": ((.58,.61,.62),.68,.265),
  "pad": ((.29,.37,.368),.05,.53),
  "green": ((.019,.337,.282),.13,.38),
  "ochre": ((.93,.442,.028),.13,.36),
  "blue": ((.028,.19,.41),.13,.34),
  "white": ((.74,.81,.82),.04,.41),
  "black": ((.008,.010,.013),.07,.53),
  "graphite": ((.062,.068,.077),.52,.34),
  "mesh": ((.36,.39,.42),.76,.36),
  "window": ((.56,.624,.675),.21,.42,1.7),
  "glow": ((.95,.96,1.),.03,.38,6.),
  "led": ((.009,.6,.326),.08,.23,4.6),
}

def _finish(stage,name):
    path="/BenchMaterials/"+name
    material=UsdShade.Material.Get(stage,path)
    if material:
        return material
    color,metal,rough,*glow=FINISHES[name]
    material=UsdShade.Material.Define(stage,path)
    shader=UsdShade.Shader.Define(stage,path+"/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("metallic",Sdf.ValueTypeNames.Float).Set(metal)
    shader.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(rough)
    if glow:
        shader.CreateInput("emissiveColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[v*glow[0] for v in color]))
    shader.CreateOutput("surface",Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),"surface")
    return material


class _Model:
    """One local-space mesh per material, with explicit surface normals."""
    def __init__(self):
        self.batches={}

    def add(self,key,p,n,t):
        pos,nor,tri=self.batches.setdefault(key,([],[],[]))
        off=len(pos)
        pos.extend(p)
        nor.extend(n)
        tri.extend((a+off,b+off,c+off) for a,b,c in t)

    def commit(self, stage, path):
        UsdGeom.Xform.Define(stage,path)
        for key,(p,n,t) in self.batches.items():
            mesh=UsdGeom.Mesh.Define(stage,path+"/"+key)
            pos=np.asarray(p,dtype=np.float32)
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pos))
            mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(n,dtype=np.float32)))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t),3,dtype=np.int32)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(t,dtype=np.int32).ravel()))
            mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.asarray([pos.min(axis=0),pos.max(axis=0)])))
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateDisplayColorAttr([Gf.Vec3f(*FINISHES[key][0])])
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(_finish(stage,key))

    def box(self,key,center,size,r=0.):
        h=[v*.5 for v in size]
        r=min(min(h)*.80,max(0.,r))
        pts,norm,tris=[],[],[]
        for k in range(3):
            for sign in [-1,1]:
                i,j=(k+1)%3,(k+2)%3
                if sign<0:
                    i,j=j,i
                coords=lambda u: (-u,-u+r,u-r,u) if r else (-u,u)
                ns=4 if r else 2
                for iy,y in enumerate(coords(h[j])):
                    for ix,x in enumerate(coords(h[i])):
                        p=[0.,0.,0.]
                        p[i],p[j],p[k]=x,y,h[k]*sign
                        n=[0.,0.,0.]
                        if r:
                            inner=[max(-e+r,min(e-r,v)) for v,e in zip(p,h)]
                            n=[a-b for a,b in zip(p,inner)]
                            length=math.sqrt(sum(a*a for a in n))
                            n=[v/length for v in n]
                            p=[v+r*u for v,u in zip(inner,n)]
                        else:
                            n[k]=sign
                        if ix and iy:
                            d=len(pts)
                            tris.extend(((d-ns-1,d-ns,d),(d-ns-1,d,d-1)))
                        pts.append(tuple(v+q for v,q in zip(p,center)))
                        norm.append(n)
        self.add(key,pts,norm,tris)

    def tube(self,key,p,q,r,segments=20,end=None,cap=True):
        p=np.asarray(p,dtype=float)
        t=np.subtract(q,p)
        mag=np.linalg.norm(t)
        if mag<1e-9:
            return
        s=t/mag
        a=np.eye(3)[np.argmin(np.abs(s))]
        e=a-np.dot(a,s)*s
        e/=np.linalg.norm(e)
        f=np.cross(s,e)
        end=r if end is None else end
        u=np.arange(segments)*2*pi/segments
        radial=np.cos(u[:,None])*e+np.sin(u[:,None])*f
        normals=(radial+(r-end)/mag*s)/math.sqrt(1+((r-end)/mag)**2)
        pts=np.vstack((p+r*radial,q+end*radial))
        tris=[]
        for i in range(segments):
            j=(i+1)%segments
            tris.extend(((i,j,i+segments),(i+segments,j,j+segments)))
        self.add(key,pts,np.vstack((normals,normals)),tris)
        if cap:
            inds=[(0,i,i+1) for i in range(1,segments-1)]
            self.add(key,pts[:segments],[-s]*segments,[(a,c,b) for a,b,c in inds])
            self.add(key,pts[segments:],[s]*segments,inds)

    def disk(self,key,center,r,height,axis=2,ns=24):
        p,q=list(center),list(center)
        p[axis]-=height*.5
        q[axis]+=height*.5
        self.tube(key,p,q,r,ns)

    def label(self,word,center,h,material="white",flat=False):
        """Cut-vinyl station and bay identification, front or overhead."""
        glyph={
            "R":("0600", "0636", "3645", "4544", "4433", "3303", "1340"),
            "U":("0601","0110","1030","3041","4146"),
            "A":("0003","0316","1636","3643","4340","0242"),
            "B":("0006","0636","3645","4544","4433","3303","3342","4241","4130","3000"),
            "0":("1001","0105","0516","1636","3645","4541","4130","3010"),
            "1":("0526","2620","0040"),
            "2":("0516","1636","3645","4544","4401","0100","0040"),
            "/":("0046",),"-":("0343",)," ":(),
        }
        pitch=h/6.
        for i,ch in enumerate(word):
            for seg in glyph[ch]:
                def point(u,v):
                    x=center[0]+(i*6-(len(word)-1)*3+int(u)-2)*pitch
                    y=(int(v)-3)*pitch
                    return (x,center[1]+y,center[2]) if flat else (x,center[1],center[2]+y)
                self.tube(material,point(seg[0],seg[1]),point(seg[2],seg[3]),.38*pitch,8)



def _round_microphone():
    """Machined microphone shell and grille fitted to the rolling proxy."""
    m=_Model()
    def sleeve(key,x1,x2,r1,r2=None):
        m.tube(key,(x1*.001,0.,0.),(x2*.001,0.,0.),r1*.001,72,
               None if r2 is None else r2*.001)
    # A two-diameter grille with wire over dark acoustic foam. The broad
    # anti-shock ring (-43..-30 mm) and grip (15..59 mm) coincide with pad contact.
    sleeve("graphite",-76.91,-76.20,15.4,17.8)
    sleeve("black",-76.20,-60.,17.62)
    sleeve("black",-60.,-43.,22.38)
    for x0,x1,radius in ((-76.2,-60.,17.96),(-60.,-43.,22.76)):
        for handed in (-1,1):
            for i in range(54):
                pts,norm,tri=[],[],[]
                for j in range(21):
                    x=x0+(x1-x0)*j/20
                    az=2*pi*i/54+x*handed/radius
                    r=radius+.038*handed*cos(x*54/radius)
                    for a in (-.012,.012):
                        s,c=sin(az+a),cos(az+a)
                        pts.append((x*.001,r*c*.001,r*s*.001))
                        normal=np.array((-handed*a*48,c-s*a*48,s+c*a*48))
                        norm.append(normal/np.linalg.norm(normal))
                    if j:
                        k=j*2
                        tri.extend(((k-2,k-1,k),(k-1,k+1,k)))
                m.add("mesh",pts,norm,tri)
    for x,y,r in [(-76.2,-75.1,18.),(-61.1,-60.,18.),(-60.,-58.4,22.8),
                  (-44.2,-42.5,22.8),(-29.8,-28.6,22.8)]:
        sleeve("machined",x,y,r)
    sleeve("black",-42.5,-29.8,22.8)
    sleeve("graphite",-28.6,-15.8,22.8)
    sleeve("steel",-15.8,-14.62,22.76)
    sleeve("graphite",-14.62,14.60,14.)
    sleeve("machined",-12.,-10.85,14.01)
    sleeve("graphite",14.6,60.,12.3)
    for x in range(17,58,3):
        sleeve("black",x,x+.28,12.32)
    sleeve("silver",59.,60.,12.30)
    sleeve("black",60.,76.3,11.2)
    sleeve("steel",76.3,76.91,11.18,10.5)
    sleeve("black",76.91,76.92,7.)
    for i in range(3):
        a=i*2*pi/3
        m.disk("silver",(.07694,.00335*cos(a),.00335*sin(a)),.00065,.00026,0,12)
    m.box("black",(.001,0.,.0139),(.017,.007,.0012),.00042)
    m.box("steel",(.0036,0.,.0148),(.008,.0053,.0011),.00036)
    m.disk("led",(-.0047,0.,.0147),.0008,.00045,2,12)
    return m



def _microphone(round_mic):
    if round_mic:
        return _round_microphone()
    m=_Model()
    # Dimensions in mm along the long X axis. The grille is a crossed wire
    # lattice over a black capsule rather than a shiny featureless sphere.
    def turn(key,x,y,r,s=None):
        m.tube(key,(x*.001,0.,0.),(y*.001,0.,0.),r*.001,64,None if s is None else s*.001)
    for a,b in zip(range(-90,90,6),range(-84,96,6)):
        c,d=math.radians(a),math.radians(b)
        turn("black",-54.1+21.8*sin(c),-54.1+21.8*sin(d),max(.01,21.8*cos(c)),max(.01,21.8*cos(d)))
    def point(ang,lat,rad):
        return np.array((-.0541+rad*sin(lat),rad*cos(lat)*cos(ang),rad*cos(lat)*sin(ang)))
    for handed in (-1,1):
        for i in range(42):
            pts,norm,tri=[],[],[]
            for j in range(69):
                lat=-1.55+j*(2.75/68)
                az=2*pi*i/42+lat*handed
                for a in (-.016,.016):
                    p=point(az+a,lat,.02243+.00013*handed*cos(lat*42))
                    n=p+np.array((.0541,0.,0.))
                    n=n/np.linalg.norm(n)+np.array([0,-sin(az),cos(az)])*(a*38)
                    norm.append(n/np.linalg.norm(n))
                    pts.append(p)
                if j:
                    k=j*2
                    tri.extend(((k-2,k-1,k),(k-1,k+1,k)))
            m.add("mesh",pts,norm,tri)
    turn("machined",-55.30,-52.9,22.81)
    turn("graphite",-54.6,-53.65,22.90)
    turn("graphite",-40,-33,17.,17.9)
    turn("machined",-33,-31.8,17.55)
    turn("graphite",-31.8,-28.6,17.4,15.9)
    turn("black",-28.6,-25.8,15.9,15.2)
    turn("graphite",-25.8,-13.8,15.5,12.6)
    turn("silver",-13.8,-12.55,12.6,12.55)
    turn("graphite",-12.55,14.,12.55,10.55)
    turn("graphite",14.,58.1,10.55,10.08)
    turn("black",58.1,61.,10.16)
    turn("silver",61.,62.,10.15)
    turn("graphite",62.,73.6,9.97,8.31)
    turn("black",73.6,76.9,8.31)
    turn("steel",76.9,76.92,5.55)
    turn("black",76.92,76.93,4.55)
    for deg in range(0,360,120):
        a=math.radians(deg)
        m.disk("silver",(.07695,.00245*cos(a),.00245*sin(a)),.00055,.00024,0,10)
    for x in (17.,20.,23.,26.,29.,32.,35.,38.,41.,44.,47.,50.,53.,56.):
        turn("black",x,x+.37,10.62-(x-14)*.01055)
    m.box("black",(-.0004,-.0002,.0116),(.017,.007,.0018),.00056)
    m.box("steel",(.0025,-.0002,.01275),(.008,.0053,.0011),.00036)
    m.disk("led",(-.00565,0.,.01274),.0008,.0005,2,12)
    if not round_mic:
        # Visible black anti-roll heel for the flat-bottom reference proxy.
        m.box("black",(.0685,0.,-.012),(.0122,.0165,.0216),.0019)
        m.box("graphite",(.0685,0.,-.019),(.0126,.0166,.0045),.0006)
    return m


def _bench(m):
    box,tube,disk=m.box,m.tube,m.disk
    def screw(x,y,z,r=.004):
        disk("steel",(x,y,z),r,.00065,2,12)
        disk("black",(x,y,z+.00036),.485*r,.00010,2,6)
    def vertical_leg(x,y):
        box("silver",(x,y,.338),(.036,.036,.594),.0017)
        for k in (-1,1):
            box("joint",(x,y+k*.018,.338),(.006,.00037,.592))
            box("joint",(x+k*.018,y,.338),(.00037,.006,.592))
        box("navy",(x,y,.058),(.038,.038,.027),.001)
        disk("black",(x,y,.018),.025,.021)
        disk("steel",(x,y,.033),.012,.026)
    for idx,(name,x,dx) in enumerate(TABLES):
        cart=name=="cart"
        label=("01","A","B")[idx]
        accent=("blue","ochre","green")[idx]
        box("silver",(x,0.,.646),(2*dx-.002,.358,.036),.002)
        box("dark",(x,0.,.665),(2*dx,.359,.006),.001)
        box("navy" if cart else "steel",(x,0.,.679),(2*dx,.36,.024),.002)
        box(("foam","paint","pad")[idx],(x,0.,.694),(2*dx-.0002,.3598,.012),.0014)
        box("dark",(x,-.17945,.646),(2*dx-.008,.0014,.006))
        box("navy",(x,-.181,.655),(.125,.005,.052),.002)
        box(accent,(x-.049,-.1837,.655),(.015,.0008,.044),.00028)
        m.label(label,(x+.004,-.184,.655),.024)
        for sx in (-1,1):
            xleg=x+sx*(dx-.033)
            for sy in (-1,1):
                y=sy*.144
                screw(xleg,y,.700)
                if not cart:
                    vertical_leg(xleg,y)
                else:
                    box("steel",(xleg,y,.387),(.037,.037,.484),.004)
                    box("navy",(xleg,y,.153),(.041,.041,.052),.004)
                    disk("steel",(xleg,y,.111),.025,.03)
                    disk("black",(xleg,y,.044),.044,.025,1)
                    disk("silver",(xleg,y,.044),.029,.026,1)
                    disk("dark",(xleg,y,.044),.013,.027,1)
                    for side in (-1,1):
                        box("steel",(xleg,y+side*.016,.078),(.024,.004,.074),.001)
                    disk("silver",(xleg,y,.044),.006,.04,1,6)
            box("silver",(xleg,0.,.189),(.026,.287,.026),.0015)
        for sy in (-1,1):
            box("steel",(x,sy*.144,.188),(2*dx-.088,.029,.029),.001)
        if not cart:
            for sx in (-1,1):
                box(accent,(x+sx*.168,0.,.70004),(.003,.199,.00008))
                box(accent,(x,sx*.098,.70004),(.336,.003,.00008))
                for j in range(-2,3):
                    screw(x+j*.056,.150*sx,.700,.0031)
            m.label(label,(x,-.137,.70005),.023,accent,True)
        else:
            box("navy",(x,0.,.229),(.39,.278,.025),.003)
            for sign in (-1,1):
                box("poly",(x+sign*.207,0.,.738),(.014,.36,.076),.002)
                box("poly",(x,sign*.173,.736),(.400,.014,.072),.002)
                box("navy",(x+sign*.207,0.,.772),(.0145,.36,.008),.0016)
                box("navy",(x,sign*.173,.768),(.400,.0145,.008),.0016)
                box("dark",(x,sign*.1802,.742),(.101,.001,.018),.00046)
                box("poly",(x,sign*.1812,.750),(.112,.0034,.009),.0014)
                for j in (-1,1):
                    box("navy",(x+sign*.187,j*.1805,.736),(.009,.002,.070))
    for which,(x,y) in enumerate(PLINTHS):
        box("dark",(x,y,.016),(.330,.330,.032),.003)
        box("navy",(x,y,.355),(.246,.246,.654),.005)
        box("steel",(x,y,.69),(.31,.31,.02),.003)
        box("navy",(x,y-.155,.690),(.226,.001,.012))
        box("dark",(x,y-.123,.371),(.195,.005,.504),.002)
        box("paint",(x,y-.1258,.371),(.182,.003,.487),.001)
        for j in (-1,1):
            for i in (-1,1):
                screw(x+j*.13,y+i*.13,.700,.008)
                screw(x+j*.14,y+i*.14,.032,.010)
                disk("steel",(x+j*.077,y-.128,.369+i*.221),.004,.002,1,12)
        for i in range(8):
            box("dark",(x,y-.128,.509-i*.011),(.125,.002,.003))
        box("dark",(x+.055,y-.13,.36),(.016,.009,.067),.002)
        disk("led",(x-.065,y-.128,.566),.005,.003,1)
        m.label("0"+str(which+1),(x,y-.128,.236),.042,"navy")
        for side in (-1,1):
            box("steel",(x+side*.122,y,.357),(.008,.193,.561),.003)
            box("navy",(x+side*.126,y,.357),(.002,.179,.542))
            for i in range(8):
                box("dark",(x+side*.127,y,.566-i*.013),(.002,.120,.006))
        # Cable gland and conduit run on the rear face, outside the workspace.
        disk("black",(x,y+.129,.171),.024,.021,1)
        tube("black",(x,y+.138,.17),(x,y+.24,.035),.014)
        tube("black",(x,y+.24,.035),(x,1.45,.035),.014)


def _room(m):
    box=m.box
    # Epoxy floor with expansion seams, gantry service area and wall protection.
    box("floor",(0.,0.,-.026),(9.,9.,.052))
    for i in range(-4,5):
        box("joint",(i+.5,0.,.00008),(.003,8.,.00015))
        box("joint",(0.,i+.35,.00008),(8.,.003,.00015))
    for x in (-1.40,1.22):
        box("ochre",(x,.145,.0002),(.048,1.78,.00025))
    for y in (-.73,1.02):
        box("ochre",(-.09,y,.0002),(2.64,.043,.00025))
    box("resin",(0.,2.16,1.75),(8.,.12,3.5))
    box("resin",(0.,2.083,.43),(8.,.033,.86))
    box("navy",(0.,2.06,.079),(8.,.02,.158))
    box("silver",(0.,2.07,.886),(8.,.05,.052))
    box("green",(0.,2.082,1.035),(8.,.022,.029))
    box("paint",(0.,2.085,1.58),(8.,.021,1.037))
    for x in np.arange(-3.65,3.70,.81):
        box("joint",(x,2.068,1.51),(.006,.02,1.192))
        box("joint",(x,2.063,.472),(.005,.012,.625))
    for x in (-2.48,-1.67,1.57,2.38):
        box("dark",(x,2.035,1.707),(.769,.046,1.127),.008)
        box("steel",(x,2.007,1.707),(.747,.019,1.1),.005)
        box("window",(x,1.991,1.707),(.689,.02,1.047))
        for z in (1.531,1.889):
            box("silver",(x,1.978,z),(.688,.020,.023))
    for x in (-2.92,-1.26,1.16,2.82):
        box("steel",(x,2.007,1.53),(.073,.173,3.06),.003)
        box("silver",(x,1.92,1.53),(.084,.025,3.06),.003)
    box("navy",(-.06,2.044,1.44),(1.051,.049,.254),.011)
    box("green",(-.54,2.017,1.44),(.059,.008,.217))
    m.label("RUA / 02",(-.049,2.007,1.443),.097)
    for z in (2.116,2.171):
        m.tube("silver",(-3.95,2.036,z),(3.95,2.036,z),.014)
    for side in (-1,1):
        x=side*3.
        box("paint",(x,0.,1.62),(.16,4.22,3.24))
        box("navy",(x-side*.09,0.,.423),(.032,4.22,.846))
        for y in (-1.71,-.79,.13,1.04):
            box("resin",(x-side*.105,y,1.66),(.075,.073,3.32))
            box("glow",(x-side*.149,y,1.86),(.018,.028,1.53))
    box("paint",(0.,0.,3.23),(7.,8.,.08))
    for y in (-1.1,1.0):
        box("steel",(0.,y,3.152),(4.,.42,.064))
        box("glow",(0.,y,3.116),(3.96,.401,.012))


def build_appearance(stage,round_mic=False):
    cell=_Model()
    _bench(cell)
    cell.commit(stage,"/Workcell")
    room=_Model()
    _room(room)
    room.commit(stage,"/Room")
    _microphone(round_mic).commit(stage,"/Item/Appearance")

