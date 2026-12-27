"""AUBO + RoboTwin-OD fixture. SI units, MuJoCo 3.3.7. No hardware transport."""
from pathlib import Path
import math, os, json
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from aubo.build_arm import add_arm

HERE=Path(__file__).resolve().parent
ITEMS=json.loads((HERE/'assets/items.json').read_text(encoding='utf8'))
ARMS=('i10H','i5H')
REACH=.176
SHIFT=.083
DT=.002
FINGER=.005
OPEN=.054
def vec(v):
    return ' '.join(f'{f:.11g}' for f in v)
def elem(p,kind,**kw):
    return ET.SubElement(p,kind,**{k:(v if isinstance(v,str) else str(v) if np.isscalar(v) else vec(v)) for k,v in kw.items()})
def box(p,pos,size,rgba,**kw):
    return elem(p,'geom',type='box',pos=pos,size=size,rgba=rgba,**kw)
def decor(p,pos,size,c):
    return box(p,pos,size,c,contype=0,conaffinity=0)
STEEL='.17 .23 .30 1'
NAVY='.09 .16 .24 1'
TOP='.72 .77 .78 1'
GOLD='.94 .48 .10 1'
TEAL='.02 .61 .55 1'
# World coordinates in metres. The carrier tray is a cleat on the moving top run.
BASE=[(-.91,.40,.535),(.84,.34,.70)]
PICK=-.82
CARTY=-.135
CARTZ=.433
START=-1.332
TRAY=-.242
TZ=.665
GOAL=.825
Z=.70
WALL=.035
BTN=[(-.354,-.262,.742),(.444,-.247,.742)]
SPEED=.104
DECK='.25 .33 .41 1'
BLUE='.05 .39 .98 1'
BLACK='.032 .047 .066 1'
LIGHT='.81 .86 .9 1'
def fixture(root):
    w=root.find('worldbody')
    motors=root.find('actuator')
    def cube(p,name,pos,size,c,**kw):
        return box(p,pos,size,c,name=name,contype=1,conaffinity=7,**kw)
    def disc(p,pos,r,h,c,quat=(1,0,0,0),**kw):
        return elem(p,'geom',type='cylinder',pos=pos,size=[r,h],quat=quat,rgba=c,contype=0,conaffinity=0,**kw)
    for x,y,z in BASE:
        decor(w,[x,y,z/2],[.123,.123,z/2-.015],STEEL)
        decor(w,[x,y,z-.009],[.155,.155,.009],NAVY)
        decor(w,[x,y,.016],[.165,.165,.016],NAVY)
        decor(w,[x,y-.124,z-.078],[.11,.002,.012],LIGHT)
    cube(w,'table_B',[GOAL,0,Z-.022],[.193,.184,.022],'.48 .78 .73 1')
    decor(w,[GOAL,0,Z-.058],[.19,.182,.018],NAVY)
    for s in [-1,1]:
        for y in [-.139,.139]:decor(w,[GOAL+s*.156,y,.313],[.016,.016,.31],STEEL)
        decor(w,[GOAL,s*.125,Z+.0003],[.17,.002,.0003],TEAL)
        decor(w,[GOAL+s*.17,0,Z+.0003],[.002,.125,.0003],TEAL)
        # Inner edges of painted parking rectangle at +/- 0.291, 0.258.
        decor(w,[PICK+s*.301,CARTY,.001],[.010,.278,.001],BLUE)
        decor(w,[PICK,CARTY+s*.268,.001],[.298,.010,.001],BLUE)
        for i in range(4):
            decor(w,[PICK+s*.263,CARTY-.19+.12*i,.001],[.008,.032,.001],'.38 .73 1 1')
    car=elem(w,'body',name='agv',pos=[START,CARTY,CARTZ],gravcomp=1)
    elem(car,'joint',name='agv_x',type='slide',axis=[1,0,0],range=[-.02,.666],damping=14)
    elem(motors,'position',name='agv_motor',joint='agv_x',kp=16500,kv=680)
    cube(car,'chassis',[0,0,-.244],[.235,.179,.080],'.19 .38 .58 1',mass=6)
    cube(car,'bumper',[0,0,-.295],[.24,.18,.018],NAVY,mass=.7)
    decor(car,[0,0,-.159],[.231,.179,.012],'.72 .81 .88 1')
    decor(car,[0,0,-.092],[.197,.139,.061],DECK)
    decor(car,[0,-.182,-.216],[.116,.005,.026],NAVY)
    for s in [-1,1]:
        decor(car,[s*.154,-.182,-.216],[.023,.006,.012],TEAL)
        for side in [-1,1]:
            # Wheel centres are rigidly mounted on the rail-driven AGV. The trim rotates on replay.
            y=.18*side
            disc(car,[s*.157,y,-.357],.076,.024,BLACK,(.7071,.7071,0,0))
            disc(car,[s*.157,y+.025*side,-.357],.046,.003,LIGHT,(.7071,.7071,0,0))
            disc(car,[s*.157,y+.029*side,-.357],.018,.003,STEEL,(.7071,.7071,0,0))
            g=decor(car,[s*.157,y+.030*side,-.357],[.006,.002,.039],STEEL)
            g.set('name',f'spoke{s}_{side}')
    cube(car,'cart',[0,0,-.015],[.225,.179,.015],'.36 .55 .71 1',mass=.55)
    for s in [-1,1]:
        cube(car,'cart_wall_x'+str(s),[s*.218,0,.042],[.007,.179,.042],'.22 .45 .65 1',mass=.08)
        cube(car,'cart_wall_y'+str(s),[0,s*.172,.042],[.211,.007,.042],'.31 .51 .71 1',mass=.08)
        decor(car,[0,s*.172,.085],[.222,.009,.003],LIGHT)
    # The static chassis supports the moving tray. Repeating fins show the travel of the belt.
    cube(w,'frame',[.062,0,TZ-.062],[.546,.163,.035],STEEL)
    decor(w,[.062,0,TZ-.025],[.545,.155,.006],BLACK)
    for i in range(22):
        g=decor(w,[-.46+i*.05,0,TZ-.018],[.002,.154,.001],'.48 .57 .60 1')
        g.set('name','rib'+str(i))
    for x in [-.432,.55]:
        for s in [-1,1]:
            decor(w,[x,s*.113,.287],[.022,.023,.286],DECK)
            decor(w,[x,s*.113,.016],[.042,.038,.016],BLACK)
        disc(w,[x,0,TZ-.064],.043,.17,LIGHT,(.7071,.7071,0,0))
    for s in [-1,1]:
        decor(w,[.06,s*.16,TZ-.048],[.548,.007,.013],GOLD)
    tray=elem(w,'body',name='carrier',pos=[TRAY,0,TZ],gravcomp=1)
    elem(tray,'joint',name='belt_x',type='slide',axis=[1,0,0],range=[-.015,.654],damping=2)
    elem(motors,'position',name='belt_motor',joint='belt_x',kp=10500,kv=240)
    cube(tray,'tray',[0,0,-.008],[.191,.12,.008],'.97 .65 .19 1',mass=.97)
    for s in [-1,1]:
        cube(tray,'rim_x'+str(s),[s*.186,0,.019],[.005,.12,.019],GOLD,mass=.06)
        cube(tray,'rim_y'+str(s),[0,s*.115,.019],[.182,.005,.019],'.95 .52 .08 1',mass=.06)
        decor(tray,[0,s*.121,.012],[.05,.001,.009],NAVY)
    # 70 mm transparent panel with a clear through aperture over the conveyor.
    glass='.36 .78 .87 .18'
    edge='.18 .65 .72 .65'
    cube(w,'window_upper',[WALL,0,1.2925],[.035,.84,.4675],glass)
    for s in [-1,1]:
        cube(w,'window_side'+str(s),[WALL,s*.514,.4125],[.035,.326,.4125],glass)
        decor(w,[WALL,s*.839,.88],[.038,.009,.88],'.32 .53 .60 .75')
        decor(w,[WALL,s*.189,.733],[.037,.008,.092],edge)
        decor(w,[WALL,s*.816,.04],[.078,.061,.04],STEEL)
    cube(w,'window_base',[WALL,0,.275],[.035,.188,.275],glass)
    decor(w,[WALL,0,.831],[.037,.202,.007],edge)
    decor(w,[WALL,0,1.759],[.037,.84,.009],edge)
    # A separate global camera is mounted on the clear side of the wall.
    elem(w,'camera',name='global_cam',pos=[.33,0,1.684],xyaxes='1 0 0 0 1 0',fovy=52)
    decor(w,[.19,0,1.76],[.159,.016,.013],STEEL)
    decor(w,[.33,0,1.74],[.04,.045,.022],NAVY)
    disc(w,[.33,0,1.706],.021,.014,BLACK)
    for i,(x,y,z) in enumerate(BTN):
        decor(w,[x,y,.3],[.038,.04,.294],STEEL)
        decor(w,[x,y,.02],[.074,.067,.018],NAVY)
        cube(w,'console'+str(i),[x,y,z-.088],[.081,.071,.044],GOLD)
        disc(w,[x,y,z-.04],.052,.006,NAVY)
        disc(w,[x,y,z-.03],.028,.012,LIGHT)
        pl=elem(w,'body',name='push'+str(i),pos=[x,y,z],gravcomp=1)
        elem(pl,'joint',name='button'+str(i),type='slide',axis=[0,0,-1],range=[0,.016],stiffness=480,damping=9)
        elem(pl,'geom',type='cylinder',size=[.049,.011],pos=[0,0,-.011],rgba=BLACK,mass=.07,contype=1,conaffinity=7,name='cap'+str(i))
        disc(pl,[0,0,-.001],.038,.001,'.09 .11 .13 1')
        lx=x+(-.102 if i==0 else .102)
        disc(w,[lx,y,.685],.018,.08,DECK)
        disc(w,[lx,y,.76],.033,.013,NAVY)
        disc(w,[lx,y,.805],.031,.034,'.98 .68 .05 1',name='lamp'+str(i))
        disc(w,[lx,y,.845],.032,.007,BLACK)


def model_for(item):
    root=ET.fromstring("""<mujoco model="handoff">
    <compiler angle="radian" autolimits="true" inertiafromgeom="auto"/>
    <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="25" iterations="50"/>
    <visual><global offwidth="1280" offheight="720"/><quality offsamples="4" shadowsize="2048"/>
        <headlight ambient=".43 .43 .45" diffuse=".45 .45 .45" specular=".16 .16 .16"/>
        <map znear=".006" zfar="12"/></visual>
    <asset>
      <texture type="skybox" builtin="gradient" rgb1=".12 .19 .26" rgb2=".36 .44 .53" width="256" height="512"/>
      <texture name="floor" type="2d" builtin="checker" rgb1=".22 .29 .36" rgb2=".24 .31 .38" width="64" height="64"/>
      <material name="grid" texture="floor" texuniform="true" texrepeat="2 2"/>
    </asset>
    <default><geom friction=".85 .004 .0001" solref=".005 1" condim="4"/></default>
    <worldbody>
      <geom type="plane" size="0 0 .05" material="grid" name="floor" contype="1" conaffinity="31"/>
      <light pos="-.8 -.6 2.9" dir=".18 .35 -1" diffuse=".46 .46 .48"/>
      <camera name="wide" pos="-.91 -3.24 2.17" xyaxes=".976 -.216 0 .084 .38 .921" fovy="35"/>
      <camera name="detail" pos="0 -1.14 1.34" xyaxes="1 0 0 0 .424 .906" fovy="36"/>
    </worldbody>
    <actuator/></mujoco>""")
    w=root.find('worldbody')
    motors=root.find('actuator')
    for i,arm in enumerate(ARMS):
        wrist,names=add_arm(root,arm,BASE[i],0.)
        side=1-2*i
        # Own links use OEM convex meshes; opposite-arm, prop and workcell contacts enabled.
        for geom in w.iter('geom'):
            if geom.get('name','').startswith(arm+'_link'):
                geom.set('contype',str(2<<i))
                geom.set('conaffinity',str(1|(4>>i)))
        gains=[62000,70000,48000,9700,8800,7700] if not i else [43000,43000,28000,9200,8300,7300]
        damps=[1550,1800,760,130,100,70] if not i else [820,810,390,115,91,66]
        for k,j in enumerate(names):
            e=w.find(".//joint[@name='"+j+"']")
            e.set('armature',str([.42,.42,.25,.07,.06,.05][k]))
            elem(motors,'position',name=j,joint=j,kp=gains[k],kv=damps[k])
        # Flange is oriented diag(+1,-1,-1), offset fingers towards centre.
        palm=elem(wrist,'body',name=arm+'_tool',gravcomp=1)
        attrs=dict(contype=2<<i,conaffinity=1|(4>>i))
        elem(palm,'geom',type='cylinder',pos=[0,0,.024],size=[.032,.024],mass=.12,rgba=STEEL,**attrs)
        box(palm,[side*SHIFT/2,0,.061],[SHIFT/2+.017,.022,.015],STEEL,mass=.13,**attrs)
        box(palm,[side*SHIFT,0,.085],[.015,.068,.017],'.055 .36 .73 1' if not i else GOLD,mass=.13,**attrs)
        for k,s in enumerate([-1,1]):
            jid=arm+'_jaw'+str(k)
            b=elem(palm,'body',name=jid,pos=[side*SHIFT,0,0],gravcomp=1)
            elem(b,'joint',name=jid,axis=[0,s,0],type='slide',range=[.004,.060],armature=.003)
            box(b,[0,0,.129],[.009,.004,.027],STEEL,mass=.018,**attrs)
            box(b,[0,0,REACH-.0085],[.0125,FINGER,.0115],'.075 .135 .17 1',name=jid+'_pad',
                mass=.012,friction='1.5 .018 .0003',solref='.004 1',condim=4,**attrs)
            elem(motors,'position',name=jid,joint=jid,kp=2500,kv=17,forcerange=[-18,18])
    fixture(root)
    length,width,h=item['extents']
    body=elem(w,'body',name='payload',pos=[START,CARTY,CARTZ+h/2+.0004])
    elem(body,'freejoint',name='payload_free')
    meshfile=HERE/'assets'/(item['object_id']+'.obj')
    elem(root.find('asset'),'mesh',name='source',file=Path(os.path.relpath(meshfile)).as_posix())
    elem(body,'geom',type='mesh',mesh='source',name='render_item',mass=0,contype=0,conaffinity=0,rgba=item['rgba'])
    # A five-section, flat-bottom approximation inferred from local cross sections.
    # Section heights span the bounding Z, reducing roll for this controlled experiment.
    for j,(sw,cy) in enumerate(item['sections']):
        lo,hi=np.array(item['ratios'][j:j+2])*length
        box(body,[(lo+hi)/2,cy,0],[(hi-lo)/2,sw/2,h/2],'0 0 0 0',mass=item['mass_kg']*(hi-lo)/length,
            name=f'slice{j}',contype=1,conaffinity=7,group=3)
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
def ik(i,p,angle=0.):
    """Closed-form IK for the official H models, downward flange, elbow-up branch."""
    dx,dy,dz=(p-np.array(BASE[i])).T
    h,d,L,M=[(.1632,.2013,.647,.6005),(.122,.1215,.408,.376)][i]
    dx=dx+SHIFT*(2*i-1)*np.cos(angle)
    dy=dy+SHIFT*(2*i-1)*np.sin(angle)
    r=np.hypot(dx,dy)
    yaw=np.arctan2(dy,dx)+np.pi-np.arcsin(d/r)
    reach=np.sqrt(r*r-d*d)-.1025
    rise=dz+REACH+.094-h
    R=np.hypot(reach,rise)
    if not np.all((R< L+M)&(R>abs(L-M))&(r>d)):
        raise ValueError('unreachable pose')
    q2=np.arctan2(reach,rise)-np.arccos((L*L+R*R-M*M)/(2*L*R))
    q3=-np.arccos((R*R-L*L-M*M)/(2*L*M))
    return np.stack([yaw,q2,q3,np.pi/2-q2+q3,0*yaw-np.pi/2,yaw-np.pi/2-angle],axis=-1)


