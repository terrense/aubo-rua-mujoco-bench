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
BASE=[(-.89,.37,.70),(.65,.30,.70)]
Z=.70
PICK=-.455
GOAL=.385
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
def fixture(root):
    w=root.find('worldbody')
    def fbox(name,pos,size,c):
        box(w,pos,size,c,contype=1,conaffinity=31,name=name)
    # Open cart bin, table A and table B independently collide with the object.
    for x,dx,s,c in [(PICK,.214,'cart','.31 .43 .52 1'),(0,.202,'table_A',TOP),(GOAL,.18,'table_B','.50 .77 .73 1')]:
        fbox(s,[x,0,Z-.018],[dx,.18,.018],c)
        decor(w,[x,0,Z-.05],[dx-.003,.178,.014],NAVY)
        decor(w,[x,-.18,Z-.045],[dx*.72,.003,.011],TEAL if x==GOAL else GOLD if x==0 else '.35 .63 .91 1')
        for sx in (-1,1):
            for sy in (-1,1):
                X,Y=x+sx*(dx-.035),sy*.144
                decor(w,[X,Y,.337],[.015,.015,.299],STEEL)
                if x==PICK:
                    elem(w,'geom',type='cylinder',size=[.041,.014],pos=[X,Y,.042],quat=[.7071,.7071,0,0],rgba=NAVY,contype=0,conaffinity=0)
                else:decor(w,[X,Y,.02],[.024,.024,.02],NAVY)
    for i,s in enumerate([-1,1]):
        fbox(f'bin_x{i}',[PICK+s*.207,0,Z+.038],[.007,.18,.038],STEEL)
        fbox(f'bin_y{i}',[PICK,s*.173,Z+.036],[.20,.007,.036],'.31 .48 .62 1')
    for x,c in [(0,GOLD),(GOAL,TEAL)]:
        for s in (-1,1):
            decor(w,[x,s*.098,Z+.00015],[.169,.002,.00015],c)
            decor(w,[x+s*.168,0,Z+.00015],[.002,.10,.00015],c)
    for x,y,z in BASE:
        decor(w,[x,y,z/2],[.123,.123,z/2-.015],STEEL)
        decor(w,[x,y,z-.009],[.155,.155,.009],NAVY)
        decor(w,[x,y,.016],[.165,.165,.016],NAVY)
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
      <camera name="wide" pos="-.106 -2.48 1.87" xyaxes="1 0 0 0 .37 .93" fovy="37"/>
      <camera name="detail" pos="0 -1.14 1.34" xyaxes="1 0 0 0 .424 .906" fovy="36"/>
      <camera name="overhead" pos="-.22 .00 1.97" xyaxes="1 0 0 0 1 0" fovy="55"/>
      <camera name="oblique" pos=".00 -.86 1.53" xyaxes="1 0 0 0 .657 .754" fovy="55"/>
    </worldbody>
    <actuator/></mujoco>""")
    w=root.find('worldbody')
    fixture(root)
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
    length,width,h=item['extents']
    body=elem(w,'body',name='payload',pos=[PICK,0,Z+h/2+.0004])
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
    """TCP IK for the official H models. angle = world yaw (radians)."""
    dx,dy,dz=(p-np.array(BASE[i])).T
    h,d,L,M=[(.1632,.2013,.647,.6005),(.122,.1215,.408,.376)][i]
    # Rz(angle) acts on both the lateral tool offset and the grasp axis.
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

