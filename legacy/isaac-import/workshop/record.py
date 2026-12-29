"""Direct RTX camera samples on the advancing GPU simulation, without synthetic frames."""
import subprocess
import struct,zlib
import numpy as np
from pxr import UsdGeom,UsdShade,Gf,Sdf,UsdLux
import scene,rig
def write_rgb(path,x):
    # Standard RGB8 PNG. Preserve uncompressed camera bytes without OpenCV.
    def chunk(code,data):
        return struct.pack('>I',len(data))+code+data+struct.pack('>I',zlib.crc32(code+data))
    h,w,_=x.shape
    raw=b''.join(b'\0'+row.tobytes() for row in x)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+
                     chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))

class Recorder:
    def __init__(self,w,lamps,dest,exe):
        import omni.replicator.core as rep
        self.w=w
        self.dest=dest
        self.lamps=lamps
        self.colors={}
        self.previous=None
        for name,c in [('off',(.12,.005,.006)),('alert',(1.,.013,.005)),
                       ('on',(.01,.93,.12)),('stop',(1.,.58,.02))]:
            mat=rig._material(w.stage,'stack_'+name,c,.29,.08)
            shader=UsdShade.Shader.Get(w.stage,mat[0].GetPath().AppendChild('Surface'))
            shader.CreateInput("emissiveColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[v*(.12 if name=='off' else 1.4) for v in c]))
            self.colors[name]=mat
        self.camera=cam=UsdGeom.Camera.Define(w.stage,'/Cameras/Belt')
        self.matrix=cam.AddTransformOp()
        cam.CreateHorizontalApertureAttr(36.)
        cam.CreateVerticalApertureAttr(20.25)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.02,20.))
        cam.CreateFStopAttr(0.)
        self.set_view('aisle')
        self.frames=[]
        self.views=[]
        self.product=rep.create.render_product('/Cameras/Belt',(1280,720))
        self.rgb=rep.AnnotatorRegistry.get_annotator('rgb',device='cpu',do_array_copy=True)
        self.rgb.attach([self.product])
        for _ in range(14):w.render()
        self.proc=subprocess.Popen([str(exe),'-v','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24',
              '-video_size','1280x720','-framerate','10','-i','pipe:0','-threads','3','-an','-c:v','libx264',
              '-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(dest/'wide.mp4')],
              stdin=subprocess.PIPE)

    def set_view(self,name):
        eye,aim,f={'aisle':((-2.30,-2.28,4.91),(-2.10,-.73,.12),32.),
                   'line':((-.08,-2.77,1.98),(-.08,.04,.74),29.5),
                   'buttons':((-.06,-1.57,1.32),(-.05,-.04,.728),32.)}[name]
        self.view=name
        self.matrix.Set(Gf.Matrix4d(1).SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*aim),Gf.Vec3d(0,0,1)).GetInverse())
        self.camera.CreateFocalLengthAttr(f)

    def capture(self,s):
        k=s.ticks
        if (k-1)%50:return
        pose=s.d.qpos
        if self.view=='aisle' and pose[16]>2.7:
            self.set_view('line')
            for _ in range(4):self.w.render()
        signal=bool(s.direction),bool(s.blink)
        if signal!=self.previous:
            for name,g in self.lamps.items():
                light=('on' if signal[0] else 'stop') if name.startswith('lamp') else ('alert' if signal[1] else 'off')
                rig._bind(g,self.colors[light])
            self.previous=signal
        for _ in range(2):self.w.render()
        x=np.ascontiguousarray(self.rgb.get_data()[:,:,:3])
        if x.shape!=(720,1280,3) or x.dtype!=np.uint8 or x.max()<12:raise ValueError('No RTX image')
        if k in [1,4801,6901,10201,13001,17001]:
            write_rgb(self.dest/f'wide-{k}.png',x)
        self.proc.stdin.write(x.tobytes())
        self.frames.append(k)
        self.views.append(self.view)
    def close(self):
        self.proc.stdin.close()
        if self.proc.wait():raise RuntimeError('camera encode failed')
        np.savetxt(self.dest/'frame_ticks.txt',self.frames,fmt='%d')
        (self.dest/'camera.txt').write_text('\n'.join(self.views)+'\n')

