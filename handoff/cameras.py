"""Capture live RTX render products in the running PhysX simulation."""
import subprocess
import numpy as np

class PairRecorder:
    def __init__(self,world,out,preview=False,rgbd=False):
        import omni.replicator.core as rep
        import carb
        self.preview=preview
        self.world=world
        self.frames=[]
        self.out=out
        self.streams={}
        self.size=(1280,720)
        self.products={}
        self.cameras=['wide']
        for name in self.cameras:
            rp=rep.create.render_product('/Cameras/'+name,self.size)
            rgb=rep.AnnotatorRegistry.get_annotator('rgb',device='cpu',do_array_copy=True)
            rgb.attach([rp])
            self.products[name]=(rp,rgb)
        self.extra=None
        if rgbd:
            from pxr import UsdGeom
            import json
            cam=UsdGeom.Camera.Get(world.stage,'/Cameras/overhead')
            cam.GetVerticalApertureAttr().Set(27.)
            rp=rep.create.render_product('/Cameras/overhead',(640,480))
            attrs=[rep.AnnotatorRegistry.get_annotator(a,device='cpu',do_array_copy=True)
                   for a in ('rgb','distance_to_image_plane')]
            for a in attrs:a.attach([rp])
            self.extra=(rp,*attrs)
            self.folder=out/'rgbd'
            self.folder.mkdir()
            f=640*cam.GetFocalLengthAttr().Get()/36
            matrix=np.array(cam.ComputeLocalToWorldTransform(0)).T
            calib=dict(size=[640,480],K=[[f,0,320],[0,f,240],[0,0,1]],
                world_from_camera_cv=(matrix@np.diag([1,-1,-1,1])).tolist(),
                axes='x right, y down, z forward; extrinsic translation in metres',
                RGB='uint8 RGB PNG',depth='PNG uint16 image-plane mm, invalid or >=65.535 m = 0',
                timestamps='filename tick times 0.002 seconds after settling',policy_input=True)
            (self.folder/'camera.json').write_text(json.dumps(calib,indent=2))
        settings=carb.settings.get_settings()
        settings.set_bool('/rtx/post/dlss/execModeEnabled',False)
        settings.set_int('/rtx/post/aa/op',3)
        for _ in range(25):world.render()
    def capture(self,k):
        import cv2
        def write_image(path,arr,params=()):
            ok,data=cv2.imencode('.png',arr,params)
            if not ok:raise IOError(path)
            return path.write_bytes(data.tobytes())
        for _ in range(3):
            self.world.render()
        self.frames.append(k)
        if self.extra is not None and (k%200==0 or k in (980,1100,2860,3880,4080,5580,7160)):
            _,rgb,depth=self.extra
            x=rgb.get_data()[:,:,:3]
            z=depth.get_data().reshape(480,640)
            ok=np.isfinite(z)&(z>0)&(z<65.535)
            if x.shape!=(480,640,3) or ok.mean()<.25:raise RuntimeError("Empty camera stream")
            mm=np.rint(np.where(ok,z,0)*1000).astype(np.uint16)
            if not write_image(self.folder/f'{k:05d}-rgb.png',x[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,1]):raise IOError('RGB')
            if not write_image(self.folder/f'{k:05d}-depth.png',mm,[cv2.IMWRITE_PNG_COMPRESSION,1]):raise IOError('depth')
        for name,(rp,rgb) in self.products.items():
            x=np.ascontiguousarray(rgb.get_data()[:,:,:3])
            if x.shape!=(720,1280,3):raise ValueError(str(x.shape))
            if self.preview or k in (0,900,2000,4100,7140,8100):
                write_image(self.out/f'{name}-{k}.png',x[:,:,::-1])
            if not self.preview:
                if name not in self.streams:
                    from imageio_ffmpeg import get_ffmpeg_exe
                    exe=get_ffmpeg_exe()
                    self.streams[name]=subprocess.Popen([exe,'-loglevel','error','-nostdin','-f','rawvideo','-vcodec','rawvideo','-s','1280x720','-pix_fmt','rgb24','-r','25','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(self.out/(name+'.mp4'))],stdin=subprocess.PIPE)
                self.streams[name].stdin.write(x.tobytes())
    def close(self):
        for proc in self.streams.values():
            proc.stdin.close()
            if proc.wait()!=0:raise RuntimeError('Video encoding failed')
        np.savetxt(self.out/'frame_ticks.txt',self.frames,fmt='%d')
        # These annotators share a single Replicator graph. Kit owns it until app.close().
