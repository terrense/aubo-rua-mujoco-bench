"""CPU-only check. stdout is a single JSON document for the GPU launcher."""
from pathlib import Path
import sys,json,argparse
from inventory import fingerprint,HERE,UPSTREAM

def check(render=False):
    files=fingerprint()
    sys.path.insert(0,str(HERE/'vendor'))
    import numpy,mujoco
    from benchmark.workshop import runtime,judge,geometry
    if mujoco.__version__!='3.3.7':
        raise ValueError('MuJoCo 3.3.7 required for the workshop controller')
    if not Path(runtime.__file__).resolve().is_relative_to(HERE/'vendor'):
        raise ValueError('Wrong workshop import')
    model=geometry.model('018_microphone')
    if model.nq!=31 or model.nv!=30 or model.nu!=20 or len(judge.ORDER)!=19:
        raise ValueError('Wrong workshop model or judge')
    import rig
    for arm in (0,1):
        if rig.params(arm).shape!=(8,6):raise ValueError('Mismatch in physical arm joints')
    with numpy.load(rig.DATA/'links.npz',allow_pickle=False) as mesh:
        for i in range(2):
            for k in range(7):
                if not len(mesh[f'a{i}l{k}c']):raise ValueError('Missing arm link')
    info=dict(python=sys.version.split()[0],numpy=numpy.__version__,mujoco=mujoco.__version__,
              upstream=UPSTREAM,files=len(files),stages=len(judge.ORDER),geometries=model.ngeom)
    if render:
        import imageio_ffmpeg
        info.update(imageio_ffmpeg=imageio_ffmpeg.__version__,
                    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe())
    return info

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render',action='store_true')
    print(json.dumps(check(parser.parse_args().render)))

