"""Assemble a 96-second sampler from the full, already rendered episodes."""
import argparse
from pathlib import Path
import subprocess
import imageio_ffmpeg as ff
from .run import DEST, CODES, save

# Start time of an uninterrupted two-second segment of each film.
START = [1.70,3.47,6.7,.53,2.5,1.02,
         7.68,9.6,8.2,11.2,15.63,7.05,
         13.7,25.0,15.6,20.4,35.0,16.08,
         23.32,41.98,3.89,12.48,26.2,5.84,
         3.75,5.88,12.95,21.0,6.98,3.27,
         5.2,8.28,13.71,14.3,3.71,14.31,
         5.69,5.94,6.28,6.27,4.46,15.58,
         2.01,2.32,3.16,1.16,.82,1.1]
EXE=ff.get_ffmpeg_exe()


def make(root):
    index = []
    dst=root/"overview.mp4"
    command=[EXE,"-loglevel","error","-y","-f","rawvideo","-pix_fmt","yuv420p","-s","1280x720",
             "-r","15","-i","-","-an","-vcodec","libx264","-preset","fast","-crf","20",
             "-threads","3","-movflags","+faststart",str(dst)]
    out=subprocess.Popen(command,stdin=subprocess.PIPE)
    tiles=[]
    try:
        for j,(c,sec) in enumerate(zip(CODES,START,strict=True)):
            src=root/"videos"/(c+".mp4")
            seek=[EXE,"-loglevel","error","-xerror","-threads","2","-ss",str(sec),"-i",str(src)]
            frames=subprocess.check_output(seek+["-vf","scale=1280:720","-frames:v","30",
                  "-pix_fmt","yuv420p","-f","rawvideo","-"])
            if len(frames)!=1280*720*3//2*30:
                raise RuntimeError(c)
            out.stdin.write(frames)
            index.append(dict(code=c,overview_s=2*j,clip_start_s=sec,length_s=2))
            if c in ("A06","B01","C02","D02","E06","F01","G04","H06"):
                tiles.append(subprocess.check_output(seek+["-vf","crop=1152:648:10:98,scale=480:270",
                     "-frames:v","1","-pix_fmt","rgb24","-f","rawvideo","-"]))
    finally:
        out.stdin.close()
        if out.wait()!=0:
            raise RuntimeError("encoder")
    subprocess.run([EXE,"-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","480x270",
                    "-i","-","-vf","tile=4x2:margin=5:padding=5:color=0x081724","-frames:v","1","-q:v","2",
                    str(root/"contact.jpg")],input=b"".join(tiles),check=True)
    n,s=ff.count_frames_and_secs(str(dst))
    if n!=1440:
        raise ValueError((n,s))
    save(root/"chapters.json",index)
    print(n,s,dst.stat().st_size)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    make(p.parse_args().root)
