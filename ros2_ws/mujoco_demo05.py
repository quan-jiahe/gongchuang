"""Run Demo 05 against the original B3 MuJoCo Gym environment, CPU only."""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src/b3_robot'),str(ROOT.parent/'仿真文件夹')]
from b3.env import Rescue
from b3.field import goal
from b3 import v03
from b3_robot.mission import Mission,Observation,OPEN,FLAT,DOWN

def run(e,seed,baseline=False,frame=None):
    e.reset(seed=seed)
    # True car origin to fence distances. Original 2D reference is 13 cm ahead.
    m=Mission(staging=.45,release=.27,push_end=.173) if baseline else Mission(
        staging=.30,release=.12,push_end=.023)
    offset=round(float(e.d.xpos[e.car,0]-e.d.xpos[e.bids[0],0]),5)
    states=[]
    camera=DOWN
    sign=1 if e.team=='red' else -1
    peak=-10
    for tick in range(500):
        d=e.d
        xy=d.xpos[e.car,:2]
        rot=d.xmat[e.car].reshape(3,3)[:2,:2]
        yaw=math.atan2(rot[1,0],rot[0,0])
        ang=sign*math.pi/2-yaw
        ang=math.atan2(math.sin(ang),math.cos(ang))
        x,y=goal(e.team,'green')
        zf,zl=([x,1.14*sign]-xy)@rot
        f,l=(d.xpos[e.bids[0],:2]-xy)@rot
        gate=d.joint('tilt').qpos[0]/v03.OPEN
        pocket=('green',) if .02<f<.13 and abs(l)<.075 else ()
        obs=Observation(OPEN if gate>.9 else FLAT if gate<.1 else 165,
                        camera,pocket,(f-.06,l),(zf,zl,ang),None)
        s=m.state
        cmd=m.step(obs)
        speed=cmd.step/.1/(16*.042)
        camera=cmd.camera
        diff=cmd.turn*(.0845/(.1*16*.042) if baseline else 5.5)
        action=[speed-diff,speed+diff,-1 if cmd.gate==OPEN else 1]
        if s!= (states[-1] if states else None):states.append(s)
        peak=max(peak,sign*d.xpos[e.bids[0],1])
        for _ in range(2):
            if frame:frame(e,s)
            _,_,end,limit,info=e.step(action)
            if end or limit:break
        if end or limit or m.state=='UNCONFIRMED':break
    result=dict(meshes=e.mesh_count,stage=e.stage,randomize=e.randomize,baseline=baseline,offset=offset,
                team=e.team,seed=seed,score=info['score'],reason=info['reason'] or m.state,
                seconds=info['elapsed'],delivered=info['delivered'],peak_y=round(float(peak),4),states=states)
    return result


def batch(n,cad):
    results=[]
    for stage,noise,baseline in [('solo',False,True),('approach',False,True),
                                 ('solo',False,False),('approach',False,False),('approach',True,False)]:
        if cad and baseline:continue
        cases=[]
        for team in ('red','blue'):
            e=Rescue(stage=stage,team=team,opponent=False,randomize=noise,max_seconds=25,cad_path=None if cad else "off")
            try:
                for seed in range(n):
                    cases.append(run(e,seed,baseline))
            finally:e.close()
        results.extend(cases)
        passed=[x for x in cases if x['score']==5 and x['delivered']==1 and x['reason']=='cleared']
        print(stage,'randomized' if noise else 'standard','baseline' if baseline else 'tuned',
              len(passed),'/',len(cases),flush=True)
    (ROOT/('mujoco05-cad.json' if cad else 'mujoco05-results.json')).write_text(json.dumps(results,indent=2),encoding='utf8')


def replay():
    import subprocess
    import mujoco as mj
    from PIL import Image,ImageDraw,ImageFont
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',24)
    title=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',32)
    names=dict(OPEN='开启前门',SCOOP='对准收拢',SECURE='确认绿块',TRANSPORT='地面运输',
               DOCK='对准围栏',RELEASE='打开前门',PUSH='向前推送',BACK='后退',
               REACQUIRE='重新收拢',VERIFY='复核',UNCONFIRMED='未确认')
    e=Rescue(stage='approach',team='red',opponent=False,cad_path=None,max_seconds=25)
    camera=mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.azimuth=-30
    camera.elevation=-66
    camera.distance=1.19
    camera.lookat[:]=[-.155,.80,.045]
    with mj.Renderer(e.m,height=720,width=1280) as renderer, subprocess.Popen([
            'ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
            '-r','20','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','18',
            '-movflags','+faststart',str(ROOT/'MuJoCo-Demo05.mp4')],stdin=subprocess.PIPE) as video:
        def show(env,state):
            renderer.update_scene(env.d,camera=camera)
            img=Image.fromarray(renderer.render())
            draw=ImageDraw.Draw(img)
            draw.rectangle((0,0,1280,75),fill='#0b1b29')
            draw.text((32,15),'B3   /   MuJoCo  05     '+names[state],font=title,fill='#74edc6')
            draw.text((870,20),f'红队   ·   偏置起点       {env.elapsed:05.2f} s',font=font,fill='white')
            video.stdin.write(img.tobytes())
            show.last=img
        result=run(e,0,frame=show)
        print(result)
        img=show.last
        draw=ImageDraw.Draw(img)
        draw.rectangle((0,637,1280,720),fill='#0b1b29')
        draw.text((34,654),f"沙盘裁判   {result['reason']}      得分   {result['score']}      用时   {result['seconds']} s",font=title,fill='white')
        for _ in range(40):video.stdin.write(img.tobytes())
    e.close()
    if video.returncode:raise RuntimeError('ffmpeg')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,default=10)
    p.add_argument('--cad',action='store_true')
    p.add_argument('--video',action='store_true')
    args=p.parse_args()
    assert v03.ACTIVE and args.seeds>0
    if args.video:replay()
    else:batch(args.seeds,args.cad)
