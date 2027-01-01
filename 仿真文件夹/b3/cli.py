"""One entry point for the viewer, smoke test, PPO training and reproducible replay."""
from argparse import ArgumentParser
from pathlib import Path
import json, time
import numpy as np
import mujoco as mj
from .env import Rescue
from . import cad, v03

def parser():
    p=ArgumentParser(description='B3 Rescue | MuJoCo')
    p.add_argument('mode',choices=['doctor','view','train','eval','replay','render','record'])
    p.add_argument('--stage',choices=['solo','approach','match'],default='match')
    p.add_argument('--team',choices=['red','blue','random'],default='random')
    p.add_argument('--spawn',type=int,choices=range(5),default=0,help='0: seeded draw')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--seconds',type=float,default=180)
    p.add_argument('--start-limit',type=float,default=0,help='optional referee time limit to leave corner')
    p.add_argument('--lip-mm',type=float,default=10)
    p.add_argument('--wall-mm',type=float,default=55)
    p.add_argument('--no-opponent',action='store_true')
    p.add_argument('--randomize',action='store_true')
    p.add_argument('--cad',default=None,help='off: lightweight W05; set B3_MODEL=legacy for an assembly.tsv directory')
    p.add_argument('--require-cad',action='store_true')
    p.add_argument('--camera',choices=['orbit','top','follow','camera','detail','free'],default='orbit')
    p.add_argument('--steps',type=int,default=65536)
    p.add_argument('--episodes',type=int,default=3)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='cpu')
    p.add_argument('--policy',type=Path,help='trusted local SB3 .zip only')
    p.add_argument('--run',type=Path,default=Path('runs/b3'))
    p.add_argument('--file',type=Path)
    p.add_argument('--manual',action='store_true',help='W/S, A/D, X, G gate; only in viewer')
    p.add_argument('--speed',type=float,default=1.)
    p.add_argument('--preview', action='store_true', help='Chinese UI: independent preview of updated PPO (train), or viewer (view)')
    p.add_argument('--ui-check', action='store_true', help='short hidden preview self-test; use with --preview')
    return p

def env_options(a):
    return dict(stage=a.stage,team=a.team,spawn=a.spawn,opponent=not a.no_opponent,
                randomize=a.randomize,max_seconds=a.seconds,lip=a.lip_mm/1000,
                wall=a.wall_mm/1000,start_limit=a.start_limit)

def train(a, stop=None):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv
    from stable_baselines3.common.callbacks import CheckpointCallback
    torch.set_num_threads(1)
    device = a.device
    if a.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA 不可用。请检查 NVIDIA 驱动与 CUDA 版 PyTorch；不会自动改用 CPU。')
        index = next((n for n in range(torch.cuda.device_count())
                      if '5060' in torch.cuda.get_device_name(n)), 0)
        torch.cuda.set_device(index)
        device = f'cuda:{index}'
        print('[B3] CUDA:', device, torch.cuda.get_device_name(index), flush=True)
    if not 1<=a.workers<=32 or a.steps<1:raise ValueError('steps/workers')
    if a.run.exists() and any(a.run.iterdir()):raise FileExistsError('Use a fresh --run for each experiment, including resume')
    a.run.mkdir(parents=True,exist_ok=True)
    opts=env_options(a)
    (a.run/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2),encoding='utf8')
    env=make_vec_env(Rescue,n_envs=a.workers,env_kwargs=dict(**opts,cad_path='off'),seed=a.seed,
                     monitor_dir=str(a.run),monitor_kwargs={'info_keywords':('score','opponent_score','reason','first_trip')},
                     vec_env_cls=SubprocVecEnv if a.workers>1 else DummyVecEnv,
                     vec_env_kwargs={"start_method":"spawn"} if a.workers>1 else None)
    try:
        if a.policy:
            policy=PPO.load(a.policy,env=env,device=device)
            policy.set_random_seed(a.seed)
        else:
            policy=PPO('MlpPolicy',env,n_steps=256,batch_size=64,n_epochs=5,learning_rate=.0003,
                       gamma=.995,gae_lambda=.95,ent_coef=.005,seed=a.seed,device=device,verbose=0 if a.preview else 1,
                       policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128])))
        cb=CheckpointCallback(save_freq=max(1,8192//a.workers),save_path=str(a.run),name_prefix='checkpoint')
        monitor = None
        if a.preview:
            from .feed import training_monitor
            monitor = training_monitor(policy, a, stop)
        interrupted = False
        try:
            policy.learn(total_timesteps=a.steps, reset_num_timesteps=not bool(a.policy),
                         callback=[cb, monitor] if monitor else cb)
        except KeyboardInterrupt:
            interrupted = True
            print('正在保存当前策略……')
        pending = a.run / 'policy.partial.zip'
        policy.save(pending)
        pending.replace(a.run / 'policy.zip')
        if monitor:
            monitor.emit('stopped' if interrupted or stop.is_set() else 'done')
        print('已保存:',a.run/'policy.zip','训练步数:',policy.num_timesteps,flush=True)
    finally:env.close()

def plan(a):
    if not a.policy:return None
    from stable_baselines3 import PPO
    return PPO.load(a.policy,device=a.device)

def action(e,o,policy):
    return e.driver() if policy is None else policy.predict(o,deterministic=True)[0]

def record(e,a):
    policy=plan(a);scores=[]
    for k in range(a.episodes if a.mode=='eval' else 1):
        seed=a.seed+k
        o,i=e.reset(seed=seed)
        acts=[]
        while True:
            act=action(e,o,policy);acts.append(act)
            o,r,t,tr,i=e.step(act)
            if t or tr:break
        print(json.dumps(dict(seed=seed,**i),ensure_ascii=False));scores.append(i['score'])
        if a.mode=='record':
            f=a.file or Path('rollout.npz')
            f.parent.mkdir(parents=True,exist_ok=True)
            with f.open('xb') as out:
                np.savez_compressed(out,actions=np.asarray(acts),options=json.dumps(env_options(a)),
                    seed=seed,version=mj.__version__,expected=json.dumps(i))
            print('Saved:',f)
    print('mean field score',np.mean(scores),'episodes',len(scores))

def show(e,a,replay=None):
    import mujoco.viewer
    policy=plan(a) if replay is None else None
    o,i=e.reset(seed=a.seed)
    ctrl={'v':0.,'w':0.,'gate':1.,'reset':False,'camera':a.camera,'pause':False}
    names=['free','orbit','top','follow','camera','detail']
    def key(code):
        if code<0 or code>=128:return
        c=chr(code).upper()
        if c in 'WS':ctrl['v']=np.clip(ctrl['v']+(.15 if c=='W' else -.15),-1,1)
        if c in 'AD':ctrl['w']=np.clip(ctrl['w']+(.15 if c=='A' else -.15),-1,1)
        if c=='X':ctrl['v']=ctrl['w']=0.
        if c=='G':ctrl['gate']*=-1
        if c=='R':ctrl['reset']=True
        if c=='P':ctrl['pause']=not ctrl['pause']
        if c=='C':ctrl['camera']=names[(names.index(ctrl['camera'])+1)%len(names)]
    print('Mouse: orbit/zoom in free camera | C: cameras | R: reset | P: pause | X: zero | W/S A/D: increments | G: gate')
    idx=0;finished=False
    with mujoco.viewer.launch_passive(e.m,e.d,key_callback=key,show_left_ui=True,show_right_ui=False) as view:
        view.cam.distance=3.9;view.cam.lookat[:]=[0,0,0];view.cam.elevation=-55;view.cam.azimuth=90
        while view.is_running():
            begin=time.perf_counter()
            with view.lock():
                if ctrl['reset']:
                    ctrl.update(v=0.,w=0.,reset=False,pause=False,gate=1.)
                    idx=0;finished=False;o,i=e.reset(seed=a.seed)
                camera=ctrl['camera']
                view.cam.type=mj.mjtCamera.mjCAMERA_FREE if camera=='free' else mj.mjtCamera.mjCAMERA_FIXED
                if camera!='free':view.cam.fixedcamid=e.m.camera(camera).id
                if not finished and not ctrl['pause']:
                    if replay is not None:act=replay[idx]
                    elif a.manual:act=np.clip([ctrl['v']-ctrl['w'],ctrl['v']+ctrl['w'],ctrl['gate']],-1,1)
                    else:act=action(e,o,policy)
                    o,r,t,tr,i=e.step(act);idx+=1
                    finished=t or tr or (replay is not None and idx>=len(replay))
                    if finished or i['events']:print(json.dumps(i,ensure_ascii=False))
            if hasattr(view,'set_texts'):
                view.set_texts([(mj.mjtFontScale.mjFONTSCALE_150.value,
                                 mj.mjtGridPos.mjGRID_TOPLEFT.value,
                                 f"B3  /  {i['team'].upper()}   {i['elapsed']:.1f}s   {i['score']} pts",
                                 f"   {i['reason'] or ('PAUSED' if ctrl['pause'] else a.stage.upper())}")])
            view.sync()
            time.sleep(max(0.,e.dt/a.speed-(time.perf_counter()-begin)))

def main(argv=None):
    a=parser().parse_args(argv)
    if a.speed<=0 or a.episodes<1:raise ValueError('speed/episodes must be positive')
    if a.ui_check and (not a.preview or (a.mode == 'train' and a.steps > 2048)):
        raise ValueError('--ui-check requires --preview and at most 2048 training steps')
    if a.preview:
        if a.mode not in ('train', 'view') or a.manual:
            raise ValueError('--preview supports train or view. For manual driving use view --manual.')
        from .panel import run
        return run(a)
    if a.mode=='train':train(a);return
    opts=env_options(a);replay=None
    if a.mode=='replay':
        with np.load(a.file or 'rollout.npz',allow_pickle=False) as f:
            opts=json.loads(str(f['options']));a.seed=int(f['seed']);a.stage=opts['stage']
            replay=f['actions'].copy()
            if str(f['version'])!=mj.__version__:print('Warning: different MuJoCo build; replay can diverge.')
    visual=a.mode in ('view','render','replay','doctor')
    path=a.cad if visual else 'off'
    if a.require_cad and not v03.available(path,cad):raise FileNotFoundError('Private CAD required')
    e=Rescue(**opts,cad_path=path)
    try:
        print('MJ',mj.__version__,'| W05 / V07R20 CAD groups' if v03.ACTIVE else '| SolidWorks components',e.mesh_count,'|',e.m.nbody,'bodies |',e.m.ngeom,'geoms')
        if a.mode=='doctor':
            o,i=e.reset(seed=a.seed)
            for _ in range(10):
                o,r,t,tr,i=e.step([.4,.4,.98])
                if t or tr:break
            assert e.observation_space.contains(o)
            print('Physics OK | 117D full-state teacher | NO MOTOR I/O')
        elif a.mode=='render':
            from PIL import Image
            e.reset(seed=a.seed)
            f=a.file or Path('frame.png')
            if f.exists():raise FileExistsError(f)
            Image.fromarray(e.render('orbit' if a.camera=='free' else a.camera,1080,1080)).save(f)
            print('Saved:',f)
        elif a.mode in ('eval','record'):record(e,a)
        else:show(e,a,replay)
    finally:e.close()

