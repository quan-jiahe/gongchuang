"""Gymnasium environment with physical tyres, a front pusher and independently colliding blocks."""
from math import cos,sin,atan2,pi
import gymnasium as gym
import numpy as np
import mujoco as mj
from .scene import scene
from . import v03
from .field import layout,corners,start,goal,POINTS
from .rules import Judge,zone,violation

def rect(v):
    return (min(v[:,0]),min(v[:,1]),max(v[:,0]),max(v[:,1]))

class Rescue(gym.Env):
    metadata={'render_modes':['rgb_array'],'render_fps':20}
    dt=.05
    def __init__(self,stage='match',team='random',spawn=0,cad_path='off',opponent=True,
                 randomize=False,lip=.010,wall=.055,max_seconds=180,render_mode=None,start_limit=0):
        if stage not in ('solo','approach','match'):raise ValueError(stage)
        if team not in ('random','red','blue') or spawn not in range(5):raise ValueError('team/spawn')
        if not 0<max_seconds<=180:raise ValueError('duration')
        if start_limit<0:raise ValueError('start_limit')
        self.start_limit=start_limit
        self.stage,self.team_opt,self.spawn_opt=stage,team,spawn
        self.use_rival=opponent and stage=='match'
        self.randomize=randomize;self.max_seconds=max_seconds
        self.render_mode=render_mode;self.renderer=None
        self.m,self.mesh_count=scene(cad_path,lip=lip,wall=wall,opponent=self.use_rival)
        m=self.m; self.d=mj.MjData(m)
        self.targets=layout();self.nobj=20 if stage=='match' else 1
        self.bids=np.array([m.body(f'item{i}').id for i in range(20)])
        self.q=m.jnt_qposadr[m.body_jntadr[self.bids]]
        self.v=m.jnt_dofadr[m.body_jntadr[self.bids]]
        self.verts=[corners(t.kind) for t in self.targets]
        self.active_id={int(b):i for i,b in enumerate(self.bids)}
        self.car=m.body('car').id
        self.rival=m.body('rival_car').id if self.use_rival else -2
        self.roots=m.body_rootid[m.geom_bodyid]
        self.walls={m.geom(f'perimeter{axis}{s}').id for axis in 'xy' for s in [-1,1]}
        self.bumpids={m.geom(f'bump{i}').id for i in range(24)}
        self.action_space=gym.spaces.Box(-1.,1.,(3,),dtype=np.float32)
        self.observation_space=gym.spaces.Box(-1.,1.,(20*5+17,),dtype=np.float32)
        self.nominal_friction=m.geom_friction.copy()
        self.step_count=round(self.dt/m.opt.timestep)
        self.footprint=np.array([[x,y] for x in (-.1388,.1388) for y in (-.1271,.1271)])
        if v03.ACTIVE:
            self.footprint=np.array([[x,y] for x in (-.14595,.14675) for y in (-.123,.105)])
        self.item_geom=np.array([m.geom('shape'+str(i)).id for i in range(20)])
        for i in range(self.nobj,20):
            g=self.item_geom[i]
            m.geom_contype[g]=m.geom_conaffinity[g]=0
            m.geom_rgba[g,3]=0
            m.body_gravcomp[self.bids[i]]=1
        self.saved_rgba=m.geom_rgba.copy()

    def set_pose(self,bid,x,y,z,ang=0):
        m,d=self.m,self.d
        j=m.body_jntadr[bid];q=m.jnt_qposadr[j];v=m.jnt_dofadr[j]
        d.qpos[q:q+7]=[x,y,z,cos(ang/2),0,0,sin(ang/2)]
        d.qvel[v:v+6]=0
    def place(self,i,x,y,angle=0):
        self.set_pose(self.bids[i],x,y,.00025 if self.targets[i].kind=='black' else .02025,angle)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        options=options or {}
        m,d=self.m,self.d
        mj.mj_resetData(m,d)
        m.geom_rgba[:]=self.saved_rgba
        m.body_gravcomp[self.bids[:self.nobj]]=0
        self.team=options.get('team',self.team_opt)
        if self.team=='random':self.team=str(self.np_random.choice(['red','blue']))
        self.spawn=int(options.get('spawn',self.spawn_opt) or self.np_random.integers(1,5))
        self.judge=Judge(self.team)
        self.elapsed=0.; self.idle=0.;self.contact_time=0.;self.action=np.zeros(3)
        self.went_out=False;self.bump_contacts=0;self.episode_return=0.
        self.tracked=set();self.previous_contacts=set();self.rival_first=True
        self.prev_near=set();self.turn_held=0.;self.illegal_duration=0.
        m.geom_friction[:]=self.nominal_friction
        self.efficiency=np.ones(2)
        if self.randomize:
            # Same court; vary only calibration, tyre/floor friction and motor gain.
            m.geom_friction[:,0]*=self.np_random.uniform(.86,1.14)
            self.efficiency=self.np_random.uniform(.92,1.05,size=2)
        for i in range(20):
            t=self.targets[i]
            if i>=self.nobj:self.set_pose(self.bids[i],i+4,0,-2)
            else:self.place(i,t.x,t.y,t.yaw)
        self.set_pose(self.car,*self.start_pose(self.spawn))
        if self.use_rival:self.set_pose(self.rival,*self.start_pose(5-self.spawn))
        if self.stage!='match':
            s=1 if self.team=='red' else -1
            off=self.np_random.uniform(-.17,.17) if self.stage=='approach' else self.np_random.uniform(-.008,.008)
            self.set_pose(self.car,-.155*s+off,.35*s,.001,s*pi/2)
            self.place(0,-.155*s,.645*s)
        for pre in (['','rival_'] if self.use_rival else ['']):
            d.joint(pre+'tilt').qpos[0]=0. if v03.ACTIVE else .37
            d.ctrl[m.actuator(pre+'gateServo').id]=0. if v03.ACTIVE else .37
        mj.mj_forward(m,d)
        self.prev_xy=d.xpos[self.car,:2].copy()
        self.prev_dir=d.xmat[self.car,[0,3]].copy()
        self.focus=self.select_target()
        self.potential=self.value(self.focus)
        return self.obs(),self.info()

    def start_pose(self,index):
        x,y,a=start(index);return x,y,.001,a
    def select_target(self,enemy=False):
        pos=self.d.xpos[self.rival if enemy else self.car,:2]
        first=self.rival_first if enemy else self.judge.first
        items=[i for i in range(self.nobj) if i not in self.judge.done and
               self.targets[i].kind not in ('danger',) and (not first or self.targets[i].kind=='green')]
        if not items:return None
        return min(items,key=lambda i: np.linalg.norm(pos-self.d.xpos[self.bids[i],:2])-.012*POINTS[self.targets[i].kind])
    def value(self,i):
        if i is None:return 0.
        d=self.d
        p=d.xpos[self.bids[i],:2]
        g=np.array(goal(self.team,self.targets[i].kind))
        u=g-p;dist=np.linalg.norm(u);u=u/max(dist,.0001)
        tip=d.xpos[self.car,:2]+.133*d.xmat[self.car,[0,3]]
        # Reward only reductions, not repeated occupancy. Avoid paying to circle.
        alignment=float(d.xmat[self.car,[0,3]]@u)
        return -2.0*np.linalg.norm(tip-(p-.020*u))-6.0*dist+.2*alignment
    def obs(self):
        d=self.d;b=self.car
        p=d.xpos[b,:2];R=d.xmat[b].reshape(3,3)[:2,:2]
        rival=(d.xpos[self.rival,:2]-p)@R/4.25 if self.use_rival else np.zeros(2)
        out=[*p/1.5,*R[:,0],*(d.qvel[:2]@R)/1.2,d.qvel[5]/8,d.joint('tilt').qpos[0],
             1 if self.team=='red' else -1,int(self.judge.first),self.elapsed/180,self.idle/15,
             *rival,*self.action]
        # Ordered slots: 8 green, 4 orange, 4 danger, 4 black. Privileged simulated state.
        for i in range(20):
            if i>=self.nobj or i in self.judge.done:out.extend([0.]*5);continue
            xy=d.xpos[self.bids[i],:2]
            out.extend([*((xy-p)@R/4.25),*((np.asarray(goal(self.team,self.targets[i].kind))-xy)@R/4.25),1.])
        return np.clip(out,-1,1).astype(np.float32)
    def driver(self,enemy=False):
        # Demonstration only; no forced translations, no object attachment.
        i=self.select_target(enemy); d=self.d; b=self.rival if enemy else self.car
        if i is None:return np.array([0.,0.,.95])
        team=self.judge.other if enemy else self.team
        p=d.xpos[b,:2];R=d.xmat[b].reshape(3,3)[:2,:2]
        t=d.xpos[self.bids[i],:2]
        vec=np.array(goal(team,self.targets[i].kind))-t
        u=vec/max(.0001,np.linalg.norm(vec))
        delta=t-p;dist=np.linalg.norm(delta)
        aligned=delta@u/max(dist,.0001)
        point=t+.055*u if aligned>.83 or dist<.175 else t-.24*u
        z=(point-p)@R;ang=atan2(z[1],z[0])
        turn=np.clip(ang*.64,-.56,.56)
        speed=max(0.,cos(ang))**4*(.36 if dist<.25 else .63)
        if dist<.20 and aligned<.2:speed=-.20
        if enemy and np.linalg.norm(d.xpos[self.car,:2]-p)<.34:speed=-.16
        return np.clip([speed-turn,speed+turn,.98],-1,1)
    def contacts(self):
        touched=set();enemy=False;wall=False;bump=False
        for g1,g2 in self.d.contact.geom:
            root1,root2=self.roots[g1],self.roots[g2]
            if root1!=self.car and root2!=self.car:continue
            other,geom=(root2,g2) if root1==self.car else (root1,g1)
            if other==self.rival:enemy=True
            if geom in self.walls:wall=True
            if geom in self.bumpids:bump=True
            if other in self.active_id:touched.add(self.active_id[other])
        return touched,enemy,wall,bump
    def respawn(self,i):
        d=self.d
        other=[self.car]+([self.rival] if self.use_rival else [])+[b for j,b in enumerate(self.bids[:self.nobj]) if i!=j]
        for _ in range(300):
            p=self.np_random.uniform(-.45,.45,size=2)
            if all(np.linalg.norm(d.xpos[b,:2]-p)>(.25 if b in (self.car,self.rival) else .105) for b in other):
                self.place(i,*p,self.np_random.uniform(-pi,pi))
                return
        self.judge.finish('respawn_failed')
    def snapshots(self):
        d=self.d
        out={}
        for i in range(self.nobj):
            bid=self.bids[i];p=d.xpos[bid];R=d.xmat[bid].reshape(3,3)
            vertices=self.verts[i]@R.T+p
            stable=(np.linalg.norm(d.qvel[self.v[i]:self.v[i]+3])<.13 and min(vertices[:,2])<.006)
            out[i]=(self.targets[i].kind,rect(vertices),stable)
        return out
    def info(self):
        j=self.judge
        return dict(score=j.score,opponent_score=j.other_score,first_trip=j.first,elapsed=round(self.elapsed,3),
                    team=self.team,spawn=self.spawn,events=list(j.events),reason=j.reason,delivered=len(j.done),
                    contacts=sorted(self.previous_contacts),bump_steps=self.bump_contacts,
                    shaped_return=round(self.episode_return,5),cad_components=self.mesh_count)
    def step(self,action):
        if self.judge.reason or self.elapsed>=self.max_seconds:raise RuntimeError('Call reset after episode')
        a=np.asarray(action,dtype=float)
        if a.shape!=(3,) or not np.all(np.isfinite(a)):raise ValueError('Expected 3 finite actions')
        a=np.clip(a,-1,1)
        d,m,j=self.d,self.m,self.judge
        old_control=self.action.copy();self.action=a
        d.ctrl[:2]=np.clip(a[:2]*16*self.efficiency,-17,17)
        d.ctrl[2]=v03.gate_cmd(a[2]) if v03.ACTIVE else -.175+.575*a[2]
        if self.use_rival:
            other=self.driver(True);d.ctrl[3:5]=other[:2]*15;d.ctrl[5]=v03.gate_cmd(other[2]) if v03.ACTIVE else -.175+.575*other[2]
        # Sample contact during the control tick, not only its last frame.
        touched=set();enemy=wall=bump=False
        for n in [self.step_count//5]*5:
            mj.mj_step(m,d,nstep=n)
            contacts,e,w,b=self.contacts();touched.update(contacts);enemy|=e;wall|=w;bump|=b
        if not np.all(np.isfinite(d.qpos)):raise FloatingPointError('Invalid MuJoCo state')
        self.elapsed=round(self.elapsed+self.dt,6);self.bump_contacts+=int(bump)
        xy=d.xpos[self.car,:2];R=d.xmat[self.car].reshape(3,3)[:2,:2]
        self.idle=self.idle+self.dt if np.linalg.norm(xy-self.prev_xy)<.00035 and np.linalg.norm(R[:,0]-self.prev_dir)<.004 else 0.
        self.prev_xy=xy.copy();self.prev_dir=R[:,0].copy()
        self.contact_time=self.contact_time+self.dt if enemy else 0.
        if v03.ACTIVE:
            self.footprint[2:,0]=v03.front(d.joint('tilt').qpos[0])
        body_bounds=rect(self.footprint@R.T+xy)
        items=self.snapshots()
        before=j.score;gift=j.other_score
        previous_done=set(j.done)
        # Sustained near-mouth contact approximates a single transfer; do not count remote blocks.
        contact_load={i for i in touched if i not in j.done and self.targets[i].kind!='danger' and
                      ((d.xpos[self.bids[i],:2]-xy)@R)[0]>.035}
        respawn=j.check(items,body_bounds,contact_load,self.dt)
        moved=[items[i][0] for i in contact_load if np.linalg.norm(d.qvel[self.v[i]:self.v[i]+2])>.012]
        illegal=violation(moved,j.first) if moved else None
        self.illegal_duration=self.illegal_duration+self.dt if illegal else 0.
        if self.illegal_duration>=.15:j.finish(illegal)
        if self.stage=='match':
            sx,sy,_=start(self.spawn)
            self.went_out|=bool(np.any(np.abs(xy-[sx,sy])>.15))
            if self.start_limit and not self.went_out and self.elapsed>=self.start_limit:j.finish('start_timeout')
        if j.other_score>gift:self.rival_first=False
        if self.contact_time>10:
            self.set_pose(self.car,*self.start_pose(self.spawn));self.set_pose(self.rival,*self.start_pose(5-self.spawn))
            self.contact_time=0.;j.event('separate')
        if self.idle>=15-1e-8:j.finish('stationary')
        if d.xmat[self.car,8]<.25 or max(abs(xy))>1.55:j.finish('loss_of_control')
        if self.elapsed>=180 and not j.reason:j.finish('time')
        after=self.value(self.focus)
        progress=float(after-self.potential)
        # No free shaping on teleport or a focus change.
        if respawn or self.contact_time>10 or any(x[0]=='separate' for x in j.events):progress=0.
        for i in respawn:self.respawn(i)
        for i in j.done-previous_done:
            # Preserve locked delivery points and remove banked objects from active play.
            self.set_pose(self.bids[i],5+i,0,-2);m.geom_rgba[self.item_geom[i],3]=0
            m.body_gravcomp[self.bids[i]]=1
        if respawn or j.done!=previous_done or any(e[0]=='separate' for e in j.events):mj.mj_forward(m,d)
        if self.focus in j.done or self.focus in respawn or self.focus is None or round(self.elapsed*20)%20==0:
            self.focus=self.select_target()
        self.potential=self.value(self.focus)
        hazard=any(self.targets[i].kind=='danger' for i in touched)
        reward=3.*(j.score-before)-1.*(j.other_score-gift)+np.clip(progress,-.6,.6)
        reward-=.002+.001*float(a[:2]@a[:2])+.001*float(np.square(a-old_control).sum())
        reward-=.05*enemy+.035*wall+.35*hazard
        if j.reason and j.reason not in ('cleared','time'):reward-=30.
        if j.reason=='cleared' and j.score>0:reward+=5.
        self.previous_contacts=touched;self.episode_return+=float(reward)
        terminated=bool(j.reason and j.reason!='time')
        truncated=bool(not terminated and self.elapsed>=self.max_seconds)
        return self.obs(),float(reward),terminated,truncated,self.info()

    def render(self,camera='orbit',width=960,height=720):
        if self.renderer is None:self.renderer=mj.Renderer(self.m,height=height,width=width)
        self.renderer.update_scene(self.d,camera=camera)
        return self.renderer.render()
    def close(self):
        if self.renderer is not None:self.renderer.close();self.renderer=None

