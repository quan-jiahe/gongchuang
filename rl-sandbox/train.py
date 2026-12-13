"""Train or replay a NumPy Double DQN for B3. No hardware interfaces."""
import argparse, json, importlib.metadata, random
from collections import deque
from pathlib import Path
from statistics import mean
import numpy as np
from arena import Arena, ACTIONS, expert

ARCH=1
DEFAULT="runs/policy.npz"


class Brain:
    def __init__(self, width, seed, hidden=96):
        self.rng=np.random.default_rng(seed)
        self.params=[self.rng.normal(0,(2/width)**.5,(width,hidden)).astype(np.float32),
                     np.zeros(hidden,np.float32),
                     self.rng.normal(0,(1/hidden)**.5,(hidden,len(ACTIONS))).astype(np.float32),
                     np.zeros(len(ACTIONS),np.float32)]
        self.m=[np.zeros_like(w) for w in self.params]
        self.v=[np.zeros_like(w) for w in self.params]
        self.t=0
    def forward(self,x,params=None):
        w,b,v,c=self.params if params is None else params
        h=np.maximum(0,x@w+b)
        return h,h@v+c
    def action(self,x):
        return int(self.forward(np.asarray(x,dtype=np.float32))[1].argmax())
    def optimize(self,x,h,grad,lr):
        w,b,v,c=self.params
        g_hidden=(grad@v.T)*(h>0)
        gradients=(x.T@g_hidden,g_hidden.sum(axis=0),h.T@grad,grad.sum(axis=0))
        self.t+=1
        for i,g in enumerate(gradients):
            g=np.clip(g,-5,5)
            self.m[i]=.9*self.m[i]+.1*g
            self.v[i]=.999*self.v[i]+.001*g*g
            self.params[i]-=lr*(self.m[i]/(1-.9**self.t))/(np.sqrt(self.v[i]/(1-.999**self.t))+1e-8)
    def imitate(self,x,y):
        h,q=self.forward(x)
        scores=np.exp(q-q.max(axis=1,keepdims=True))
        scores/=scores.sum(axis=1,keepdims=True)
        scores[np.arange(len(y)),y]-=1
        self.optimize(x,h,scores/len(y),.001)
    def update(self,x,a,r,x2,d,target,gamma):
        steps=np.arange(len(a))
        h,out=self.forward(x)
        next_a=self.forward(x2)[1].argmax(axis=1)
        expected=r+gamma*(1-d)*self.forward(x2,target)[1][steps,next_a]
        err=out[steps,a]-expected
        grad=np.zeros_like(out)
        grad[steps,a]=np.clip(err,-1,1)/len(a)
        self.optimize(x,h,grad,.0004)
        return float(np.mean(np.where(np.abs(err)<1,.5*err**2,np.abs(err)-.5)))
    def save(self,path):
        p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(p,version=np.array(ARCH),w=self.params[0],b=self.params[1],v=self.params[2],c=self.params[3])
    @classmethod
    def load(cls,path,width):
        with np.load(path,allow_pickle=False) as a:
            if int(a["version"])!=ARCH or a["w"].shape[0]!=width or a["c"].shape!=(len(ACTIONS),):
                raise SystemExit("Checkpoint does not match arena observation/actions.")
            brain=cls(width,0,a["w"].shape[1])
            brain.params=[a[k].copy() for k in ("w","b","v","c")]
        return brain


def initial_demos(seed,first,full,n):
    rows=[]
    rng=random.Random(seed)
    for i in range(n):
        a=first if i<n//2 else full
        x=a.reset(rng.randrange(1_000_000))
        for _ in range(220):
            act=expert(a)
            y,r,done,_=a.step(act)
            rows.append((x,act,r,y,done))
            x=y
            if done: break
    return rows


def train(a):
    rng=random.Random(a.seed)
    first=Arena("first",opponent=False)
    full=Arena("full",opponent=True)
    width=len(first.reset(a.seed))
    brain=Brain(width,a.seed)
    replay=deque(maxlen=30_000)
    if a.resume:
        brain=Brain.load(a.resume,width)
    if a.demos:
        demos=initial_demos(a.seed^8392,first,full,a.demos)
        replay.extend(demos)
        x=np.asarray([r[0] for r in demos],np.float32)
        y=np.asarray([r[1] for r in demos],np.int64)
        for _ in range(250):
            k=brain.rng.integers(0,len(x),64)
            brain.imitate(x[k],y[k])
        print(f"Warm start: {len(demos)} planner transitions (simulator-only).",flush=True)
    target=[w.copy() for w in brain.params]
    def new_episode(t):
        current=first if a.stage=="first" or (a.stage=="curriculum" and t<a.steps*.25) else full
        return current,current.reset(rng.randrange(1_000_000))
    env,s=new_episode(0)
    logs=[]; eps=0.; total=0.; last_loss=None
    for t in range(1,a.steps+1):
        eps=max(.08,.7-.62*t/max(1,a.steps*.85))
        # Early episodes mix planner actions; evaluation is always pure greedy without the planner.
        u=rng.random()
        if a.demos and u<max(0,.32*(1-t/max(1,a.steps*.70))):
            action=expert(env)
        elif u<eps:
            action=rng.randrange(len(ACTIONS))
        else:
            action=brain.action(s)
        y,r,done,info=env.step(action)
        replay.append((s,action,r,y,done)); s=y; total+=r
        if len(replay)>=128 and t%4==0:
            batch=rng.sample(replay,64)
            x,act,rw,nxt,term=zip(*batch)
            last_loss=brain.update(np.asarray(x,np.float32),np.asarray(act),np.asarray(rw,np.float32),
                                   np.asarray(nxt,np.float32),np.asarray(term,np.float32),target,.985)
        if t%250==0: target=[w.copy() for w in brain.params]
        if done:
            logs.append(dict(step=t,stage=env.stage,reward=round(total,3),epsilon=round(eps,4),**info))
            if len(logs)==1 or len(logs)%10==0:
                print(f"{t}/{a.steps} steps | {env.stage} | score {info['score']} | {info['reason']}",flush=True)
            env,s=new_episode(t); total=0.
    brain.save(a.model)
    report=dict(steps=a.steps,seed=a.seed,demos=a.demos,last_loss=last_loss,episodes=logs)
    Path(a.model).with_suffix(".train.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"Saved {a.model} ({len(logs)} completed training matches).",flush=True)


def evaluate(a):
    env=Arena(a.stage,opponent=(a.stage=="full"))
    width=len(env.reset(a.seed))
    brain=Brain.load(a.model,width) if a.policy=="learned" else None
    rng=random.Random(a.seed^15051)
    report=[]
    for i in range(a.episodes):
        x=env.reset(a.seed+i)
        frames=[env.snapshot()] if a.replay and i==0 else None
        rsum=0.
        while not env.done:
            choice=expert(env) if a.policy=="expert" else (rng.randrange(len(ACTIONS)) if brain is None else brain.action(x))
            x,r,_,info=env.step(choice); rsum+=r
            if frames is not None: frames.append(dict(action=ACTIONS[choice],reward=r,**env.snapshot()))
        if frames is not None:
            from replay import render
            render(a.replay,frames)
        report.append(dict(seed=a.seed+i,first_complete=env.first,total_reward=round(rsum,3),**info))
    print(json.dumps(dict(policy=a.policy,stage=a.stage,mean_score=mean(r["score"] for r in report),
                          first_delivery_rate=mean(r["first_complete"] for r in report),
                          danger_terminations=sum(r["reason"]=="danger_delivered_or_out" for r in report),
                          summary=report),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    tr=sub.add_parser("train"); ev=sub.add_parser("eval")
    for s in tr,ev:
        s.add_argument("--model",default=DEFAULT)
        s.add_argument("--seed",type=int,default=123 if s is tr else 60001)
    tr.add_argument("--steps",type=int,default=60_000)
    tr.add_argument("--demos",type=int,default=16)
    tr.add_argument("--stage",choices=("first","full","curriculum"),default="curriculum")
    tr.add_argument("--resume",help="Warm-start weights, not optimizer state")
    ev.add_argument("--policy",choices=("expert","random","learned"),default="learned")
    ev.add_argument("--stage",choices=("first","full"),default="full")
    ev.add_argument("--episodes",type=int,default=10)
    ev.add_argument("--replay",help="Self-contained HTML replay of first match")
    a=p.parse_args()
    if not str(a.model).endswith(".npz"): p.error("--model must end with .npz")
    if a.command=="train":
        if a.steps<1 or a.demos<0: p.error("--steps must be positive and --demos nonnegative")
        train(a)
    else:
        if a.episodes<1: p.error("--episodes must be positive")
        evaluate(a)


if __name__=="__main__":
    main()

