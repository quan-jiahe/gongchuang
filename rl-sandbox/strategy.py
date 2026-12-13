"""Hierarchical RL: learn which object to rescue; plan motion and legal push paths."""
import argparse
import json
from pathlib import Path
import random
from statistics import mean
from arena import Arena, Box, DIR, POINTS, ACTIONS, man, add, travel, box_route
from replay import render

OPTIONS=("fastest","highest_value","core_first","casualty_first","green_first")
VERSION=1


def route(arena,b):
    steps=box_route(arena,b)
    if not steps: return None,None
    turn=steps[0]
    a=travel(arena,add(b.pos,DIR[turn],-1),turn)
    return (1 if a==0 else a),len(steps)


def choices(env):
    # Targets blocked by other cargo, a wall or the opponent are not selectable.
    reachable=[]
    for b in sorted(env.deliverables(),key=lambda t:man(env.pos,t.pos)+man(t.pos,env.own_goal(t.kind))):
        a,pushes=route(env,b)
        if a is not None:
            cost=man(env.pos,b.pos)+pushes+1
            reachable.append((b,cost))
    if not reachable: return []
    keys=(
        lambda x:(x[1],-POINTS[x[0].kind]),
        lambda x:(-POINTS[x[0].kind]/x[1],x[1]),
        lambda x:(x[0].kind!="core",x[1]),
        lambda x:(x[0].kind!="casualty",x[1]),
        lambda x:(x[0].kind!="ordinary",x[1]),
    )
    return [min(reachable,key=k)[0] for k in keys]


def state(env,targets):
    # Discrete abstraction for target priorities. Pose/map are simulation-only truth.
    cats=[b.kind[0] for b in targets]
    blocks=sum(b.kind=="danger" and man(b.pos,env.pos)<4 for b in env.boxes)
    time_left=max(0,env.max_steps-env.steps)
    gap=min(2,man(env.pos,targets[0].pos)//5) if targets else 0
    return json.dumps([int(env.first),int(time_left<240),int(blocks>0),gap,*cats],separators=(",",":"))


def execute(env,target,frames=None):
    """An option lasts until delivery, no progress, or 90 ticks."""
    reward=0.;ticks=0;stuck=0
    for _ in range(90 if target else 1):
        old=(env.pos,env.heading,target.pos if target else None)
        if target and target not in env.boxes: break
        if target:
            action,_=route(env,target)
            if action is None: break
        else:
            # No legal option: yield one tick so a scripted opponent can clear a route.
            action=0
        _,r,_,_=env.step(action)
        reward+=r;ticks+=1
        if frames is not None: frames.append(dict(action=ACTIONS[action],reward=r,**env.snapshot()))
        if env.done or (target and target not in env.boxes): break
        new=(env.pos,env.heading,target.pos if target else None)
        stuck=stuck+1 if old==new else 0
        if stuck>=3: break
    if not ticks and not env.done:
        _,r,_,_=env.step(0);reward+=r;ticks=1
        if frames is not None: frames.append(dict(action="wait",reward=r,**env.snapshot()))
    return reward,ticks


def greedy(q):
    return max(range(len(OPTIONS)),key=lambda a:q[a])


def episode(env,seed,table,rng,epsilon=0.,training=False,frames=None,policy="learned"):
    env.reset(seed)
    if frames is not None: frames.append(env.snapshot())
    score_reward=0.;selected={k:0 for k in OPTIONS}
    targets=choices(env)
    while not env.done:
        s=state(env,targets)
        row=table.setdefault(s,[0.]*len(OPTIONS)) if training else table.get(s,[0.]*len(OPTIONS))
        if policy=="random": i=rng.randrange(len(OPTIONS))
        elif policy=="fastest": i=0
        else: i=rng.randrange(len(OPTIONS)) if training and rng.random()<epsilon else greedy(row)
        b=targets[i] if targets else None
        if b: selected[OPTIONS[i]]+=1
        r,ticks=execute(env,b,frames)
        score_reward+=r
        nxt=choices(env) if not env.done else []
        if training and targets:
            also=max(table.get(state(env,nxt),[0.])) if nxt and not env.done else 0.
            desired=r+(.997**ticks)*also
            row[i]+=.20*(desired-row[i])
        targets=nxt
    return dict(seed=seed,first_complete=env.first,reward=round(score_reward,3),options=selected,**env.info())


def train(a):
    rng=random.Random(a.seed);table={}
    records=[];model=Path(a.model);model.parent.mkdir(parents=True,exist_ok=True)
    for i in range(a.episodes):
        stage="first" if i<max(1,a.episodes//6) else "full"
        env=Arena(stage,opponent=(stage=="full"))
        info=episode(env,rng.randrange(100_000_000),table,rng, max(.10,.65*(1-i/a.episodes)),True)
        records.append(dict(stage=stage,**info))
        if i==0 or (i+1)%5==0 or i+1==a.episodes:
            print(f"{i+1}/{a.episodes} | {stage} | score={info['score']} | states={len(table)}",flush=True)
    model.write_text(json.dumps(dict(version=VERSION,options=OPTIONS,q=table),ensure_ascii=False,indent=2),encoding="utf-8")
    model.with_suffix(".training.json").write_text(json.dumps(records,indent=2),encoding="utf-8")


def evaluate(a):
    table={}
    if a.policy=="learned":
        p=json.loads(Path(a.model).read_text(encoding="utf-8"))
        if p["version"]!=VERSION or tuple(p["options"])!=OPTIONS: raise SystemExit("Incompatible policy")
        table=p["q"]
    rows=[]
    for i in range(a.episodes):
        frames=[] if a.replay and i==0 else None
        rows.append(episode(Arena(a.stage,opponent=(a.stage=="full")),a.seed+i,table,
                            random.Random(a.seed+i+1),frames=frames,policy=a.policy))
        if frames is not None: render(a.replay,frames)
    print(json.dumps(dict(policy=a.policy,stage=a.stage,mean_score=mean(x["score"] for x in rows),
                          first_delivery_rate=mean(x["first_complete"] for x in rows),
                          danger_terminations=sum(x["reason"]=="danger_delivered_or_out" for x in rows),
                          results=rows),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="cmd",required=True)
    tr=s.add_parser("train"); ev=s.add_parser("eval")
    for x in (tr,ev):
        x.add_argument("--model",default="runs/strategy.json")
        x.add_argument("--episodes",type=int,default=30 if x is tr else 5)
        x.add_argument("--seed",type=int,default=1234 if x is tr else 60001)
    ev.add_argument("--policy",choices=("learned","random","fastest"),default="learned")
    ev.add_argument("--stage",choices=("full","first"),default="full")
    ev.add_argument("--replay")
    a=p.parse_args()
    if a.episodes<=0:p.error("--episodes must be positive")
    (train if a.cmd=="train" else evaluate)(a)

if __name__=="__main__":main()

