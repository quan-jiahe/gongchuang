"""Full-field B3 strategy benchmark. All state read from the original Gym env."""
import argparse
import json
import math
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent/'仿真文件夹'),str(ROOT/'src/b3_robot')]
import numpy as np
from b3.env import Rescue
from b3.field import start
from b3 import v03
from types import SimpleNamespace


def play(job):
    team,spawn,seed,base,seconds=job
    e=Rescue(stage='match',team=team,spawn=spawn,opponent=True,randomize=True,max_seconds=seconds)
    try:
        e.reset(seed=seed)
        assert e.use_rival and e.nobj==20 and len(e.bumpids)==24 and v03.ACTIVE
        if not base:from b3_robot.match import Pilot
        pilot=SimpleNamespace(target=None) if base else Pilot(team,start(spawn),[t.kind for t in e.targets])
        frames=[]
        events=[]
        states=Counter()
        danger=collisions=0
        crossed=None
        initial=e.d.xpos[e.rival,:2].copy()
        far=0
        def pose(b):
            return [*e.d.xpos[b,:2],math.atan2(e.d.xmat[b,3],e.d.xmat[b,0])]
        for k in range(round(seconds/e.dt)):
            car,rival=pose(e.car),pose(e.rival)
            far=max(far,math.dist(initial,rival[:2]))
            items=e.d.xpos[e.bids,:2]
            if base:
                action=e.driver()
                pilot.phase='BASE'
            else:
                action=pilot.act(e.elapsed,np.array(car[:2]),car[2],np.array(rival[:2]),items,e.judge.done,e.judge.first)
            states[pilot.phase]+=1
            if crossed is None and abs(car[0])<.75:crossed=e.elapsed
            if k%4==0:
                frames.append([e.elapsed,*np.round(car+rival,3).tolist(),pilot.phase,pilot.target,
                               e.judge.score,e.judge.other_score,np.round(items,3).tolist()])
            _,_,term,trunc,info=e.step(action)
            danger+=int(any(e.targets[i].kind=='danger' for i in info['contacts']))
            collisions+=int(e.contact_time>0)
            for name,delta in info['events']:events.append([e.elapsed,name,delta])
            if term or trunc:break
        frames.append([e.elapsed,*np.round(pose(e.car)+pose(e.rival),3).tolist(),pilot.phase,pilot.target,
                       e.judge.score,e.judge.other_score,np.round(e.d.xpos[e.bids,:2],3).tolist()])
        result=dict(team=team,spawn=spawn,seed=seed,baseline=base,elapsed=e.elapsed,
                    reason=info['reason'] or 'limit',score=info['score'],other=info['opponent_score'],
                    first_ok=not info['first_trip'],exit_s=crossed,bump_steps=info['bump_steps'],
                    rival_travel=round(far,3),danger_steps=danger,contact_steps=collisions,
                    states=dict(states),events=events)
        print(team,spawn,seed,result['score'],result['other'],result['reason'],e.elapsed,states.most_common(3),flush=True)
        return result,frames
    finally:e.close()


def report(groups):
    assert len(groups)==2 and all(len(g)==8 for g in groups)
    for group in groups:
        assert {(r['team'],r['spawn']) for r,_ in group}=={(t,s) for t in ('red','blue') for s in range(1,5)}
        for r,frames in group:
            assert r['rival_travel']>0 and len(frames[0][-1])==20
            assert sum(r['states'].values())==round(r['elapsed']/.05)
        print('baseline' if group[0][0]['baseline'] else 'pilot',Counter(r['reason'] for r,_ in group),
              'points',sum(r['score'] for r,_ in group),'exits',sum(r['exit_s'] is not None for r,_ in group))
    for (a,_),(b,_) in zip(*groups):
        assert all(a[k]==b[k] for k in ('team','seed','spawn'))
    raw=json.dumps(groups,separators=(',',':'))
    template=(ROOT/'match06.html.in').read_text(encoding='utf8')
    (ROOT/'match06.html').write_text(template.replace('/*DATA*/',raw),encoding='utf8')
    (ROOT/'match06.json').write_text(json.dumps([[r for r,_ in cases] for cases in groups],indent=2),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=606)
    parser.add_argument('--seconds',type=int,default=180)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    if not 1<=args.seconds<=180:parser.error('seconds must be in 1..180')
    rng=random.Random(args.seed)
    jobs=[]
    for team in ('red','blue'):
        order=[1,2,3,4]
        rng.shuffle(order)
        jobs.extend((team,j,rng.randrange(1000000)) for j in order)
    with ProcessPoolExecutor(args.workers) as pool:
        runs=list(pool.map(play,[(t,j,s,base,args.seconds) for base in (False,True) for t,j,s in jobs]))
    report([runs[:8],runs[8:]])
