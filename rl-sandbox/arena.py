"""B3 discrete, reproducible rescue sandbox. No device I/O."""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import json, random
from pathlib import Path

W=20
CELL_M=.15
DT=.2
DIR=((1,0),(0,1),(-1,0),(0,-1))
KINDS=("ordinary","core","casualty","danger")
POINTS={"ordinary":5,"core":10,"casualty":15,"danger":0}
ACTIONS=("wait","forward","left","right","reverse")
def add(a,b,scale=1): return a[0]+scale*b[0],a[1]+scale*b[1]
def man(a,b): return abs(a[0]-b[0])+abs(a[1]-b[1])
def inside(p): return 0<=p[0]<W and 0<=p[1]<W

@dataclass
class Box:
    pos:tuple
    kind:str

class Arena:
    def __init__(self, stage="full", team=None, opponent=True, max_steps=900):
        if stage not in ("first","full"): raise ValueError(stage)
        self.stage,self.fixed_team,self.opponent,self.max_steps=stage,team,opponent,max_steps

    def reset(self, seed=0):
        rng=random.Random(seed)
        self.team=self.fixed_team or rng.choice(("red","blue"))
        self.other="blue" if self.team=="red" else "red"
        fallback=[(2,2),(2,17),(17,2),(17,17)]
        self.pos=rng.choice(fallback); self.start=self.pos
        self.heading=0 if self.pos[0]<W/2 else 2
        self.rival=(W-1-self.pos[0],W-1-self.pos[1]) if self.opponent else None
        self.rival_heading=(self.heading+2)%4
        self.boxes=[]; self.blocks=set(); self.rough=set()
        self.score=self.other_score=self.steps=self.idle=self.touch=0
        self.first=False; self.done=False; self.reason=""; self.events=[]
        self.delivered={k:0 for k in KINDS}
        self.rival_first=False
        self.counts={"blocked":0,"wrong_slot":0,"separation":0}
        self.start_left=False
        if self.stage=="first":
            for p in [(8,5),(8,14)]: self.boxes.append(Box(p,"ordinary"))
        else:
            pool=[(x,y) for x in range(4,16) for y in range(3,17)]
            rng.shuffle(pool)
            for kind,n in zip(KINDS,(8,4,4,4)):
                self.boxes.extend(Box(pool.pop(),kind) for _ in range(n))
            for _ in range(6): self.blocks.add(pool.pop())
            for _ in range(9): self.rough.add(pool.pop())
        x,y=self.pos
        self.rough.update((x+DIR[self.heading][0]*d,y) for d in (1,2,3))
        return self.obs()

    def zone(self,p):
        x,y=p
        if x not in (0,1,W-2,W-1) or not 3<=y<=16 or y in (9,10):
            return None
        return ("red" if x<2 else "blue","material" if y<9 else "casualty")
    def own_goal(self,kind):
        return (1 if self.team=="red" else W-2,13 if kind=="casualty" else 6)
    def deliverables(self):
        return [b for b in self.boxes if b.kind!="danger" and (self.first or b.kind=="ordinary")]
    def nearest(self):
        boxes=self.deliverables()
        return min(boxes,key=lambda b:(man(self.pos,b.pos)+.35*man(b.pos,self.own_goal(b.kind)),b.pos),default=None)
    def potential(self):
        b=self.nearest()
        return 0 if b is None else -(.035*man(self.pos,b.pos)+.08*man(b.pos,self.own_goal(b.kind)))

    def obs(self):
        # World pose and full target map are simulator privileges, not available over existing UART.
        x,y=self.pos
        out=[x/(W-1),y/(W-1),*[int(self.heading==i) for i in range(4)],
             int(self.team=="red"),int(self.first),min(1,self.steps/self.max_steps),
             int(self.start_left)]
        for kind in KINDS:
            ordered=sorted((b for b in self.boxes if b.kind==kind), key=lambda b:(man(self.pos,b.pos),b.pos))
            for i in range(3):
                if i>=len(ordered): out.extend((0,0,0)); continue
                a,b=ordered[i].pos
                out.extend((1,(a-x)/(W-1),(b-y)/(W-1)))
        boxes={b.pos for b in self.boxes}
        dangerous={b.pos for b in self.boxes if b.kind=="danger"}
        for d in DIR:
            obstruction=5; danger=5
            for j in range(1,6):
                p=add(self.pos,d,j)
                if p in dangerous: danger=min(danger,j)
                if not inside(p) or p in self.blocks or p in boxes or p==self.rival:
                    obstruction=min(obstruction,j)
            out.extend((obstruction/5,danger/5))
        for kind in ("ordinary","casualty"):
            a,b=self.own_goal(kind)
            out.extend(((a-x)/(W-1),(b-y)/(W-1)))
        if self.rival is None: out.extend((0,0,0))
        else: out.extend((1,(self.rival[0]-x)/(W-1),(self.rival[1]-y)/(W-1)))
        return out

    def end(self,reason):
        self.done=True; self.reason=reason; self.events.append(reason)

    def push_or_move(self,d,can_push=True):
        q=add(self.pos,d)
        if q==self.rival:
            self.touch+=1; self.events.append("rival_contact")
            if self.touch>50:
                self.pos=self.start; self.rival=(W-1-self.start[0],W-1-self.start[1])
                self.heading=0 if self.start[0]<W/2 else 2
                self.touch=0; self.counts["separation"]+=1
                self.events.append("referee_separation")
            return -.15
        self.touch=0
        if q in self.blocks or not inside(q):
            self.counts["blocked"]+=1; return -.18
        here=self.zone(q)
        if here and here[0]!=self.team:
            # PDF operation text says match ends, scoring text says -5 per entry:
            # use conservative terminal rule and also apply stated five-point deduction.
            self.score-=5; self.end("entered_opponent_zone"); return -10
        by_pos={b.pos:b for b in self.boxes}
        chain=[]; head=q
        while head in by_pos:
            chain.append(by_pos[head]); head=add(head,d)
        if chain and (not can_push or head in self.blocks or head==self.rival):
            self.counts["blocked"]+=1; return -.22
        if not chain: self.pos=q; return -.035 if q in self.rough else 0
        planned=[(b,add(b.pos,d),self.zone(add(b.pos,d))) for b in chain]
        if any(b.kind=="danger" and (zone or not inside(p)) for b,p,zone in planned):
            self.end("danger_delivered_or_out"); return -16
        entering=[(b,zone) for b,p,zone in planned if zone and zone[0]==self.team]
        if entering and not self.first and (len(chain)!=1 or entering[0][0].kind!="ordinary" or entering[0][1][1]!="material"):
            self.end("invalid_first_delivery"); return -12
        if len(chain)>3 or (len(chain)>1 and any(b.kind=="casualty" for b in chain)):
            self.end("invalid_load"); return -12
        self.pos=q; reward=0.0
        for b,p,zone in planned:
            if not inside(p):
                self.score-=POINTS[b.kind]; reward-=POINTS[b.kind]/2; self.respawn(b)
                self.events.append("outside_"+b.kind); continue
            b.pos=p
            if not zone:
                if b.kind=="danger": reward-=1.5
                continue
            team,slot=zone
            if team!=self.team:
                self.other_score+=POINTS[b.kind]; reward-=POINTS[b.kind]/2
                self.boxes.remove(b); self.events.append("gift_"+b.kind); continue
            correct=(slot=="casualty")==(b.kind=="casualty")
            if not correct:
                self.score-=10; reward-=7; self.counts["wrong_slot"]+=1
                self.respawn(b); self.events.append("wrong_slot")
            else:
                if not self.first: reward+=3
                self.first=True; self.delivered[b.kind]+=1
                self.score+=POINTS[b.kind]; reward+=POINTS[b.kind]
                self.boxes.remove(b); self.events.append("delivered_"+b.kind)
        return reward

    def respawn(self,b):
        occupied={a.pos for a in self.boxes}|{self.pos,self.rival}|self.blocks
        b.pos=next(((x,y) for x in range(8,12) for y in range(7,13) if (x,y) not in occupied),b.pos)
        if self.zone(b.pos): self.boxes.remove(b)

    def rival_step(self):
        # Scripted moving obstruction, not a second learning agent.
        if self.rival is None or self.steps%2: return
        if man(self.pos,self.rival)<=1: return
        ends=[(W-4,5),(W-4,14),(12,14),(12,5)] if self.other=="blue" else [(3,5),(3,14),(7,14),(7,5)]
        aim=ends[(self.steps//80)%len(ends)]
        busy={b.pos for b in self.boxes}|self.blocks|{self.pos}
        for d in sorted(DIR,key=lambda d:man(add(self.rival,d),aim)):
            p=add(self.rival,d)
            if inside(p) and p not in busy and not self.zone(p):
                self.rival=p; break

    def step(self,action):
        if self.done: raise RuntimeError("Call reset() after the end of a match.")
        if not isinstance(action,int) or not 0<=action<len(ACTIONS): raise ValueError(action)
        before=self.potential(); old=self.pos; turns=self.heading; self.events=[]
        self.steps+=1; r=-.012
        if action==1: r+=self.push_or_move(DIR[self.heading])
        elif action==4: r+=self.push_or_move(DIR[(self.heading+2)%4],can_push=False)
        elif action==2: self.heading=(self.heading-1)%4; self.touch=0
        elif action==3: self.heading=(self.heading+1)%4; self.touch=0
        else: self.touch=0
        self.idle=self.idle+1 if (old,turns)==(self.pos,self.heading) else 0
        self.start_left=self.start_left or self.pos!=self.start
        if not self.done:
            if not self.start_left and self.steps>=50: self.end("start_timeout_assumption"); r-=5
            elif self.idle>=75: self.end("stopped_15s"); r-=5
            elif self.stage=="first" and self.first: self.end("first_delivery_training_stage")
            elif not any(b.kind!="danger" for b in self.boxes): self.end("all_rescued")
            elif self.steps>=self.max_steps: self.end("time_limit")
            else: self.rival_step()
        r+=max(-.28,min(.28,self.potential()-before))
        return self.obs(),r,self.done,self.info()

    def info(self):
        return dict(score=self.score,other_score=self.other_score,steps=self.steps,team=self.team,
                    delivered=dict(self.delivered),counts=dict(self.counts),reason=self.reason,events=list(self.events))

    def snapshot(self):
        return dict(car=self.pos,heading=self.heading,rival=self.rival,
                    boxes=[(b.pos,b.kind) for b in self.boxes],blocks=sorted(self.blocks),
                    rough=sorted(self.rough), **self.info())


def travel(arena, goal, target_heading=None):
    """Shortest route in free space, preserving heading; first action only."""
    busy={b.pos for b in arena.boxes} | arena.blocks | {arena.rival}
    queue=deque([(arena.pos,arena.heading,None)]); seen={(arena.pos,arena.heading)}
    while queue:
        p,d,first=queue.popleft()
        if p==goal and (target_heading is None or target_heading==d): return first if first is not None else 0
        for a,q,k in ((1,add(p,DIR[d]),d),(2,p,(d-1)%4),(3,p,(d+1)%4),(4,add(p,DIR[(d+2)%4]),d)):
            if (q,k) in seen or not inside(q) or q in busy or (arena.zone(q) and arena.zone(q)[0]!=arena.team): continue
            seen.add((q,k)); queue.append((q,k,first if first is not None else a))
    return None


def box_route(arena, target):
    """Plan a single box push path, ensuring each future support cell exists."""
    busy={b.pos for b in arena.boxes if b is not target}|arena.blocks|{arena.rival}
    goal=arena.own_goal(target.kind)
    start=target.pos
    q=deque([(start,())]); seen={start}
    while q:
        p,path=q.popleft()
        if p!=start and (p==goal or arena.zone(p)==(arena.team,"casualty" if target.kind=="casualty" else "material")):
            return path
        for i,d in sorted(enumerate(DIR),key=lambda it:man(add(p,it[1]),goal)):
            pp=add(p,d); behind=add(p,d,-1)
            if pp in seen or pp in busy or behind in busy or not inside(pp) or not inside(behind): continue
            if arena.zone(pp) and arena.zone(pp)!=(arena.team,"casualty" if target.kind=="casualty" else "material"): continue
            seen.add(pp); q.append((pp,path+(i,)))
    return ()


def expert(arena):
    for target in sorted(arena.deliverables(),key=lambda b:man(arena.pos,b.pos)+man(b.pos,arena.own_goal(b.kind))):
        route=box_route(arena,target)
        if not route: continue
        direction=route[0]
        behind=add(target.pos,DIR[direction],-1)
        a=travel(arena,behind,direction)
        if a==0: return 1
        if a is not None: return a
    return 2

