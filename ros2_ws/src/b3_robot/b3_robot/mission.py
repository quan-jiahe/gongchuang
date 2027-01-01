"""Demo 05: first delivery policy. All outputs are simulation setpoints."""
from dataclasses import dataclass
import math

from .poses import FLAT, OPEN, DOWN, FRONT


@dataclass(frozen=True)
class Observation:
    gate: int
    camera: int
    pocket: tuple             # classes in the ground-level scoop
    target: tuple | None      # (forward, left) from scoop mouth
    zone: tuple | None        # own material landmark: (forward, left, heading error rad)
    landing: str | None       # independently observed, never inferred from empty scoop


@dataclass(frozen=True)
class Intent:
    step: float=0.            # virtual metres per tick
    turn: float=0.            # virtual radians per tick
    gate: int=FLAT
    camera: int=DOWN


def landing(team, zone_team, kind, rectangle, block):
    """Rectangle and observed footprint in the same floor frame."""
    if team!=zone_team or kind!='material':
        return 'wrong_zone'
    x0,y0,x1,y1=rectangle
    l,b,r,t=block
    if x0<l<r<x1 and y0<b<t<y1:
        return 'inside'
    if r<=x0:
        return 'short'
    return 'partial'


class Mission:
    def __init__(self, *, staging=.32, release=.14, push_end=.043):
        self.staging=staging
        self.release=release
        self.push_end=push_end
        self.state='OPEN'
        self.age=self.hits=self.retries=0

    def go(self,state):
        self.state=state
        self.age=self.hits=0

    def retry(self):
        self.retries+=1
        self.go('REACQUIRE' if self.retries<=2 else 'UNCONFIRMED')

    def step(self,o):
        self.age+=1
        s=self.state
        if s in ('DONE','UNCONFIRMED'):
            return Intent()
        if self.age>90 or (o.pocket and o.pocket!=('green',)):
            self.go('UNCONFIRMED')
            return Intent()
        if s=='REACQUIRE':
            if o.target and o.target[0]>.12:
                self.go('OPEN')
            return Intent(-.015 if self.age and self.age<9 else 0,gate=OPEN)
        if s=='OPEN':
            if o.gate==OPEN and o.camera==DOWN:
                self.go('SCOOP')
            return Intent(gate=OPEN)
        if s=='SCOOP':
            if o.pocket:
                self.go('SECURE')
                return Intent()
            if not o.target or self.age>25:
                self.retry()
                return Intent(gate=OPEN)
            f,l=o.target
            bearing=math.atan2(l,f)
            if abs(l)>.012:
                return Intent(turn=max(-.06,min(.06,bearing)),gate=OPEN)
            return Intent(.012,gate=OPEN)
        if s=='SECURE':
            if not o.pocket:
                self.retry()
            elif o.gate==FLAT:
                self.hits+=1
                if self.hits>=3:
                    self.go('TRANSPORT')
            return Intent()
        if s in ('TRANSPORT','DOCK'):
            if not o.pocket:
                self.retry()
                return Intent()
            if o.zone is None:
                return Intent(camera=FRONT)
            f,l,heading=o.zone
            if s=='TRANSPORT':
                # Approach a staging point 32 cm outside the fence.
                dx=f-self.staging*math.cos(heading)
                dy=l-self.staging*math.sin(heading)
                if math.hypot(dx,dy)<.024:
                    self.go('DOCK')
                    return Intent(camera=FRONT)
                a=math.atan2(dy,dx)
                return Intent(.024 if abs(a)<.12 else 0,max(-.07,min(.07,a)),camera=FRONT)
            if abs(heading)>.02:
                return Intent(turn=max(-.07,min(.07,heading)),camera=FRONT)
            if abs(l)>.06:
                self.go('UNCONFIRMED')
                return Intent()
            if f>self.release:
                return Intent(.014,camera=FRONT)
            self.go('RELEASE')
            return Intent(gate=OPEN)
        if s=='RELEASE':
            if o.gate==OPEN and o.camera==DOWN:
                self.go('PUSH')
            return Intent(gate=OPEN)
        if s=='PUSH':
            if o.zone is None:
                return Intent(gate=OPEN)
            if o.zone[0]>self.push_end:
                return Intent(.012,gate=OPEN)
            self.go('BACK')
            return Intent(gate=OPEN)
        if s=='BACK':
            if self.age<=10:
                return Intent(-.018,gate=OPEN)
            self.go('VERIFY')
            return Intent()
        if s=='VERIFY':
            self.hits=self.hits+1 if o.landing=='inside' and not o.pocket else 0
            if self.hits>=3:
                self.go('DONE')
            elif o.landing=='short' and self.age>=4:
                self.retry()
            elif self.age>=18:
                self.go('UNCONFIRMED')
            return Intent()
        raise ValueError(s)
