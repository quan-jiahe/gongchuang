"""Physical-event judge; does not compute training rewards."""
from .field import POINTS,TEAMS,goal

def violation(kinds,first):
    if not kinds:return None
    if 'danger' in kinds:return 'danger_zone'
    if first and kinds!=['green']:return 'first_trip'
    if len(kinds)>3:return 'overload'
    if 'orange' in kinds and len(kinds)!=1:return 'mixed_casualty'
    return None

def zone(bounds,team):
    """Return side, complete, touches purple outer rectangle for a horizontal AABB."""
    x0,y0,x1,y1=bounds
    if team=='blue': x0,y0,x1,y1=-x1,-y1,-x0,-y0
    if x0>.33 or x1<-.33 or y1<1.14 or y0>1.5:return None,False,False
    inside=y0>=1.17 and y1<=1.47
    if y1>1.17 and y0<1.47:
        if x0<-.01 and x1>-.30:return 'material',inside and x0>=-.30 and x1<=-.01,True
        if x1>.01 and x0<.30:return 'casualty',inside and x0>=.01 and x1<=.30,True
    return None,False,True

class Judge:
    def __init__(self,team):
        if team not in TEAMS:raise ValueError(team)
        self.team=team
        self.other='blue' if team=='red' else 'red'
        self.score=0
        self.other_score=0
        self.first=True
        self.reason=''
        self.events=[]
        self.prev_enemy=False
        self.done=set()
        self.governed={}
        self.pushed=set()

    def event(self,what,delta=0):
        self.score=max(0,self.score+delta)
        self.events.append((what,delta))

    def finish(self,why):
        if not self.reason:
            self.reason=why
            self.event(why)

    def check(self,items,robot_bounds,contacts,dt):
        """Returns IDs to re-place at field center. Contacts are floor-pushed objects."""
        self.events=[]
        respawn=[]
        enemy=zone(robot_bounds,self.other)[2]
        if enemy and not self.prev_enemy:self.event('enemy_zone',-5)
        self.prev_enemy=enemy
        if self.reason:return respawn
        for i,(kind,bounds,stable) in items.items():
            if i in self.done:continue
            x0,y0,x1,y1=bounds
            off=x0>1.5 or x1< -1.5 or y0>1.5 or y1< -1.5
            side,whole,touch=zone(bounds,self.team)
            oside,owhole,otouch=zone(bounds,self.other)
            if kind=='danger' and (off or touch or otouch):
                self.finish('danger_out' if off else 'danger_zone')
                return respawn
            if off:
                self.event('out',-POINTS[kind]);respawn.append(i);continue
            if owhole and stable:
                self.other_score+=POINTS[kind];self.done.add(i);self.event('gift');continue
            if not side:
                self.governed.pop(i,None)
                continue
            if self.first and (kind!='green' or side!='material'):
                self.finish('first_trip');return respawn
            if side!=('casualty' if kind=='orange' else 'material'):
                self.event('wrong_half',-10);respawn.append(i);continue
            if whole and stable:
                self.governed[i]=self.governed.get(i,0)+dt
            else:self.governed.pop(i,None)
        crossing={i for i,t in self.governed.items() if t>=.2 and i not in self.done and i not in respawn}
        if crossing:
            trip=crossing|{i for i in contacts if i not in self.done and i not in respawn}
            trip.update(i for i in self.governed if i not in self.done and i not in respawn)
            kinds=[items[i][0] for i in sorted(trip)]
            error=violation(kinds,self.first)
            if error:
                self.finish(error);return respawn
            for i in sorted(crossing):
                kind=items[i][0]
                self.event('delivered_'+kind,POINTS[kind]);self.done.add(i);self.governed.pop(i,None)
            self.first=False
        for i in respawn:self.governed.pop(i,None)
        if all(k=='danger' or i in self.done for i,(k,_,_) in items.items()):self.finish('cleared')
        return respawn

