"""Demo 06. Simulation-only policy; requires ground-truth world coordinates."""
import math
import numpy as np


def norm(v):
    return math.hypot(*v)


def bearing(v,yaw):
    a=math.atan2(v[1],v[0])-yaw
    return math.atan2(math.sin(a),math.cos(a))


class Pilot:
    def __init__(self,team,start,kinds):
        self.sign=1 if team=='red' else -1
        self.start=start
        self.kinds=kinds
        self.phase='EXIT'
        self.target=None
        self.changed=0.
        self.cool={}
        self.next_plan=0.
        self.entry=None
        self.check_at=3.
        self.anchor=np.array(start[:2])
        self.forward=np.array([0.,self.sign])

    def switch(self,phase,t):
        self.phase=phase
        self.changed=t

    def goal(self,i):
        return np.array([.155 if self.kinds[i]=='orange' else -.155,1.32])*self.sign

    def drive(self,delta,yaw,speed=.7,gate=-1):
        a=bearing(delta,yaw)
        turn=max(-.84,min(.84,a*1.32))
        if abs(a)>.04 and abs(turn)<.19:turn=math.copysign(.19,turn)
        v=min(speed,norm(delta)*4)*max(0.,math.cos(a))**5
        return [v-turn,v+turn,gate]

    def choose(self,t,p,rival,items,done,first):
        best=math.inf
        self.target=None
        for i,q in enumerate(items):
            kind=self.kinds[i]
            if i in done or kind=='danger' or (first and kind!='green') or t<self.cool.get(i,0):continue
            if norm(q-rival)<.19:continue
            u=self.goal(i)-q
            u=u/max(norm(u),.001)
            others=[j for j in range(len(items)) if j!=i and j not in done]
            rel=items[others]-q
            theta=math.atan2(u[1],u[0])+np.arange(-12,13)*.245
            dirs=np.array([np.cos(theta),np.sin(theta)])
            along=rel@dirs
            lateral=np.abs(rel@np.array([-dirs[1],dirs[0]]))
            clearance=np.hypot(lateral,np.maximum(0,np.maximum(-.36-along,along+.012)))
            entries=q-.32*dirs.T
            penalty=np.maximum(0,.16-clearance)
            cost=(np.linalg.norm(entries-p,axis=1)*.33+norm(self.goal(i)-q)*.45
                  +np.abs(np.arange(-12,13))*.085+np.sum(penalty,axis=0)*19
                  +np.maximum(0,.36-np.linalg.norm(entries-rival,axis=1))*9)
            if np.min(np.linalg.norm(rel,axis=1))<.079:continue
            cost[np.max(abs(entries),axis=1)>1.29]=1e4
            cost[np.min(clearance,axis=0)<.090]=1e4
            k=np.argmin(cost)
            if cost[k]<min(best,999):
                best=cost[k]
                self.entry=entries[k]
                self.target=i
        if self.target is not None:self.switch('ROUTE',t)

    def route(self,p,dest,yaw,rival,items,done,loaded=False):
        delta=dest-p
        u=delta/max(.001,norm(delta))
        obstacles=[rival]+[items[j] for j in range(len(items)) if j not in done]
        rel=np.asarray(obstacles)-p
        radii=np.full(len(rel),.27 if loaded else .223)
        radii[0]=.38
        # Score short arcs, accounting for the nearest point on each segment.
        theta=math.atan2(*delta[::-1])+np.arange(-12,13)*.19
        dirs=np.array([np.cos(theta),np.sin(theta)])
        length=min(norm(delta),.5)
        along=np.clip(rel@dirs,0,length)
        separation=np.hypot(rel[:,0,None]-along*dirs[0],rel[:,1,None]-along*dirs[1])
        cost=np.abs(np.arange(-12,13))*.13+np.maximum(0,radii[:,None]-separation).max(axis=0)*45
        goal=p[:,None]+length*dirs
        cost+=np.maximum(0,abs(goal).max(axis=0)-1.27)*15
        cost+=np.maximum(0,-self.sign*goal[1]-.90)*(abs(goal[0])<.53)*20
        cost+=np.abs(np.sin((theta-yaw)/2))*.38
        point=dirs[:,np.argmin(cost)]*length
        if loaded:return self.drive(point,yaw,.42,1)
        return self.drive(point,yaw,.58)

    def act(self,t,p,yaw,rival,items,done,first):
        age=t-self.changed
        if self.phase=='EXIT':
            if abs(p[0])>.71 and t<9:
                if t>2 and t%1.65<.38:
                    return [-.76,-.76,-1]
                a=bearing(np.array([-self.start[0],0]),yaw)
                power=.98 if t<.55 else 1
                return [power-a,power+a,-1]
            self.switch('SEARCH',t)
        if self.phase=='BACK':
            if age<.72:return [-.42,-.42,-1]
            self.switch('SEARCH',t)
        if self.target in done:
            self.target=None
            self.switch('BACK',t)
            return [-.4,-.4,-1]
        if t>=self.check_at:
            stuck=norm(self.anchor-p)<.05
            self.anchor=p.copy()
            self.check_at=t+3
            if stuck:
                self.target=None
                self.switch('BACK',t)
                return [-.42,-.42,-1]
        if self.phase=='SEARCH':
            if t>=self.next_plan:
                self.choose(t,p,rival,items,done,first)
                self.next_plan=t+.35
            if self.target is None:
                # Watch for a separated green while approaching from behind.
                side=math.copysign(1.,self.start[0])
                dest=np.array([side*.77,-self.sign*.73])
                if abs(p[1])>.8:dest[0]=side*.72
                if norm(p-dest)<.12:
                    self.start=(-self.start[0],*self.start[1:])
                    return self.drive(-p,yaw,0.)
                return self.route(p,dest,yaw,rival,items,done)
        i=self.target
        q=items[i]
        goal=self.goal(i)
        entry=self.entry
        dist=norm(q-p)
        age=t-self.changed
        if self.phase=='ROUTE' and abs(norm(q-entry)-.32)>.07:
            self.target=None
            self.switch('SEARCH',t)
            return [0,0,-1]
        if age>10 or (self.phase=='PUSH' and dist>.26) or (norm(rival-p)<.28 and self.phase in ("SEARCH","ROUTE")):
            self.cool[i]=t+2
            self.target=None
            self.switch('BACK',t)
            return [-.4,-.4,-1]
        if self.phase=='ROUTE':
            if norm(entry-p)>.055:
                return self.route(p,entry,yaw,rival,items,done)
            self.switch('SCOOP',t)
        if self.phase=='SCOOP':
            if any(j!=i and j not in done and norm(items[j]-q)<.084 for j in range(len(items))):
                self.target=None
                self.switch('BACK',t)
                return [-.42,-.42,-1]
            if dist>.131:
                return self.drive(q-p,yaw,.32)
            self.switch('CLOSE',t)
        if self.phase=='CLOSE':
            if t-self.changed<.32:return [0,0,1]
            self.switch('EXTRACT',t)
        if self.phase=='EXTRACT':
            if t-self.changed<.75:
                return [-.31,-.31,1]
            self.lane=math.copysign(.79,p[0])
            self.switch('PUSH',t)
        if self.phase=='PUSH':
            release=self.sign*p[1]>.99 and abs(p[0]-goal[0])<.19
            if self.sign*p[1]>1.18:
                self.target=None
                self.switch('BACK',t)
                return [-.42,-.42,-1]
            if self.sign*p[1]<.34:
                dest=np.array([self.lane,.44*self.sign])
                return self.route(p,dest,yaw,rival,items,done|{i},True)
            if self.sign*p[1]<.78 and abs(p[0]-goal[0])>.11:
                return self.route(p,np.array([goal[0],.84*self.sign]),yaw,rival,items,done|{i},True)
            return self.drive(goal-p,yaw,.26 if release else .44,-1 if release else 1)
        raise ValueError(self.phase)
