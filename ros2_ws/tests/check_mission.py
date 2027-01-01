"""Run Demo 04 first, then simulate a sliding block, scoop and marked half-zone."""
import json
import math
from pathlib import Path
import sys
from check_visual import simulate
from b3_robot.mission import Mission, Observation, landing, OPEN, FLAT

SCENES=('red','blue','miss','slip','hidden','combined','partial')
FENCE=2.58
HALF=.04
OFFSET=(.32,1.50)


def relative(x,y,a,point):
    u,v=point[0]-x,point[1]-y
    return u*math.cos(a)+v*math.sin(a),v*math.cos(a)-u*math.sin(a)


def approach(scene):
    visual=simulate('combined' if scene=='combined' else 'direct')
    frames=[]
    objects=[[kind,x+OFFSET[0],y+OFFSET[1]] for kind,x,y in visual['objects']]
    for x,y,a,pose,action,_ in visual['rows']:
        frames.append([x+OFFSET[0],y+OFFSET[1],a,objects[0][1],objects[0][2],
                       FLAT,pose,'GUIDE',action,False,''])
    return frames,objects


def run(scene):
    frames,objects=approach(scene)
    team='blue' if scene=='blue' else 'red'
    cy=1.22 if team=='blue' else 1.94
    zone=(FENCE,cy-.24,2.98,cy+.24)
    x,y,a,bx,by,gate,cam=frames[-1][:7]
    mission=Mission()
    reach=.07
    trapped=False
    injected=False
    history=[]
    for tick in range(300):
        s=mission.state
        if not history or history[-1]!=s:
            history.append(s)
        f,l=relative(x,y,a,(bx,by))
        target=(f,l) if cam==0 and f>0 and abs(l)<.16 else None
        zone_obs=(*relative(x,y,a,(FENCE,cy)),-a)
        if scene in ('combined','hidden') and s=='TRANSPORT' and 5<=mission.age<12:
            zone_obs=None
        footprint=(bx-HALF,by-HALF,bx+HALF,by+HALF)
        status=landing(team,team,'material',zone,footprint)
        seen=status if s=='VERIFY' and cam==0 and not trapped else None
        if scene=='hidden' and mission.age<8:
            seen=None
        obs=Observation(gate,cam,('green',) if trapped else (),target,zone_obs,seen)
        cmd=mission.step(obs)
        gate+=max(-15,min(15,cmd.gate-gate))
        cam+=max(-20,min(20,cmd.camera-cam))
        a+=cmd.turn
        x+=math.cos(a)*cmd.step
        y+=math.sin(a)*cmd.step
        event=''
        # Idealized ground contact. Wings constrain the block without lifting it.
        f,l=relative(x,y,a,(bx,by))
        if gate==OPEN and cmd.step>0 and s=='SCOOP' and f<=.075 and abs(l)<.055:
            if scene=='miss' and not injected:
                by+=.075
                injected=True
                event='miss'
            else:
                trapped=True
                event='caught'
        if trapped and cmd.step<0 and gate==OPEN:
            trapped=False
            event='released'
        if trapped:
            if s=='PUSH' and gate==OPEN and cmd.step>0:
                # Simulated gate sweep advances a sliding block over the lip.
                reach=min(.07 if scene=='partial' else .125,reach+.008)
            elif s not in ('PUSH','BACK'):
                reach=.07
            bx=x+reach*math.cos(a)
            by=y+reach*math.sin(a)
            if scene in ('combined','slip') and not injected and s=='TRANSPORT' and mission.age==5:
                trapped=False
                injected=True
                event='slip'
        assert 120<=gate<=210 and 0<=cam<=90 and x<FENCE
        for _,ox,oy in objects[1:]:
            assert math.hypot(x-ox,y-oy)>.16 and math.hypot(bx-ox,by-oy)>.10
        frames.append([round(v,4) for v in (x,y,a,bx,by)]+
                      [gate,cam,mission.state,event,trapped,seen or ''])
        if mission.state in ('DONE','UNCONFIRMED'):
            break
    ok=mission.state=='DONE'
    assert ok==(scene!='partial'),(scene,history,frames[-1])
    assert not trapped and history[-1]=='VERIFY'
    if ok:
        assert status=='inside' and all(row[-1]=='inside' for row in frames[-3:])
    else:
        assert status=='partial'
    if scene in ('miss','slip','combined'):
        assert injected and 'REACQUIRE' in history and mission.retries==1
    print(scene,mission.state,len(frames),'frames',mission.retries,'retries')
    return dict(team=team,zone=zone,objects=objects[1:],frames=frames)


if __name__=='__main__':
    assert landing('red','blue','material',(0,0,1,1),(.2,.2,.4,.4))=='wrong_zone'
    assert landing('red','red','person',(0,0,1,1),(.2,.2,.4,.4))=='wrong_zone'
    for cargo in [('black',),('green','green'),('danger',)]:
        m=Mission()
        cmd=m.step(Observation(120,0,cargo,None,None,None))
        assert m.state=='UNCONFIRMED' and not cmd.step
    m=Mission()
    m.go('VERIFY')
    for result in ('inside','inside',None,'inside','inside'):
        m.step(Observation(120,0,(),None,None,result))
        assert m.state=='VERIFY'
    data={name:run(name) for name in SCENES}
    if '--html' in sys.argv:
        template=Path(__file__).with_name('mission.html').read_text(encoding='utf8')
        Path('mission-demo.html').write_text(template.replace('/*DATA*/',json.dumps(data,separators=(',',':'))),encoding='utf8')
    print('B3_MISSION_SIM_OK')
