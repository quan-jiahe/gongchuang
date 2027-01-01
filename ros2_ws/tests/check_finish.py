"""Demo 08. Synthetic scene observations only. No hardware or saved calibration."""
from check_race import Scene, fixture, STOP
from b3_robot.continuous import Continuous
from b3_robot.full_view import KINDS, STOCK, blank_full
from b3_robot.trip_zone import side


def settings():
    cfg=blank_full()
    cfg.update(position_tol=.015,reserve_s=2,seconds_per_m=2,review_s=.55,reposition_s=.15)
    for item in cfg['items'].values():
        item.update(enabled=True,seconds=5,chance=.9,slot_px=40)
    cfg['danger'].update(hsv_low=[85,110,90],hsv_high=[98,255,255],min_pixels=30,
        max_pixels=3500,min_fill=.45,max_aspect=3,min_confidence=.4,front_m=.36,
        swing_m=.16,pad_m=.02,near_y_0=325,near_y_90=325,clear_frames=3,
        hold_s=.15,retreat_s=.25,divert_deg=45)
    return cfg


def clear(**flags):
    risk=dict(valid=True,front=False,spin=False,contact=False,away=-1,sources=[])
    risk.update(flags)
    return risk


def bank(kind,log,lip=340,add=False):
    positions={k:[] for k in KINDS}
    for k in log:
        width=4 if k=='orange' else 12
        n=sum(len(positions[j]) for j in KINDS if side(j)==side(k))
        positions[k].append((n+.5)/width)
    n=sum(len(positions[j]) for j in KINDS if side(j)==side(kind))
    width=4 if kind=='orange' else 12
    if add:
        positions[kind].append((n+.5)/width)
    counts={k:len(positions[k]) for k in KINDS}
    return dict(dx=0,lip_y=lip,level=True,blocked=n>=width,counts=counts,positions=positions,
                slot=[n/width,(n+1)/width],axis=(n+.5)/width,ambiguous=False,
                delivered=counts[kind]>0,inside=counts[kind])


class Match(Scene):
    def __init__(self):
        super().__init__()
        self.log=[]

    def sample(self,race,t):
        s,team,k=race.state,race.team,race.kind
        if len(race.history)!=len(self.log):
            self.log=[h['kind'] for h in race.history]
            self.distance,self.lip=.35,250
            self.saw_own=self.scanned=self.pushed=self.exited=False
        f=self.observe(s,team,t)
        f.update(banks={},offers=[],safety=clear(),lane_clear=True,cargo_kind=None)
        if s=='FIND' and self.scanned:
            f['offers']=[[j,self.distance,0,.16] for j in KINDS if self.log.count(j)<STOCK[j]]
        elif s=='TAKE':
            f['offers']=[[k,*pt] for pt in f['targets']]
        if s in ('CLOSE','RELEASE','BYPASS','UP','DODGE','ESC_BACK'):
            if s not in ('DODGE','ESC_BACK') or race.after_dodge=='CARRY':
                f.update(pocket='single',cargo_xy=[self.distance,0])
        if f['pocket'] in ('entering','single'):
            f['cargo_kind']=k
        for color,observed in f['zones'].items():
            f['banks'][color]={k:bank(k,self.log,observed['lip_y'],s=='VERIFY')}
        if s=='RELEASE':
            f['banks'][team]={k:bank(k,self.log,self.lip)}
        return f


def replay(team,obstacle=None,driver=None):
    scene=Match()
    start=driver.clock() if driver else 0
    race=Continuous(fixture(),team,start,0,settings())
    yaw=rate=0.
    count=0
    frame=None
    obstacle_start=None
    for n in range(9050):
        if driver:
            driver.board.t+=.02
            _,yaw,rate=driver.sample()
            now=driver.clock()
        else:
            now=n/50
            yaw+=rate*.02
        s=race.state
        if n%5==0:  # camera slower than PWM controller
            frame=scene.sample(race,now)
            if s==obstacle and obstacle_start is None:
                obstacle_start=now
            if obstacle_start is not None and now-obstacle_start<.35:
                frame['safety']=clear(front=True,spin=(obstacle!='CARRY'),sources=['hsv'])
        cmd=race.step(now,yaw,rate,frame,driver.servo_done if driver else
                      lambda role,angle: scene.pose[role]==angle)
        if frame['safety']['front'] and cmd[0]=='drive':
            assert not (cmd[1]>0 and cmd[2]>0), (s,cmd)
        if driver:
            driver.apply(cmd)
            if cmd[0]=='servo' and driver.servo_done(*cmd[1:]):
                scene.apply(s,cmd)
            if race.state!=s and s in race.servos:
                scene.apply(s,('servo',*race.servos[s][:2]))
            driver.board.gz=scene.apply(s,('drive',*driver.pwm) if any(driver.pwm) else STOP)
        else:
            rate=scene.apply(s,cmd)
        if len(race.history)>count:
            count+=1
            assert scene.exited and scene.pushed and scene.saw_own
            assert race.history[0]['kind']=='green'
            if not obstacle and not driver and count<=4:
                print(f'  {team}  {now-start:6.2f}s  第 {count} 趟  {race.kind:6s}  '
                      f'{side(race.kind):8s}  累计估分 {race.score}')
        if race.state in race.terminal or (driver or obstacle) and count>=2:
            break
    assert race.trace.count('TURN')==1 and race.trace.count('RUSH')==1
    if obstacle:
        assert obstacle_start is not None and race.alerts and 'DODGE' in race.trace and count>=2, race.trace
        if obstacle=='CARRY':
            assert 'BYPASS' in race.trace and race.trace.count('CLOSE')==2
        print(f'  {obstacle} 遇险 → 绕行后完成两趟，未重新开局')
    elif not driver:
        assert race.trace.count('SPIN')==1 and race.state=='DONE', (now,race.trace[-25:])
        assert count==16 and race.score==140 and race.counts==STOCK, race.report(now)
        assert now-start<180 and cmd==STOP
        print('  合成场景全部交付',race.report(now))
    else:
        assert count==2 and driver.pwm==(0,0), (race.trace[-25:],race.report(now))
        print('B3_FINISH_DRIVER_OK 调度器与模拟 F407 连续两趟')


def staged(s):
    machine=Continuous(fixture(),'red',0,0,settings())
    machine.go(s,1,0)
    machine.prev_tick=1.
    machine.await_motion=False
    machine.target=(.08,0)
    machine.entered=True
    machine.baseline=bank('green',[])
    machine.released=s in ('RELEASE','PUSH','EXIT','VERIFY')
    frame=dict(stamp=1.,pile=dict(hit=False),calibrated=True,pose=machine.poses.get(s,[120,90]),entry_clear=True,
               safety=clear(),banks={'red':{'green':bank('green',[])}},offers=[],targets=[],
               pocket='single',cargo_kind='green',cargo_xy=[.08,0],lane_clear=True)
    return machine,frame


def tick(machine,f,t=1.,yaw=0):
    f['stamp']=t
    return machine.step(t,yaw,0,f,lambda *_:False)


def checks():
    try:
        Continuous(fixture(),'red',0,0,blank_full())
        raise AssertionError('不应允许空模板')
    except ValueError:
        pass
    a,f=staged('FIND')
    offers=[['orange',.2,0,.2],['green',.2,0,.2],['black',.2,0,.2]]
    assert a.choose(offers,1)[1]=='green' and not a.choose(offers[:1],1)
    a.history=[{'kind':'green'}]
    assert a.choose(offers,1)[1]=='orange'
    a.duration.update(black=10,orange=12)
    assert a.choose(offers,172)[1]=='green' and not a.choose(offers,177)
    assert tick(a,f,180)==STOP and a.state=='TIME'
    for s in ('TURN','RUSH','SPIN','FIND','TAKE','CLOSE','CONFIRM','CARRY','RELEASE','PUSH'):
        a,f=staged(s)
        f['safety']=clear(contact=True,spin=True,front=True)
        assert tick(a,f)==STOP and a.alerts==1
        assert tick(a,f,1.2)==STOP and a.state not in ('RUSH','SPIN','PUSH','CLOSE','RELEASE')
        assert not a.history
    a,f=staged('RUSH')
    f['safety']=clear(front=True)
    assert tick(a,f)==STOP
    f['safety']=clear()
    for t in (1.05,1.05,1.05,1.1,1.2):
        assert tick(a,f,t)==STOP
    assert tick(a,f,1.22)==('drive',50,50) and a.alerts==1
    for item in (None,{},dict(valid=False),dict(valid=True)):
        f['safety']=item
        assert tick(a,f,1.24)==STOP
    f['safety']=clear()
    assert tick(a,f,1.1)==STOP
    assert a.step(1.6,0,0,f,None)==STOP
    a,f=staged('RUSH')
    f['safety']=clear(zones={'blue':1})
    assert tick(a,f)==STOP
    a,f=staged('CARRY')
    f['cargo_kind']='orange'
    assert tick(a,f)==STOP and a.state=='RESET_OPEN'
    a,f=staged('CARRY')
    f['banks']['blue']=f['banks'].pop('red')
    assert tick(a,f)[0]=='drive' and not a.released
    a,f=staged('CARRY')
    a.high['green']=1
    for t in (1.,1.1,1.2,1.7):
        assert tick(a,f,t)==STOP and not a.released
    assert a.state=='ESC_BACK'
    for problem in ('wrong_side','no_new','two_new','replaced','unknown','blocked'):
        a,f=staged('VERIFY')
        f['pocket']='empty'
        a.push_at=.95
        a.baseline=bank('green',['green'])
        z=bank('green',['green'],add=True)
        if problem=='no_new':
            z=bank('green',['green'])
        if problem=='two_new':
            z=bank('green',['green','green'],add=True)
        if problem=='replaced':
            z['positions']['green'][0]=.85
        if problem=='unknown':
            z['ambiguous']=True
        if problem=='blocked':
            f['pocket']='single'
        f['banks']={'blue' if problem=='wrong_side' else 'red':{'green':z}}
        for t in (1,1.1,1.2,1.3,1.7):
            tick(a,f,t)
        assert not a.history and not a.score and a.state in ('LEAVE','RESET_OPEN')
        assert not a.choose([['orange',.1,0,.2]],2)
    a,f=staged('VERIFY')
    f['pocket']='empty'
    a.push_at=.92
    f['banks']['red']['green']=bank('green',[],add=True)
    for t in (1.,1.,1.,1.1):
        tick(a,f,t)
        assert a.score==0
    tick(a,f,1.2)
    assert a.score==5 and a.state=='LEAVE'
    a,f=staged('CARRY')
    f['banks']['red']['green'].update(lip_y=220,blocked=True,crowded=True)
    assert tick(a,f)==('drive',28,28)
    a,f=staged('RUSH')
    f['safety']=clear(valid=False)
    assert tick(a,f)==STOP and tick(a,f,16.01)==STOP and a.state=='UNCONFIRMED'
    f['safety']=clear()
    assert tick(a,f,16.1)==STOP and a.finish_reason=='idle_limit'
    a,f=staged('FIND')
    a.await_empty=False
    f.update(pocket='empty',cargo_kind=None)
    tick(a,f,yaw=365)
    assert a.state=='EXPLORE' and tick(a,f,1.1)==('drive',20,20)
    f['lane_clear']=False
    assert tick(a,f,1.12)==STOP and a.state=='FIND'
    a,f=staged('FIND')
    a.await_empty=False
    a.history=[{'kind':'green'}]
    assert tick(a,f,175)==STOP and a.finish_reason=='budget'
    a,f=staged('PUSH')
    f['pocket']='empty'
    f['banks']['red']['green']=bank('green',[],add=True)
    assert tick(a,f)==STOP and a.state=='EXIT' and not a.score
    a,f=staged('RELEASE')
    f['banks']['red']['green']=bank('green',['green'])
    assert tick(a,f)==STOP and a.state=='CARRY' and not a.released
    print('B3_FINISH_CHECKS_OK 首趟锁、时间预算、重复帧、换件、错区、重复计分、险情复核')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('请关闭 Python -O 优化')
    print('Demo 08 无车回放。模拟相机观测、物块位移和角速度，估分仅验证程序逻辑。')
    checks()
    for team in ('red','blue'):
        replay(team)
    for state in ('RUSH','SPIN','CARRY'):
        replay('blue',state)
    from test_race_driver import Board,pulse
    from b3_robot.race_driver import Driver
    b=Board()
    drv=Driver(b,b,dict(driver_verified=True,servo=dict(gate='gate',gimbal='gimbal'),
               encoder={s:dict(forward_ph_sign=1) for s in ('left','right')}),pulse,lambda:b.t)
    for _ in range(260):
        b.t+=.02
        drv.sample()
    drv.arm()
    try:
        replay('red',driver=drv)
    finally:
        drv.stop()
    print('B3_FINISH_OK')
