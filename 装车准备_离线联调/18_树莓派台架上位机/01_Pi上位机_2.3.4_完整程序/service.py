from collections import deque
import csv
import io
import json
import math
import secrets
import threading
import time
from pathlib import Path
import wire as w

ROOT=Path(__file__).resolve().parent
def require(ok,text):
    if not ok:raise w.Fault(text)

# H1: nameplate, not measured stops. H2: nominal scale only
# (0..180 mapped to 1000..2000 us). Override with real, monotone calibration points.
SERVO={
    'gate': ('pc6',1167,1667,[[120,1167],[180,1500],[210,1667]],'前门硬限位'),
    'gimbal': ('pc7',1000,2000,[[0,1000],[180,2000]],'试调估算'),
}
START_PWM=10

def validated(path):
    d=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    require(type(d) is dict and set(d)-{'driver_verified'}=={'encoder','servo'},'配置模式不符')
    require(set(d['encoder'])=={'left','right'} and set(d['servo'])=={'gate','gimbal'},'需要两轮和两舵机的字段')
    for e in d['encoder'].values():
        if e['forward_ph_sign'] is None:e['forward_ph_sign']=1
        c=e['wheel_counts_per_turn']
        require(c is None or type(c) is int and 1<=c<=1000000,'整轮实际计数范围不符')
        for k in ('forward_ph_sign','forward_count_sign'):
            require(e[k] is None or type(e[k]) is int and e[k] in (-1,1),'方向必须为 +1、-1 或 null')
    require(type(d.setdefault('driver_verified',False)) is bool,'驱动接线确认须为布尔值')
    for role,s in d['servo'].items():
        ch,lo,hi,nominal,source=SERVO[role]
        require(s['channel'] in (None,ch) and s['mode'] in (None,'position'),
                f'{role} 必须是 {ch} 定位舵机，请先核对旧配置')
        s.update(channel=ch,mode='position')
        p=s['points_deg_us']
        require(isinstance(p,list),'校准点应为数组')
        s['scale']='自定义' if p else source
        if not p:
            s['points_deg_us']=[r[:] for r in nominal]
            continue
        require(len(p)>=2 and all(isinstance(r,list) and len(r)==2 and type(r[0]) in (float,int)
                and -360<=r[0]<=360 and type(r[1]) is int and lo<=r[1]<=hi for r in p),'脉宽/角度校准点异常')
        require(all(a[0]<b[0] for a,b in zip(p,p[1:])),'角度应递增')
        if role=='gate':
            require(120<=p[0][0]<p[-1][0]<=210,'前门校准点必须在 120–210° 内')
        ds=[b[1]-a[1] for a,b in zip(p,p[1:])]
        require(all(x>0 for x in ds) or all(x<0 for x in ds),'脉宽校准点须单调')
    return d

def pulse(s,angle):
    p=s['points_deg_us']
    require(s['channel'] and s['mode']=='position' and len(p)>=2,'舵机未校准，或为连续舵机，不能按角度控制')
    require(type(angle) in (int,float) and math.isfinite(angle) and p[0][0]<=angle<=p[-1][0],'超出当前角度表范围')
    if s['channel']=='pc6':
        require(120<=angle<=210,'前门硬限位 120–210°')
        if s.get('scale')=='前门硬限位':return round(500+2000*angle/360)
    for (x,y),(u,v) in zip(p,p[1:]):
        if x<=angle<=u:return round(y+(v-y)*((angle-x)/(u-x)))
    raise w.Fault('不能外插舵机角度')

def angle_at(s,us):
    p=s['points_deg_us']
    for (x,y),(u,v) in zip(p,p[1:]):
        if min(y,v)<=us<=max(y,v):
            deg=x+(u-x)*(us-y)/(v-y)
            if s.get('scale')=='前门硬限位':deg=(us-500)*360/2000
            nearest=round(deg)
            if x<=nearest<=u and pulse(s,nearest)==us:return nearest
            return round(deg,2)
    return None

class MockBoard:
    """Only for --demo. No device files or real sensor values."""
    def __init__(self,time_fn=time.monotonic):
        self.clock=time_fn;self.t0=self.last=self.clock();self.ready=self.last
        self.counter=[320.,502.];self.phase=w.IDLE;self.key=False
        self.token=self.active_token=0;self.gen=0;self.ends=0;self.beat=0;self.duty=(0,0)
        self.refs=[0,0];self.servo=None
    def advance(self):
        n=self.clock();dt=n-self.last;self.last=n
        if self.key:self.phase=w.SW_STOP
        elif self.phase==w.SW_STOP:self.phase=w.ABORTED
        elif self.phase==w.ARMED and n-self.ready>=.30:self.phase=w.ABORTED
        elif self.phase==w.RUNNING:
            if n-self.beat>=.15 and self.beat+.15<self.ends:self.phase=w.ABORTED
            else:
                for i,x in enumerate(self.duty):
                    if abs(x)>=START_PWM:self.counter[i]+=max(0,dt-max(0,n-self.ends))*98*x*(1 if i==0 else -1)
                if self.servo and n-self.ready>=.25:
                    i,ref,target=self.servo
                    step=5*(1+int((n-self.ready-.25)/.02))
                    self.refs[i]=ref+max(-step,min(step,target-ref))
                if n>=self.ends:self.phase=w.DONE
        if self.phase!=w.RUNNING:self.duty=(0,0)
        if self.phase!=w.ARMED:self.token=0
    def version(self):return '2.3 / 模拟'
    def diagnostics(self):
        return dict(sw1_down=self.key,overrun=0,line_error=0,rx_drop=0,rejected=0)
    def gyro(self):
        dt=self.clock()-self.t0
        return [round(.13*math.sin(dt),3),-.08, round(.3+.1*math.cos(dt*2),3)],0
    def board_ms(self):return round((self.clock()-self.t0)*1000)&0xffffffff
    def exchange(self,op,token=0,a=0,b=0,c=0):
        self.advance();n=self.clock()
        prior=self.phase
        if op==w.REFS:return self.phase,0,*self.refs
        if op==w.STOP:
            self.phase=w.SW_STOP if self.key else w.IDLE
            self.token=0;self.duty=(0,0)
        elif op==w.PREP:
            require(a==w.VERSION and not self.key,'SW1 (PD3) 已按下，请先松开')
            require(self.phase not in (w.ARMED,w.RUNNING),'请先停止本次动作')
            self.phase=w.ARMED;self.ready=n;self.gen=self.gen%65535+1;self.token=self.gen
        elif op==w.KEEP:
            if self.phase!=w.DONE:
                require(self.phase==w.RUNNING and token==self.active_token and a==(self.beat_num+1)&65535,'动作已结束')
                self.beat=n;self.beat_num=a
        elif op!=w.STATUS:
            require(self.phase==w.ARMED and token==self.token,'操作票据无效')
            self.active_token=token;self.token=0;self.phase=w.RUNNING
            self.ready=self.beat=n;self.beat_num=0;self.servo=None
            self.duty=(w.signed(a),w.signed(b)) if op==w.DUAL else (0,0)
            if op!=w.DUAL:
                i=int(op==w.PC7_ANGLE)
                self.refs[i]=a
                self.servo=(i,a,b)
            self.ends=(n+c*.001 if c else math.inf) if op==w.DUAL else n+max(.7,.55+.02*((abs(b-a)+4)//5))
        return self.phase,prior if op==w.STOP else self.token,*(int(v)&65535 for v in self.counter)

class Hub:
    def __init__(self,board,config,enabled=False,demo=False):
        self.board=board;self.config=config;self.enabled=enabled;self.demo=demo
        self.lock=threading.RLock()
        self.mono=time.monotonic
        self.sample_at=None;self.prev=None;self.prev_tick=None
        self.version=None;self.phase=w.IDLE;self.tok=0;self.mail='未连接 F407'
        self.verified=False;self.recovering=False;self.next_probe=0.;self.link_state='no_handshake'
        self.serial_stats={'status_fail':0,'info_fail':0,'aux_fail':0,'recovery':0,
                           'clock_discontinuity':0,'status_ok':0,'status_retry':0,
                           'retry_ok':0,'sample_expired':0,'control_fail':0}
        self.link_events=deque(maxlen=48)
        self.fail_streak=0;self.clean_streak=0
        self.diag=None;self.diag_at=None
        self.confirm_at=None
        self.next_aux=0.;self.aux_kind=0;self.aux_msg='';self.last_report=0.;self.elapsed_src=None
        self.rate=[None,None];self.raw=[None,None];self.total=[0,0];self.rpm=[None,None]
        self.gyro=None;self.gage=None;self.gyro_at=None;self.last_imu=0
        self.grant=None;self.grant_token=None
        self.active=None;self.last=None;self.count=0;self.peak=[0.,0.]
        self.refs=None;self.last_ticket=None
        self.trials={'left':{},'right':{}}
        self.slast={k:None for k in config['servo']}
        self.rows=deque(maxlen=24000)
        self.records=[]
        self.cut=threading.Event()
    def spawn(self):
        def work():
            while not self.cut.is_set():
                self.poll();self.cut.wait(.045)
        th=threading.Thread(target=work,daemon=True);th.start()
        return th
    def _event(self,where,detail):
        self.link_events.append({'unix_s':round(time.time(),3),'source':where,'detail':str(detail)})
    def _degrade(self,e,where):
        # Never retry a command or renew an outstanding authorization.
        pending=where=='CONTROL' or self.grant is not None or self.active is not None
        counter={'STATUS':'status_fail','INFO':'info_fail','CLOCK':'clock_discontinuity',
                 'AGE':'sample_expired','CONTROL':'control_fail','STOP':'control_fail'}[where]
        self.serial_stats[counter]+=1
        self._event(where,e)
        first=(self.link_state=='ready')
        self.link_state=('mismatch' if isinstance(e,w.FirmwareMismatch) else
                         'timeout' if self.version is not None else 'no_handshake')
        self.verified=False
        self.confirm_at=None
        self.clean_streak=0;self.fail_streak=min(self.fail_streak+1,5)
        delay=.12*2**(self.fail_streak-1)
        if self.link_state=='mismatch':delay=max(.6,delay)
        self.next_probe=self.mono()+delay
        self.next_aux=self.next_probe+.5
        self.aux_msg='';self.diag_at=None
        self.mail=f'{where}: {e}'
        if self.sample_at is not None:self.recovering=True
        self.rate=[None,None];self.rpm=[None,None];self.prev=None;self.prev_tick=None
        self.elapsed_src=None
        self.gyro=None;self.gage=None;self.gyro_at=None
        self.grant=None;self.grant_token=None
        self.refs=None
        self.trials={'left':{},'right':{}}
        if self.active:self.finish('通讯超时，已撤回操作许可')
        if pending and where!='STOP' and self.enabled and self.version is not None:
            try:self.board.exchange(w.STOP)
            except (w.Fault,OSError) as stop_error:
                self._event('STOP',stop_error)
                self.mail+='；STOP 未确认，请立即切断动力'
        if first or self.link_state=='mismatch':
            self._report(self.mail)
    def _report(self,text):
        now=self.mono()
        if now-self.last_report>3:
            self.last_report=now
            print('[B3 串口]',text,flush=True)
    def take_status(self):
        self.phase,self.tok,left,right=self.board.exchange(w.STATUS)
        return left,right
    def _poll_status(self):
        started=self.mono()
        try:
            counts=self.take_status()
        except w.NoReply as e:
            # A fresh sequence number excludes the delayed first reply. No
            # second request in handshake, arming, motion or control RPCs.
            if (e.op!=w.STATUS or not self.online() or self.cut.is_set()
                    or self.grant is not None or self.active is not None
                    or self.phase not in (w.IDLE,w.DONE,w.ABORTED)):
                raise
            self.next_aux=self.mono()+.6
            self.clean_streak=0
            self.serial_stats['status_retry']+=1
            self._event('STATUS_RETRY',e)
            started=self.mono()
            counts=self.take_status()
            self.serial_stats['retry_ok']+=1
        self.serial_stats['status_ok']+=1
        return counts,started,self.mono()
    def _aux(self):
        # Give direction lease/status priority: never request auxiliary data
        # during a local arm or a pulse. No read retry can renew motor output.
        now=self.mono()
        if (self.grant or self.active or now<self.next_aux or not self.online()
                or self.phase in (w.ARMED,w.RUNNING)):
            return
        self.next_aux=now+.145
        if self.refs is None:kind='REFS'
        else:
            kind=('GYRO','CLOCK','GYRO','DIAG')[self.aux_kind%4]
            self.aux_kind+=1
        try:
            if kind=='REFS':
                _,_,*self.refs=self.board.exchange(w.REFS)
                if self.aux_msg.startswith('REFS'):self.aux_msg=''
            elif kind=='DIAG':
                diag=self.board.diagnostics()
                if self.diag is not None:
                    changed={k:v for k,v in diag.items() if k!='sw1_down' and v!=self.diag[k]}
                    if changed:self._event('MCU',changed)
                self.diag=diag;self.diag_at=self.mono()
                if self.aux_msg.startswith('DIAG'):self.aux_msg=''
            elif kind=='GYRO':
                self.gyro,self.gage=self.board.gyro();self.gyro_at=self.mono()
                self.aux_msg='' if self.gyro is not None else 'IMU 无有效样本'
            else:
                tick=self.board.board_ms()
                if self.prev_tick is not None:
                    before,local=self.prev_tick
                    board_dt=((tick-before)&0xffffffff)*.001
                    if abs(board_dt-(self.mono()-local))>.45:
                        self._degrade(w.Fault('板时钟跳变，按复位重新握手'),'CLOCK')
                        return
                self.prev_tick=(tick,self.mono())
                if self.aux_msg.startswith('CLOCK'):
                    self.aux_msg=''
        except (w.Fault,OSError) as e:
            self.serial_stats['aux_fail']+=1
            self.next_aux=self.mono()+.45
            self._event(kind,e)
            self.aux_msg=f'{kind}: {e}'
            if kind=='GYRO':
                self.gyro=None;self.gage=None;self.gyro_at=None
            elif kind=='CLOCK':self.prev_tick=None
            else:self.diag_at=None
            self._report(self.aux_msg)
    def poll(self):
        if not self.board:return
        with self.lock:
            if self.verified and not self.online():
                self._degrade(w.Fault('主状态超过 500 ms 未更新'),'AGE')
                return
            if self.confirm_at is not None and self.mono()-self.confirm_at>.5:
                self._degrade(w.Fault('恢复确认间隔超时'),'AGE')
                return
            if not self.verified and self.confirm_at is None:
                if self.mono()<self.next_probe:return
                if self.recovering:self.link_state='recovering'
                try:
                    self.version=self.board.version()
                except (w.Fault,OSError) as e:
                    self._degrade(e,'INFO')
                    return
            try:
                a,started,now=self._poll_status()
            except (w.Fault,OSError) as e:
                self._degrade(e,'STATUS')
                return
            if self.verified and not self.online():
                self._degrade(w.Fault('采样间隔超过 500 ms'),'AGE')
                return
            if self.recovering:
                # A single lucky pair in a stream of losses is not a stable
                # connection. No authorization or auxiliary RPC in this gap.
                if self.confirm_at is None:
                    self.confirm_at=now
                    self.mail='已收到 INFO + STATUS，等待下一次独立状态确认'
                    return
                self.confirm_at=None
                self.serial_stats['recovery']+=1
                self._event('RECOVERY','INFO + STATUS 已确认')
                self._report('INFO + STATUS 恢复；动作不会恢复')
            self.clean_streak+=1
            if self.clean_streak>=10:self.fail_streak=0
            self.verified=True;self.recovering=False
            self.link_state='ready';self.sample_at=now;self.mail='INFO + STATUS 已确认'
            # Raw encoder counts come from STATUS; time from the midpoint of
            # its request/reply on the Pi monotonic clock. No optional read is
            # required to keep the primary link or counts/s usable.
            sampled=(started+now)*.5
            self.elapsed_src='STATUS / Pi 单调时钟'
            if self.prev:
                old,last=self.prev
                dt=sampled-last
                if .010<=dt<=.5:
                    ds=[w.signed((n-v)&65535) for n,v in zip(a,old)]
                    self.rate=[round(d/dt,2) for d in ds]
                    self.total=[s+d for s,d in zip(self.total,ds)]
                    for i,k in enumerate(('left','right')):
                        e=self.config['encoder'][k]
                        scale=e['wheel_counts_per_turn'];sign=e['forward_count_sign']
                        self.rpm[i]=None if scale is None or sign is None else round(self.rate[i]*60/scale*sign,2)
                else:self.rate=[None,None];self.rpm=[None,None]
            self.prev=(a,sampled);self.raw=list(a)
            if self.active:
                self._track_counts(a)
                if self.phase!=w.RUNNING:
                    self.finish('正常到时' if self.phase==w.DONE else '板端停机 / 取消',self.phase==w.DONE)
                elif all(v is not None for v in self.rate):
                    self.count+=1
                    for i,v in enumerate(self.rate):self.peak[i]=max(self.peak[i],abs(v))
            if self.grant and self.phase!=w.ARMED:
                self.grant=None;self.grant_token=None
            gyro,gyro_age=self._gyro_sample(now)
            self.rows.append([round(time.time(),3),self.prev_tick[0] if self.prev_tick else None,
                              self.phase,self.version,*a,*self.total,*self.rate,*self.rpm,
                              *(gyro or [None]*3),gyro_age,
                              self.active['text'] if self.active else '',
                              self.active.get('pwm') if self.active else None,round(sampled*1000,3)])
        # Acquire again, allowing stop/keep/standby RPCs between STATUS and aux.
        # A concurrent HTTP action sets active or grant, which _aux sees.
        with self.lock:self._aux()
    def online(self):
        return self.verified and self.version is not None and self.sample_at is not None and self.mono()-self.sample_at<=.5
    def _gyro_sample(self,now):
        if self.gyro_at is None or self.gage is None:return None,None
        age=self.gage+round((now-self.gyro_at)*1000)
        return (self.gyro if age<380 else None),age
    def state(self):
        with self.lock:
            now=self.mono();online=self.online()
            gyro,gyro_age=self._gyro_sample(now)
            return {'up':online,'fw':self.version,'phase':self.phase if online else None,
                'phase_label':w.PHASE[self.phase] if online else
                ('固件不匹配' if self.link_state=='mismatch' else '未完成握手' if self.version is None else '停止授权 / 等待恢复'),
                'link_state':self.link_state if online or not self.verified else 'timeout',
                'app_revision':'2.3.4','aux_msg':self.aux_msg,'elapsed_src':self.elapsed_src,
                'link_events':list(self.link_events),
                'sw1_down':getattr(self.board,'key',None) if online else None,
                'mcu':self.diag,
                'mcu_age_ms':None if self.diag_at is None else round((now-self.diag_at)*1000),
                'probe_in_ms':0 if self.verified else max(0,round((self.next_probe-now)*1000)),
                'serial_stats':{**self.serial_stats,**getattr(self.board,'stats',{})},
                'age':None if self.sample_at is None else round((now-self.sample_at)*1000),
                'msg':self.mail,'control':self.enabled,'demo':self.demo,
                'raw':self.raw if online else [None,None],'rate':self.rate if online else [None,None],
                'total':self.total if online else [None,None],
                'rpm':self.rpm if online else [None,None], 'gyro':gyro if online else None,
                'gyro_age':gyro_age if online else None,
                'start_pwm':START_PWM,'encoder_trials':self.trials,
                'action_delta':self.delta[:] if self.active else None,
                'servo_refs':self.servo_refs() if online else {},
                'sensors':self.config,'servo_cmd':self.slast,'active':self.active and self.active['text'],
                'last':self.last,'marks':len(self.records),'sim_key':self.demo and self.board.key}
    def permit(self):
        with self.lock:
            require(self.enabled and self.online(),'未启用控制或没有通过台架固件握手')
            require(self.active is None and self.grant is None,'已有动作或授权')
            require(not getattr(self.board,'key',False),'SW1 已按下，禁止启动')
            try:self.phase,self.tok,*_=self.board.exchange(w.PREP,0,w.VERSION)
            except (w.NoReply,OSError) as e:
                self._degrade(e,'CONTROL')
                raise
            require(self.phase==w.ARMED and self.tok,'F407 拒绝准备')
            self.grant=secrets.token_urlsafe(20);self.grant_token=self.tok
            return {'ticket':self.grant,'text':'已取得本次操作票据'}
    def action(self,data):
        with self.lock:
            require(self.enabled and self.online() and self.active is None,'当前不可执行')
            require(self.grant and secrets.compare_digest(str(data.get('ticket')),self.grant),'没有本页面的新一次授权')
            try:self.take_status()
            except (w.Fault,OSError) as e:
                self._degrade(e,'STATUS')
                raise
            if not self.online():
                error=w.Fault('动作前采样已过期')
                self._degrade(error,'AGE')
                raise error
            require(self.phase==w.ARMED and self.tok==self.grant_token,'操作超时或 SW1 已停机，请重新操作')
            pin=self.grant_token
            kind=data.get('kind')
            if kind=='servo':
                role=data.get('role')
                require(role in ('gate','gimbal'),'无效舵机角色')
                s=self.config['servo'][role]
                require(self.refs is not None,'等待 F407 参考脉宽')
                i=int(role=='gimbal')
                ap=self.refs[i] or 1500
                ref=angle_at(s,ap)
                require(ref is not None,'板端参考不在校准表内；请断动力核对')
                require(data.get('ref_us')==self.refs[i],'板端参考已变化，请重新核对')
                if data.get('center') is True:
                    target=angle_at(s,1500);bp=1500
                    require(target is not None,'1500 µs 不在校准表内')
                else:
                    target=data.get('deg')
                    bp=pulse(s,target)
                if not i:
                    require(120<=target<=210 and 1167<=ap<=1667 and 1167<=bp<=1667,'前门超出硬限位')
                cmd=(w.PC7_ANGLE if i else w.PC6_ANGLE,pin,ap,bp,0)
                label=f'{"H2 云台" if i else "H1 前门"} {target}° / {bp} µs'
                summary={'text':label,'role':role,'target':target,'channel':s['channel'],'us':bp}
            else:
                require(self.config['driver_verified'],'先断动力核实 DRV8701 的 EN/PH 与左右通道，再配置 driver_verified')
                pwm=data.get('pwm')
                require(type(pwm) is int and 4<=pwm<=20,'PWM 仅支持整数 4–20%')
                direction=data.get('direction')
                if kind in ('jog','wheel'):
                    side=data.get('side')
                    require(side in ('left','right') and direction in ('positive','negative'),'无效单轮测试')
                    sign=1 if direction=='positive' else -1
                    a,b=(pwm*sign,0) if side=='left' else (0,pwm*sign)
                    time_ms=0
                    suffix='按住'
                    if kind=='jog':
                        time_ms=data.get('ms')
                        require(type(time_ms) is int and 50<=time_ms<=250,'点动时长 50–250 ms')
                        suffix=f'{time_ms} ms'
                    label=f'{"左" if side=="left" else "右"}轮 PH{"高" if sign>0 else "低"}，{pwm}% / {suffix}'
                elif kind=='drive':
                    dirs={'forward':(1,1),'back':(-1,-1),'left':(-1,1),'right':(1,-1)}
                    require(direction in dirs,'无效整车方向')
                    sign_l=self.config['encoder']['left']['forward_ph_sign'];sign_r=self.config['encoder']['right']['forward_ph_sign']
                    require(sign_l and sign_r,'先标定两轮实际前进方向；未标定可用单轮 PH 点动')
                    x,y=dirs[direction];a,b=x*sign_l*pwm,y*sign_r*pwm
                    time_ms=0;side=None
                    label=f'{dict(forward="前进",back="后退",left="左转",right="右转")[direction]} {pwm}% / 按住'
                else:raise w.Fault('未知动作')
                cmd=(w.DUAL,pin,a&65535,b&65535,time_ms)
                summary={'text':label,'pwm':pwm,'side':side,'dir':direction,'configured_ph':[a,b]}
            ticket=self.grant
            self.grant=None;self.grant_token=None
            if kind=='servo':self.refs=None  # even a rejected/stale reference needs a refresh
            try:
                self.phase,_,*baseline=self.board.exchange(*cmd)
                require(self.phase==w.RUNNING,'F407 未进入本次动作')
            except (w.NoReply,OSError) as e:
                self._degrade(e,'CONTROL')
                raise
            except w.Fault:
                self._stop_attempt()
                raise
            self.baseline=baseline;self.delta=[0,0]
            self.active={**summary,'ticket':ticket,'pin':pin,'start':self.mono(),'n':0}
            self.count=0;self.peak=[0.,0.]
            if kind=='servo':
                self.slast[role]={'angle':target,'pulse':bp}
            return {'text':label}
    def servo_refs(self):
        if self.refs is None:return {}
        return {role:dict(us=us,angle=angle_at(self.config['servo'][role],us or 1500))
                for role,us in zip(('gate','gimbal'),self.refs)}
    def keep(self,data):
        with self.lock:
            a=self.active
            if not a and self.last_ticket and self.last_ticket==data.get('ticket'):
                return {'done':True,'valid':self.last['valid']}
            require(a and self.online() and a['ticket']==data.get('ticket'),'本次动作已结束')
            a['n']=(a['n']+1)&65535
            try:
                self.phase,_,*counts=self.board.exchange(w.KEEP,a['pin'],a['n'],0,0)
                self._track_counts(counts)
                if self.phase!=w.RUNNING:
                    self.finish('正常到时' if self.phase==w.DONE else '板端中止',self.phase==w.DONE)
                    return {'done':True,'valid':self.last['valid']}
                return {'done':False}
            except (w.NoReply,OSError) as e:
                self._degrade(e,'CONTROL')
                raise
            except w.Fault:
                self.finish('板端停机 / 心跳中止')
                self._stop_attempt()
                raise
    def _track_counts(self,counts):
        # Use the action ACK as zero. Include KEEP/STOP even between STATUS samples.
        for i,v in enumerate(counts):
            self.delta[i]+=w.signed((v-self.baseline[i])&65535)
        self.baseline=counts
    def _trial(self,a):
        side=a['side'];i=int(side=='right')
        trial=self.trials[side].copy()
        forward=(a['dir']=='positive')==(self.config['encoder'][side]['forward_ph_sign']==1)
        key='forward' if forward else 'reverse'
        delta=self.delta[i]
        trial[key]=delta
        trial['sign']=None
        if abs(delta)<4 or abs(self.delta[1-i])>=4:
            trial[key]=None
            trial['note']='计数过少或另一轮也在动，请停稳复测'
        elif not trial.get('forward') or not trial.get('reverse'):
            trial['note']='还需反转' if forward else '还需正转'
        elif trial['forward']*trial['reverse']>=0:
            trial['note']='正反同号，请核线复测'
        else:
            trial['sign']=1 if trial['forward']>0 else -1
            trial['note']='建议 forward_count_sign = %+d' % trial['sign']
        self.trials={**self.trials,side:trial}
    def finish(self,result,valid=False):
        if self.active:
            a=self.active
            self.last_ticket=a['ticket']
            self.last={k:v for k,v in a.items() if k not in ('ticket','pin','start','n')}
            self.last.update(result=result,samples=self.count,peak=self.peak[:],delta=self.delta[:],
                             valid=valid,duration_ms=round((self.mono()-a['start'])*1000))
            if a.get('side') and valid:self._trial(a)
            self.active=None
    def _stop_attempt(self):
        self.grant=None;self.grant_token=None
        if self.board and self.enabled and self.version is not None and self.link_state!="mismatch":
            try:
                self.phase,prior,*counts=self.board.exchange(w.STOP)
                if self.active:
                    self._track_counts(counts)
                    valid=prior in (w.RUNNING,w.DONE)
                    self.finish('手动停机' if valid else '板端已中止',valid)
                return {'text':'F407 已确认关闭输出'}
            except (w.Fault,OSError) as e:
                self.finish('STOP 未确认')
                self._degrade(e,'STOP')
                raise w.Fault('STOP 未确认，立即切断动力')
        return {'text':'无硬件控制'}
    def stop(self):
        with self.lock:return self._stop_attempt()
    def mark(self):
        with self.lock:
            require(self.last and self.last.get('side') in ('left','right') and self.last['valid'] and self.last.get('samples',0)>0 and not self.active,
                    '只能记录有编码采样的最近一次单轮测试')
            require(len(self.records)<1024,'记录已满，请先导出 CSV')
            v=self.last
            self.records.append([round(time.time(),3),v['side'],v['dir'],v['pwm'],*v['peak'],v['samples'],v['result'],*v['delta']])
            return {'text':f'已手工记录 {v["pwm"]}% 为本轮起转观察值'}
    def csv_text(self,marks=False):
        with self.lock:
            f=io.StringIO();cw=csv.writer(f)
            if marks:
                cw.writerow('unix_s,wheel,ph_sign,pwm_pct,left_peak_count_s,right_peak_count_s,samples,stop_reason,l_delta,r_delta'.split(','))
                cw.writerows(self.records)
            else:
                cw.writerow('unix_s,board_ms,phase,fw,l_raw16,r_raw16,l_total,r_total,l_count_s,r_count_s,l_rpm,r_rpm,gx_dps,gy_dps,gz_dps,imu_age_ms,action,pwm_pct,pi_status_sample_ms'.split(','))
                cw.writerows(self.rows)
            return '\ufeff'+f.getvalue()
