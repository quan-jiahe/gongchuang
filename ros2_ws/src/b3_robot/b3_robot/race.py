"""Demo 07, first delivery. No simulation values or hardware imports here."""
import math
from .pocket_check import Tilt, gate_profile, validate_gate
from .poses import FLAT, OPEN, DOWN, FRONT

STOP = ('stop',)


# Manual H2 presets. 20 and 50 have separate near-contact references.
PILE_ROI = (.10,.45,.90,.80)
PILE_ROI_20 = (152/640,168/480,440/640,300/480)
PILE_ROIS = {20:PILE_ROI_20,50:(152/640,232/480,440/640,380/480),90:PILE_ROI}
PILE_TIPS = {20:(240/640,336/640,288/480),50:(234/640,330/640,366/480)}
PILE_FRAMES = 3
PILE_AGE = .25


def pile_view(boxes,width,height,h2=90):
    if h2 not in PILE_ROIS:
        raise ValueError('H2 preset')
    x,y,r,b = PILE_ROIS[h2]
    rows = [0]*18
    centers = []
    tip=False
    left,right,line=PILE_TIPS.get(h2,(0,0,0))
    for box in boxes:
        kind = box['kind']
        if kind not in ('green','orange','black') or not box['confidence'] >= (.28 if kind=='black' else .4):
            continue
        x1,y1,x2,y2 = box['xyxy']
        if not all(map(math.isfinite,(x1,y1,x2,y2))):
            continue
        l,h = (max(0,min(48,round((v/width-x)*48/(r-x)))) for v in (x1,x2))
        top,end = (max(0,min(18,round((v/height-y)*18/(b-y)))) for v in (y1,y2))
        if h<=l or end<=top:
            continue
        if (h-l)*(end-top)>=35:
            centers.append((l+h)/2)
            overlap=min(x2,right*width)-max(x1,left*width)
            if h2 in PILE_TIPS and y1<=line*height<=y2 and overlap>=width*48/640:
                tip=True
        for j in range(top,end):
            rows[j] |= ((1<<(h-l))-1)<<l
    def ratio(part,offset=0,bits=48):
        return sum(((n>>offset)&((1<<bits)-1)).bit_count() for n in part)/(bits*len(part))
    fill=ratio(rows)
    sides=[ratio(rows,i,16) for i in (0,16,32)]
    near=ratio(rows[-6:])
    wide=bool(centers and max(centers)-min(centers)>=8)
    if h2 in PILE_TIPS:
        hit=tip and wide and fill>=.55 and min(sides)>=.30 and near>=.40
    else:
        hit=wide and fill>=.60 and min(sides)>=.35 and near>=.50
    return dict(h2=h2,fill=round(fill,3),thirds=[round(a,3) for a in sides],
                near=round(near,3),count=len(centers),
                tip=tip if h2 in PILE_TIPS else None,hit=hit)


def pile_fresh(frame,now):
    return bool(frame and isinstance(frame.get('pile'),dict)
                and type(frame['pile'].get('hit')) is bool
                and 0<=now-frame['stamp']<=PILE_AGE)


def blank_profile():
    poses = {}
    for g in (FLAT, OPEN):
        for h in (FRONT, DOWN):
            poses[f'{g}_{h}'] = dict(template=None, patches=None, pocket=None, wings=None)
    return dict(
        motion=dict(turn_pwm=None, brake_s=None, turn_error_deg=None, rest_dps=None,
                    rush_s=None, reverse_s=None, scan_pwm=None, carry_pwm=None,
                    push_s=None, exit_s=None),
        vision=dict(max_age_s=None, frames=None, pose_error=None,
                    switch_m=None, mouth_m=None, center_m=None, turn_deg=None,
                    track_m=None, sweep_m=None, coast_m=None, margin_px=None,
                    foreground_delta=None, max_residual_px=None),
        zone=dict(red=None, blue=None, purple=None, black=None, min_area=None,
                  divider_fraction=None, lip_fraction=None, align_px=None,
                  release_y=None, inset_px=None, level_px=None),
        gate=gate_profile(), poses=poses)


def missing(cfg):
    """Unknown calibration cannot authorize a live start."""
    def walk(template, obj, path):
        if isinstance(template, dict):
            for key, required in template.items():
                yield from walk(required, obj.get(key) if isinstance(obj, dict) else None,
                                path + '.' + key if path else key)
        elif obj is None or obj == [] or obj == '':
            yield path
    template=blank_profile()
    if not cfg.get('gate',{}).get('enabled'):
        template.pop('gate')
    return list(walk(template, cfg, ''))


def validate(cfg):
    gate=cfg.get('gate',{})
    if not isinstance(gate,dict) or type(gate.get('enabled',False)) is not bool:
        raise ValueError('gate.enabled')
    fields = missing(cfg)
    if fields:
        raise ValueError('待实测 ' + ', '.join(fields))
    if gate.get('enabled'):
        validate_gate(gate)
    m, v, z = cfg['motion'], cfg['vision'], cfg['zone']
    for group, items in [('motion', m), ('vision', v), ('zone', z)]:
        for k, value in items.items():
            if group == 'zone' and k in ('red', 'blue', 'purple', 'black'):
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{group}.{k}')
            if k.endswith('_pwm') and (type(value) is not int or not 20 <= value <= 70):
                raise ValueError(k)
    if not (0 < m['turn_error_deg'] < 45 and m['rest_dps'] > 0 and
            all(0 < m[k] <= 5.0 for k in ('rush_s','reverse_s','push_s','exit_s')) and
            0 < v['max_age_s'] <= .35 and type(v['frames']) is int and v['frames'] >= 2
            and 0 < v['mouth_m'] < v['switch_m'] and 0 < v['center_m'] < v['sweep_m']
            and 0 < v['turn_deg'] < 45 and v['track_m'] > 0 and 0 < z['release_y'] < 480
            and 0 < z['divider_fraction'] <= 1 and 0 < z['lip_fraction'] <= 1):
        raise ValueError('检查动作窗口、复核帧数、姿态、距离和落区参数')


def mask_from(board):
    sig, mask, b, c = board.frame(0x1c)
    if sig != 0xb304 or mask > 15 or b or c:
        raise RuntimeError('需要 F407 2.3.7 三键菜单固件，未检测到 BUTTONS')
    return mask


def drive(pwm):
    return ('drive', pwm, pwm)


def turn(pwm):
    return ('drive', -pwm, pwm)


class Race:
    """All times in monotonic seconds, yaw in unwrapped degrees, left positive."""
    supports_gate_loop = True
    servos = {
        'OPEN': ('gate',OPEN,'FIND'), 'DOWN': ('gimbal',DOWN,'TAKE'),
        'CLOSE': ('gate',FLAT,'CONFIRM'), 'UP': ('gimbal',FRONT,'CARRY'),
        'RELEASE': ('gate',OPEN,'PUSH'), 'RESET_OPEN': ('gate',OPEN,'RESET_UP'),
        'RESET_UP': ('gimbal',FRONT,'BACK')
    }
    poses = {'FIND': [OPEN,FRONT], 'TAKE': [OPEN,DOWN],
             'CONFIRM': [FLAT,DOWN], 'CARRY': [FLAT,FRONT],
             'PUSH': [OPEN,FRONT], 'VERIFY': [OPEN,FRONT]}

    def __init__(self, cfg, team, now, yaw, trial=None):
        if team not in ('red','blue') or trial not in (None,'turn','rush','spin','opening'):
            raise ValueError('team/trial')
        if not trial:
            validate(cfg)
        self.cfg, self.team, self.trial = cfg, team, trial
        self.gate_loop = self.supports_gate_loop and not trial and cfg.get('gate',{}).get('enabled',False)
        self.fail_log = []
        self.last_gate_error = self.anchor = self.tilt = None
        self.recovering = False
        self.m, self.v, self.z = (cfg[k] for k in ('motion','vision','zone'))
        self.rushing = False
        self.pile_stamp = None
        self.pile_hits = 0
        self.started = self.at = now
        self.state = {'rush':'RUSH', 'spin':'SPIN'}.get(trial, 'TURN')
        self.origin = yaw
        self.trace = [self.state]
        self.prev = self.target = self.last_frame = self.push_at = None
        self.last_cmd, self.hits, self.braking = STOP, 0, False
        self.entered = self.released = False
        self.await_empty = False
        self.lost_since = None
        self.turn_sign = 1

    def go(self, state, now, yaw):
        self.state, self.at, self.origin = state, now, yaw
        self.hits, self.last_cmd, self.braking = 0, STOP, False
        self.lost_since = None
        self.turn_sign = 1
        self.trace.append(state)
        if self.gate_loop:
            if state=='TAKE':
                self.anchor=self.tilt=self.last_gate_error=None
            elif state=='CLOSE_ARM':
                self.tilt=Tilt(now)
            elif state=='PULL_BACK':
                self.pull_started=None
            elif state=='OPEN':
                self.recovering=False
        if state == 'BACK':
            self.target = self.prev = None
            self.entered = False
            self.await_empty = True
        return STOP

    def stable(self, yes):
        self.hits = self.hits+1 if yes else 0
        return self.hits >= self.v['frames']

    def step(self, now, yaw, rate, frame, servo_done, imu=None):
        s, m = self.state, self.m
        if s in ('DONE','TIME','TRIAL_END','UNCONFIRMED','SPIN_SHOCK','RUSH_NO_VIEW','RUSH_TIMEOUT'):
            return STOP
        if now - self.started >= 180:
            return self.go('TIME',now,yaw)
        elapsed = now-self.at
        if s in ('TURN','SPIN'):
            # Deliberately never take modulo 360. Zero heading error is not one full turn.
            angle = 45 if s=='TURN' else 360
            error = angle - (yaw-self.origin)
            if yaw-self.origin < -m['turn_error_deg']-5:
                raise RuntimeError('陀螺方向与左转相反')
            if elapsed > 15:
                raise RuntimeError('未完成转向，核对陀螺及轮子方向')
            if self.braking:
                if abs(rate) > m['rest_dps']:
                    return STOP
                if self.trial in ('turn','spin'):
                    return self.go('TRIAL_END',now,yaw)
                if abs(error) <= m['turn_error_deg']:
                    following = 'RUSH' if s=='TURN' else 'BACK'
                    if s=='SPIN' and self.trial=='opening':
                        following='TRIAL_END'
                    return self.go(following,now,yaw)
                self.braking = False
                self.turn_sign = 1 if error >= 0 else -1
            sign = self.turn_sign
            lead=max(0,sign*rate)*m['brake_s']
            if self.trial=='turn':
                # A brief rate spike must not cancel the first half of the turn.
                lead=min(angle/2,lead)
            if sign*error <= m['turn_error_deg'] + lead:
                self.braking = True
                return STOP
            return turn(sign*m['turn_pwm'])
        if s == 'RUSH':
            if not pile_fresh(frame,now):
                return self.go('RUSH_NO_VIEW',now,yaw)
            stamp=frame['stamp']
            if stamp>=self.at and (self.pile_stamp is None or stamp>self.pile_stamp):
                if self.pile_stamp is not None and stamp-self.pile_stamp>PILE_AGE:
                    self.pile_hits=0
                self.pile_stamp=stamp
                self.pile_hits=self.pile_hits+1 if frame['pile']['hit'] else 0
            if self.pile_hits>=PILE_FRAMES:
                return self.go('TRIAL_END' if self.trial=='rush' else 'SETTLE',now,yaw)
            if elapsed>=m['rush_s']:
                return self.go('RUSH_TIMEOUT',now,yaw)
            if frame['pile']['hit'] and not self.rushing:
                return STOP
            self.rushing=True
            return drive(50)
        if s == 'SETTLE':
            if abs(rate) <= m['rest_dps']:
                return self.go('SPIN',now,yaw)
            return STOP
        if s in ('BACK','EXIT'):
            duration=m['reverse_s' if s=='BACK' else 'exit_s']
            if s=='BACK' and self.recovering:
                duration=self.cfg['gate']['pull_back_s']
            if elapsed < duration:
                return drive(-20)
            return self.go('OPEN' if s=='BACK' else 'VERIFY',now,yaw)
        if self.gate_loop and s in ('TAKE','CLOSE_ARM','CLOSE','CONFIRM','PULL_BACK','RECHECK'):
            return self.gate_step(now,yaw,frame,servo_done,imu)
        if s in self.servos:
            role, angle, following = self.servos[s]
            if servo_done(role,angle):
                return self.go(following,now,yaw)
            return ('servo',role,angle)

        # Do not replay frames across servo changes, timed segments or camera loss.
        stamp = frame.get('stamp') if frame else None
        if (stamp is None or not self.at <= stamp <= now or now-stamp > self.v['max_age_s']
                or frame.get('pose') != self.poses[s] or not frame.get('calibrated')):
            self.hits, self.last_cmd = 0, STOP
            if self.lost_since is None:
                self.lost_since=now
            if now-self.lost_since > 15:
                return self.go('UNCONFIRMED',now,yaw)
            return STOP
        self.lost_since=None
        if s == 'PUSH' and self.push_at is not None and now-self.push_at >= m['push_s']:
            return self.go('EXIT',now,yaw)
        if self.last_frame is not None and stamp <= self.last_frame:
            return self.last_cmd if stamp == self.last_frame else STOP
        if self.last_frame is not None and stamp-self.last_frame > self.v['max_age_s']:
            self.hits = 0
            if s=='TAKE' and self.entered:
                return self.go('RESET_OPEN',now,yaw)
        self.last_frame = stamp
        self.last_cmd = self.visual(now,yaw,frame)
        return self.last_cmd

    def gate_step(self, now, yaw, frame, servo_done, imu):
        s,g=self.state,self.cfg['gate']
        elapsed=now-self.at
        def fail(reason):
            self.last_gate_error=reason
            self.fail_log.append((now,self.target,reason))
            self.recovering=True
            return self.go('RESET_OPEN',now,yaw)

        if not servo_done('gimbal',DOWN):
            return fail('GIMBAL')
        if s!='TAKE':
            error=self.tilt.read(now,imu,arm=s=='CLOSE_ARM',moving=s=='PULL_BACK')
            if error:
                return fail(error)
            if self.tilt.degrees>=g['jam_tilt_deg']:
                return fail('GATE_JAMMED')
        if s=='CLOSE':
            if not servo_done('gate',FLAT):
                return ('servo','gate',FLAT)
            if elapsed>=g['close_watch_s']:
                return self.go('CONFIRM',now,yaw)
            return STOP
        if s=='PULL_BACK':
            if not servo_done('gate',FLAT):
                return fail('GATE_POSE')
            if self.pull_started is None:
                self.pull_started=now
            if now-self.pull_started>=g['pull_back_s']:
                return self.go('RECHECK',now,yaw)
            return drive(-20)

        before=s in ('TAKE','CLOSE_ARM')
        if not servo_done('gate',OPEN if before else FLAT):
            return fail('GATE_POSE')
        if elapsed>(15 if s=='TAKE' else 1.5):
            return fail('GATE_TIMEOUT')
        stamp=(frame or {}).get('stamp')
        age=self.v['max_age_s']
        if stamp is None or not self.at<=stamp<=now or now-stamp>age:
            self.last_cmd=STOP
            self.hits=0
            if elapsed>age:
                return fail('STALE_VIEW')
            return STOP
        if not frame.get('calibrated') or frame.get('pose') not in (None,[OPEN if before else FLAT,DOWN]):
            return fail('POSE')
        if self.last_frame is not None and stamp<=self.last_frame:
            if stamp<self.last_frame:
                return fail('FRAME_ORDER')
            return self.last_cmd
        if self.last_frame is not None and self.last_frame>=self.at and stamp-self.last_frame>age:
            return fail('FRAME_GAP')
        self.last_frame=stamp
        self.last_cmd=STOP
        obs=frame.get('gate')
        if not obs or 'error' not in obs or not self.target:
            return fail('NO_TARGET')
        error=obs.get('error')
        if before and obs.get('dark_object'):
            return fail('DARK OBJECT')
        early=obs.get('bottom_y',0)<g['y_safe_close']
        if s=='TAKE' and early and error in ('EMPTY','AREA_LOW',None):
            # Leave distant approach to the original tracked, calibrated corridor.
            if (self.anchor or frame.get('pose')!=[OPEN,DOWN] or
                    frame.get('pocket') not in ('empty','entering')):
                return fail('EARLY')
            self.last_cmd=self.visual(now,yaw,frame)
            return self.last_cmd
        if error:
            return fail(error)
        if before and early:
            return fail('EARLY')
        point=obs['cx'],obs.get('foot_y',obs['bottom_y']),obs['bottom_y']
        if self.anchor:
            dx,dy=g['max_slip_xy']
            if abs(point[0]-self.anchor[0])>dx or abs(point[1]-self.anchor[1])>dy:
                return fail('SLIP')
            if s=='RECHECK' and self.anchor[2]-point[2]>dy:
                return fail('SLIP')
        if s=='TAKE':
            loc=obs.get('xy') or frame.get('cargo_xy')
            if loc:
                if math.dist(loc,self.target)>self.v['track_m']:
                    return fail('TRACK')
                self.target=tuple(loc)
            self.anchor=point
            self.hits+=1
            if self.hits>=2:
                self.entered=True
                return self.go('CLOSE_ARM',now,yaw)
        elif s=='CLOSE_ARM':
            if self.tilt.ready():
                return self.go('CLOSE',now,yaw)
        else:
            # The vehicle must be stationary for a fresh gravity reading.
            if self.tilt.gravity and self.tilt.last['accel']<=self.at:
                return STOP
            if s=='CONFIRM':
                self.anchor=point
                return self.go('PULL_BACK',now,yaw)
            if self.stable(True):
                return self.go('UP',now,yaw)
        return STOP

    def visual(self, now, yaw, f):
        s, m, v = self.state, self.m, self.v
        pocket = f['pocket']
        if s in ('TAKE','CONFIRM','CARRY') and pocket=='single':
            loc = f.get('cargo_xy')
            if not self.target or not loc or math.dist(loc,self.target)>v['track_m']:
                return self.go('RESET_OPEN',now,yaw)
            self.target=tuple(loc)
        if s in ('FIND','TAKE'):
            if s=='FIND' and self.await_empty:
                # A residual or a blind spot after reversing cannot authorize
                # an indefinite loop of further reverse moves.
                if not self.stable(pocket=='empty' and f.get('entry_clear')):
                    if now-self.at>=15:
                        return self.go('UNCONFIRMED',now,yaw)
                    return STOP
                self.await_empty=False
                self.hits=0
            if pocket == 'conflict':
                return self.go('RESET_OPEN',now,yaw)
            if s=='TAKE' and pocket=='single':
                if not self.entered or not f.get('entry_clear'):
                    return self.go('RESET_OPEN',now,yaw)
                if self.stable(True):
                    return self.go('CLOSE',now,yaw)
                return STOP
            candidates = f['targets']
            if s=='FIND' and pocket!='empty':
                return self.go('RESET_OPEN',now,yaw)
            if self.target:
                candidates = [pt for pt in candidates if math.dist(pt[:2],self.target)<=v['track_m']]
                if len(candidates)!=1:
                    return self.go('RESET_OPEN',now,yaw)
            if not candidates:
                self.hits=0
                self.prev=None
                if s=='TAKE':
                    return self.go('RESET_OPEN',now,yaw)
                return turn(m['scan_pwm'])
            # Larger predicted free corridor first, then smallest bearing error.
            x,y,_ = max(candidates,key=lambda p:(p[2],-abs(math.atan2(p[1],p[0])),-p[0]))
            if self.prev and math.dist(self.prev,(x,y))>v['track_m']:
                self.hits=0
            self.prev=(x,y)
            if s=='TAKE' and not self.target:
                return self.go('RESET_OPEN',now,yaw)
            if self.target:
                self.target=(x,y)
            if s=='TAKE' and pocket=='entering':
                loc=f.get('cargo_xy')
                if not loc or math.dist((x,y),loc)>v['track_m']:
                    return self.go('RESET_OPEN',now,yaw)
            bearing=math.degrees(math.atan2(y,x))
            if abs(bearing)>v['turn_deg'] and abs(y)>v['center_m']:
                self.hits=0
                return turn(m['scan_pwm'] if bearing>0 else -m['scan_pwm'])
            if s=='FIND':
                if not self.stable(True):
                    return STOP
                if x <= v['switch_m']:
                    self.target=(x,y)
                    return self.go('DOWN',now,yaw)
                return drive(20)
            self.hits = 0
            if not f.get('entry_clear') or pocket not in ('empty','entering'):
                return self.go('RESET_OPEN',now,yaw)
            if pocket=='empty':
                self.entered=False
            if pocket=='entering':
                if abs(y)>v['center_m']:
                    return self.go('RESET_OPEN',now,yaw)
                self.entered=True
            if x < v['mouth_m']-v['coast_m']:
                return self.go('RESET_OPEN',now,yaw)
            return drive(20)
        if s=='CONFIRM':
            if pocket!='single' or not f.get('entry_clear') or not self.entered:
                return self.go('RESET_OPEN',now,yaw)
            if self.stable(True):
                return self.go('UP',now,yaw)
            return STOP
        zone = f['zones'].get(self.team)
        if s=='CARRY':
            if pocket!='single' or not f.get('entry_clear'):
                return self.go('RESET_OPEN',now,yaw)
            if not zone:
                self.hits=0
                return turn(m['scan_pwm'])
            if zone['blocked']:
                self.hits=0
                return turn(-m['scan_pwm'])
            if abs(zone['dx'])>self.z['align_px']:
                self.hits=0
                return turn(m['scan_pwm'] if zone['dx']<0 else -m['scan_pwm'])
            if zone['lip_y']<self.z['release_y']:
                self.hits=0
                return drive(m['carry_pwm'])
            if zone['inside']:
                return self.go('UNCONFIRMED',now,yaw)
            if not zone['level']:
                self.hits=0
                return drive(-20)
            if self.stable(True):
                self.released=True
                return self.go('RELEASE',now,yaw)
            return STOP
        if s=='PUSH':
            if not zone or zone['blocked'] or not zone['level'] or abs(zone['dx'])>self.z['align_px']:
                return self.go('UNCONFIRMED',now,yaw)
            if self.push_at is None:
                self.push_at=now
            return drive(20)
        if s=='VERIFY':
            if self.stable(self.released and pocket=='empty' and zone and zone['level']
                           and not zone['blocked'] and zone['inside']==1 and zone['delivered']):
                return self.go('DONE',now,yaw)
            if now-self.at > 15:
                return self.go('UNCONFIRMED',now,yaw)
            return STOP
        raise ValueError(s)
