"""One autonomous green pickup. Decisions use fresh observations, never UART."""
from .race import STOP, drive, turn
from .poses import FLAT, OPEN, DOWN
from .pocket_check import Tilt, gate_profile
from .separation import PARAMS, Separation

LIMITS = {  # initial, min, max
    **PARAMS,
    'turn_pwm': (26, 20, 32), 'forward_pwm': (24, 20, 32),
    'turn_s': (.12, .06, .20), 'far_s': (.18, .08, .25),
    'near_s': (.10, .06, .16), 'settle_s': (.15, .10, .50),
    'far_tol_px': (32, 15, 45), 'near_tol_px': (40, 20, 55),
    'switch_y': (265, 245, 280), 'scan_deg': (60, 15, 180),
    'retry_s': (.20, .10, .30), 'timeout_s': (60, 20, 120),
    'pickup_reserve_s': (25, 0, 30)
}
DEFAULTS = {k:v[0] for k,v in LIMITS.items()}
MAX_AGE = .22
GATE = gate_profile()


def validate(cfg):
    if type(cfg) is dict:
        cfg = {**{k:DEFAULTS[k] for k in PARAMS},'pickup_reserve_s':DEFAULTS['pickup_reserve_s'],**cfg}
    if type(cfg) is not dict or cfg.keys()!=LIMITS.keys():
        raise ValueError('pick-settings.json 字段不符')
    for k, (default, lo, hi) in LIMITS.items():
        v = cfg[k]
        if (type(v) not in (int,float) or not lo<=v<=hi
                or (type(default) is int and type(v) is not int)):
            raise ValueError(f'{k} 超出范围 {lo}..{hi}')
    return cfg


class Trial:
    servos = {'FLAT': ('gate', FLAT, 'LOOK'), 'LOOK': ('gimbal', 50, 'FIND'),
              'V_DOWN': ('gimbal', DOWN, 'WEDGE'), 'V_LOWER': ('gate', FLAT, 'WEDGE'),
              'V_OPEN': ('gate', OPEN, 'TAKE'),
              'OPEN': ('gate', OPEN, 'DOWN'), 'DOWN': ('gimbal', DOWN, 'TAKE'),
              'CLOSE': ('gate', FLAT, 'CHECK'), 'RESET_OPEN': ('gate', OPEN, 'BACK')}

    def __init__(self, now, yaw, settings):
        self.cfg = validate(settings)
        self.origin, self.start = yaw, now
        self.deadline = now+self.cfg['timeout_s']
        self.committed = False
        self.result = self.tilt = self.target = self.lost = None
        self.note = ''
        self.travel = 0.
        self.motor = STOP
        self.scan = 1
        self.retries = self.pulses = self.stalls = 0
        self.last = -1.
        self.split = Separation()
        self.layout = None
        self.peel_side = 'R'
        self.peel_yaw = yaw
        self.peel_reopen = False
        self.probe = None
        self.tracking = False
        self.enter('COUNTDOWN', now)

    @property
    def mode(self):
        if self.state in ('TAKE','ARM') or (self.state=='CLOSE' and not self.closing):
            return 'RELOOK' if self.split.relook else 'NEAR'
        return {'FIND':'FAR','WEDGE':'WEDGE','BACK':'NEAR',
                'CHECK':'CHECK','PEEL_PUSH':'FAR','PEEL_FLICK':'FAR',
                'PEEL_BACK':'FAR'}.get(self.state,'WAIT')

    def enter(self, state, now):
        # Reserve time for one pickup, even if most of the search budget was
        # spent waiting for an approach. Reacquisition cannot extend it again.
        if state in ('OPEN','V_DOWN') and not self.committed:
            self.deadline = max(self.deadline,now+self.cfg['pickup_reserve_s'])
            self.committed = True
        if state=='FIND':
            self.split = Separation()
            self.target = self.layout = None
        if state=='WEDGE':
            self.split.missing = None
        if state=='TAKE':
            self.target = None
        self.state, self.since = state, now
        self.lost = self.probe = None
        self.stalls = 0
        return self.rest(now)

    def rest(self, now):
        self.tracking = False
        if self.motor!=STOP and min(self.motor[1:])>0:
            self.travel += min(now,self.until)-self.began
        self.motor = STOP
        self.after = now+self.cfg['settle_s']
        self.good = 0
        return STOP

    def finish(self, reason):
        self.result = reason
        self.motor = STOP
        return STOP

    def recover(self, now, reason, reopen=False):
        self.note = reason
        self.retries += 1
        self.target = self.tilt = None
        self.peel_reopen = reopen
        if reopen and self.retries >= 4:
            return self.finish('RETRY_LIMIT_' + reason)
        return self.enter('RESET_OPEN' if reopen else 'BACK',now)

    def pulse(self, now, cmd, seconds, why):
        self.note = why
        self.pulses += 1
        self.began,self.until = now,now+seconds
        if cmd[1]!=cmd[2]:
            self.travel = 0.
        self.motor = cmd
        return cmd

    def scan_step(self, now, yaw):
        cfg = self.cfg
        if (yaw-self.origin)*self.scan>=cfg['scan_deg']:
            self.scan *= -1
        return self.pulse(now,turn(self.scan*cfg['turn_pwm']),cfg['turn_s'],'SCAN')

    def follow(self, now, f, fresh):
        # Use only fresh, aligned visual contact points for continuous approach.
        # Do not infer travel from uncalibrated wheel counts or pulse duration.
        b,dx = f['bottom'],f['dx']
        if (now-f['stamp']>.12 or abs(dx)>self.cfg['near_tol_px']
                or f.get('pocket')=='SINGLE' or b>=350 or f.get('foot_y',0)>=405
                or abs(b-self.target[1])>60 or abs(f['cx']-self.target[0])>50):
            self.note = 'RECHECK_RANGE'
            return self.rest(now)
        if not fresh:
            return self.motor
        self.target = (f['cx'],b)
        if b>=self.progress_y+4:
            self.progress_y,self.progress_at = b,now
        if now-self.progress_at>.55 or now>=self.until:
            self.note = 'CHECK_PROGRESS'
            return self.rest(now)
        pwm = self.cfg['forward_pwm'] if b<270 else min(22,self.cfg['forward_pwm'])
        trim = 0 if abs(dx)<20 else (2 if dx>0 else -2)
        self.motor = ('drive',min(32,max(20,pwm+trim)),min(32,max(20,pwm-trim)))
        return self.motor

    def step(self, now, yaw, f, imu, done):
        if self.result:
            return STOP
        cfg = self.cfg
        age = now-self.since
        if now>=self.deadline:
            return self.finish('TIME_LIMIT')
        stamp = f['stamp']
        fresh = stamp>self.last
        self.last = max(self.last,stamp)
        if self.state=='COUNTDOWN':
            return self.enter('FLAT',now) if age>=2 else STOP
        if self.state in ('ARM','CLOSE','CHECK'):
            err = self.tilt.read(now,imu,arm=self.state=='ARM')
            if err or self.tilt.degrees>=GATE['jam_tilt_deg']:
                return self.recover(now,err or 'GATE_JAMMED',self.state!='ARM')
        if self.state in self.servos:
            role,angle,nxt = self.servos[self.state]
            if done(role,angle):
                return self.enter(nxt,now)
            if self.state=='CLOSE' and not self.closing:
                # After the first pulse the moving gate necessarily obscures the ROI.
                if not 0<=now-stamp<=MAX_AGE or f.get('veto') or not f.get('ready'):
                    self.tilt = None
                    return self.enter('TAKE',now)
                self.closing = True
            return ('servo',role,angle)
        if not 0<=now-stamp<=MAX_AGE or f['mode']!=self.mode:
            self.note = 'WAIT_CAMERA'
            self.split.active = False
            self.split.last = None
            return self.rest(now)
        if self.state=='CHECK':
            self.note = 'CHECK_LOAD'
            if fresh and stamp>=self.after:
                dx,dy = GATE['max_slip_xy']
                ok = (f.get('inside') and abs(f['cx']-self.target[0])<=dx
                      and self.target[1]-f['bottom']<=dy)
                self.good = self.good+1 if ok else 0
                if self.good>=3 and age>=GATE['close_watch_s']:
                    return self.finish('CLOSED_SINGLE')
            if age>1.5:
                if f.get('error') in ('EMPTY','FOREIGN','AREA_HIGH','TWO_GREENS'):
                    return self.recover(now,'RETRY_'+f['error'],True)
                return self.finish('CLOSED_UNVERIFIED')
            return STOP
        if self.state=='PEEL_PUSH':
            if f.get('veto')=='OBSTACLE_danger':
                return self.enter('FIND',now)
            if self.motor==STOP:
                self.peel_yaw = yaw
                return self.pulse(now,drive(cfg['forward_pwm']),.28,'PEEL_PUSH')
            if now>=self.until:
                self.rest(now)
                return self.enter('PEEL_FLICK',now)
            return self.motor
        if self.state=='PEEL_FLICK':
            if f.get('veto')=='OBSTACLE_danger':
                return self.enter('FIND',now)
            sign = -1 if self.peel_side=='R' else 1
            if self.motor==STOP:
                self.peel_yaw = yaw
                return self.pulse(now,turn(sign*cfg['turn_pwm']),.45,'PEEL_FLICK_'+self.peel_side)
            if now>=self.until or abs(yaw-self.peel_yaw)>=28:
                self.rest(now)
                return self.enter('PEEL_BACK',now)
            return self.motor
        if self.state=='PEEL_BACK':
            if self.motor==STOP:
                return self.pulse(now,drive(-24),.45,'PEEL_BACK')
            if now>=self.until:
                self.rest(now)
                return self.enter('FIND',now)
            return self.motor
        if self.state=='BACK':
            if self.motor!=STOP:
                if now<self.until:
                    return self.motor
                return self.enter('TAKE',now)
            if fresh and stamp>=self.after and f.get('pose')=='open':
                # Only retrace a short segment of our last straight approach.
                if self.peel_reopen:
                    seconds = cfg['retry_s']
                    self.peel_reopen = False
                else:
                    seconds = 0 if self.split.retreated else min(cfg['retry_s'],self.travel)
                if seconds<.06:
                    return self.enter('TAKE',now)
                self.travel = 0.
                self.split.retreated = True
                return self.pulse(now,drive(-22),seconds,'BACK_'+self.note)
            return STOP
        if self.state in ('WEDGE','TAKE'):
            cmd = self.split.observe(self,f,now,yaw,fresh)
            if cmd is not None:
                return cmd
        near = self.mode in ('NEAR','RELOOK')
        x,b = f.get('cx'),f.get('bottom')
        single = near and f.get('pocket')=='SINGLE' and not f.get('veto')
        if self.state=='ARM':
            if not single or not f.get('ready') or age>1.5:
                self.note = 'REACQUIRE'
                self.tilt = None
                return self.enter('TAKE',now)
            if fresh and self.tilt.ready():
                self.target = (x,b)
                self.note = 'SINGLE_STABLE'
                self.closing = False
                return self.enter('CLOSE',now)
            return STOP

        # A dubious frame can veto an action. It does not end the run.
        problem = f.get('veto')
        if not problem and x is None and (near or self.target):
            problem = 'LOST_TARGET'
        if not problem and x is not None and self.target and abs(x-self.target[0])>95:
            problem = 'TARGET_JUMP'
        if problem:
            self.note = problem
            if self.lost is None:
                self.lost = now
            if now-self.lost<.35:
                return self.rest(now)
            self.target = None
            if near:
                if (now-self.lost>1 and f.get('pocket')=='EMPTY' and not f.get('locked')
                        and f.get('frames',0)>=8 and not f.get('guidance')
                        and problem=='NO_ISOLATED_GREEN' and f.get('clear_to_reset')):
                    self.note = 'SEARCH_AGAIN'
                    return self.enter('FLAT',now)
                if self.travel>=.06 and now-self.lost>.65:
                    return self.recover(now,problem)
                return self.rest(now)
            if not f.get('scan_clear'):
                return self.rest(now)
            x = None
        else:
            self.lost = None

        if self.tracking:
            return self.follow(now,f,fresh)
        if self.motor!=STOP:
            if (now>=self.until or (x is not None and self.target is None) or single
                    or (not near and f.get('inspect') and self.motor[1]==self.motor[2])
                    or (x is not None and self.motor[1]==self.motor[2]
                        and b>=(GATE['y_safe_close'] if near else cfg['switch_y']))):
                return self.rest(now)
            return self.motor
        if not fresh or stamp<self.after:
            return STOP
        if x is None:
            self.good += 1
            if self.good>=4 and f.get('scan_clear'):
                return self.scan_step(now,yaw)
            return STOP
        if (not self.target or abs(x-self.target[0])>24 or abs(b-self.target[1])>30
                or self.layout!=f.get('layout')):
            self.good = 0
        self.layout = f.get('layout')
        self.target = (x,b)
        self.good += 1
        if self.good<3:
            return STOP
        if single:
            self.note = 'WAIT_STABLE'
            if f.get('ready'):
                self.tilt = Tilt(now)
                return self.enter('ARM',now)
            return STOP
        dx = f['dx']
        if near and (b>=GATE['y_safe_close'] or (b>=340 and abs(dx)>cfg['near_tol_px'])):
            return self.recover(now,'REALIGN')
        if abs(dx)>cfg['near_tol_px' if near else 'far_tol_px']:
            self.probe = None
            return self.pulse(now,turn(-cfg['turn_pwm'] if dx>0 else cfg['turn_pwm']),
                              cfg['turn_s'],'ALIGN')
        if not near and self.layout in ('PEEL','PILE'):
            self.peel_side = f.get('peel_side', self.peel_side)
            if b>=cfg['switch_y']-20:
                self.note = 'START_' + self.layout
                return self.enter('PEEL_PUSH',now)
        if not near and (b>=cfg['switch_y'] or f.get('inspect')):
            self.note = 'SWITCH_NEAR'
            return self.enter('V_DOWN' if self.layout=='V' else 'OPEN',now)
        if self.probe is not None:
            self.stalls = self.stalls+1 if b<self.probe+3 else 0
            if self.stalls>=5:
                if near:
                    return self.recover(now,'NO_PROGRESS')
                self.target = self.probe = None
                self.stalls = 0
                return self.scan_step(now,yaw) if f.get('scan_clear') else self.rest(now)
        self.probe = b
        if (near and b<350 and f.get('foot_y',0)<405
                and f.get('pose')=='open' and not f.get('locked')):
            self.progress_y,self.progress_at = b,now
            self.pulse(now,drive(cfg['forward_pwm']),3.5,'FOLLOW_GREEN')
            self.tracking = True
            return self.follow(now,f,True)
        seconds = cfg['near_s' if near else 'far_s']
        pwm = min(32,cfg['forward_pwm']+2*(self.stalls//2))
        return self.pulse(now,drive(pwm),seconds,'ADVANCE')

