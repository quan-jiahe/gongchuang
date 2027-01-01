"""Autonomous green pickup using calibrated V-tip, fork arms, simultaneous dual-servo poses, and smooth visual servoing."""
from .race import STOP, drive, turn
from .poses import FLAT, OPEN, DOWN
from .pocket_check import Tilt, gate_profile
from .separation import PARAMS, Separation

LIMITS = {  # initial, min, max
    **PARAMS,
    'turn_pwm': (26, 20, 32), 'forward_pwm': (24, 20, 32),
    'turn_s': (.12, .06, .20), 'far_s': (.18, .08, .25),
    'near_s': (.10, .06, .16), 'settle_s': (.08, .08, .50),
    'far_tol_px': (32, 15, 45), 'near_tol_px': (40, 20, 55),
    'switch_y': (265, 245, 280), 'scan_deg': (60, 15, 180),
    'retry_s': (.22, .10, .35), 'timeout_s': (60, 20, 120),
    'pickup_reserve_s': (25, 0, 30)
}
DEFAULTS = {k: v[0] for k, v in LIMITS.items()}
MAX_AGE = .22
GATE = gate_profile()


def validate(cfg):
    if type(cfg) is dict:
        cfg = {**{k: DEFAULTS[k] for k in PARAMS}, 'pickup_reserve_s': DEFAULTS['pickup_reserve_s'], **cfg}
    if type(cfg) is not dict or cfg.keys() != LIMITS.keys():
        raise ValueError('pick-settings.json 字段不符')
    for k, (default, lo, hi) in LIMITS.items():
        v = cfg[k]
        if (type(v) not in (int, float) or not lo <= v <= hi
                or (type(default) is int and type(v) is not int)):
            raise ValueError(f'{k} 超出范围 {lo}..{hi}')
    return cfg


class Trial:
    # Unified dual-servo poses: move gate and gimbal simultaneously instead of waiting serially.
    poses = {
        'POSE_FAR':   (('gate', FLAT), ('gimbal', 50),   'FIND'),
        'POSE_NEAR':  (('gate', OPEN), ('gimbal', DOWN), 'TAKE'),
        'POSE_WEDGE': (('gate', FLAT), ('gimbal', DOWN), 'WEDGE'),
    }
    servos = {
        'V_OPEN':     ('gate', OPEN, 'TAKE'),
        'CLOSE':      ('gate', FLAT, 'CHECK'),
        'RESET_OPEN': ('gate', OPEN, 'BACK'),
    }

    def __init__(self, now, yaw, settings):
        self.cfg = validate(settings)
        self.origin, self.start = yaw, now
        self.deadline = now + self.cfg['timeout_s']
        self.committed = False
        self.result = self.tilt = self.target = self.lost = None
        self.wedge_cooldown_until = 0.0
        self.note = ''
        self.travel = 0.
        self.motor = STOP
        self.scan = 1
        self.retries = self.pulses = self.stalls = 0
        self.last = -1.
        self.split = Separation()
        self.layout = None
        self.peel_reopen = False
        self.probe = None
        self.tracking = False
        self.aligning = False
        self.align_dir = 0
        self.enter('COUNTDOWN', now)

    @property
    def mode(self):
        if self.state in ('TAKE', 'ARM') or (self.state == 'CLOSE' and not self.closing):
            return 'RELOOK' if self.split.relook else 'NEAR'
        return {'FIND': 'FAR', 'WEDGE': 'WEDGE', 'BACK': 'NEAR',
                'ESCAPE_BACK': 'NEAR', 'CHECK': 'CHECK'}.get(self.state, 'WAIT')

    def _pose_cmd(self, state, done):
        """Emit simultaneous dual-servo command (or single servo) immediately."""
        if state in self.poses:
            (r0, a0), (r1, a1), _ = self.poses[state]
            if done and done(r0, a0) and done(r1, a1):
                return None
            return ('servos', a0, a1)
        if state in self.servos:
            role, angle, _ = self.servos[state]
            if done and done(role, angle):
                return None
            return ('servo', role, angle)
        return STOP

    def enter(self, state, now, done=None):
        if state in ('POSE_NEAR', 'POSE_WEDGE') and not self.committed:
            self.deadline = max(self.deadline, now + self.cfg['pickup_reserve_s'])
            self.committed = True
        if state == 'FIND':
            if self.split.wedge_used:
                self.wedge_cooldown_until = max(self.wedge_cooldown_until, now + 12.0)
            self.split = Separation()
            if now < self.wedge_cooldown_until:
                self.split.wedge_used = True
            self.target = self.layout = None
        if state == 'WEDGE':
            self.split.missing = None
            self.split.reset_phase()
        if state == 'TAKE':
            self.target = None
            self.split.reset_phase()
        self.state, self.since = state, now
        self.lost = self.probe = None
        self.stalls = 0
        self.rest(now)
        # No idle settle pause before open-loop servo or reverse strokes.
        if state in self.poses or state in self.servos or state in ('BACK', 'ESCAPE_BACK', 'ARM'):
            self.after = now
        else:
            self.after = now + self.cfg['settle_s']
        if state in self.poses or (state in self.servos and state != 'CLOSE'):
            cmd = self._pose_cmd(state, done)
            if cmd is not None:
                return cmd
        if state == 'ESCAPE_BACK':
            return self.pulse(now, drive(-26), .50, 'ESCAPE_BACK')
        if state == 'BACK':
            seconds = self.cfg['retry_s'] if (self.peel_reopen or self.travel < .06) else min(self.cfg['retry_s'], self.travel)
            self.peel_reopen = False
            self.travel = 0.
            self.split.retreated = True
            return self.pulse(now, drive(-22), seconds, 'BACK_' + self.note)
        return STOP

    def rest(self, now):
        was_moving = self.motor != STOP
        self.tracking = False
        self.aligning = False
        if was_moving and min(self.motor[1:]) > 0:
            self.travel += min(now, self.until) - self.began
        self.motor = STOP
        if was_moving:
            self.after = now + self.cfg['settle_s']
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
        return self.enter('RESET_OPEN' if reopen else 'BACK', now)

    def pulse(self, now, cmd, seconds, why):
        self.note = why
        self.pulses += 1
        self.began, self.until = now, now + seconds
        if cmd[1] != cmd[2]:
            self.travel = 0.
        self.motor = cmd
        return cmd

    def scan_step(self, now, yaw):
        cfg = self.cfg
        if (yaw - self.origin) * self.scan >= cfg['scan_deg']:
            self.scan *= -1
        return self.pulse(now, turn(self.scan * min(23, cfg['turn_pwm'])), .28, 'SCAN')

    def follow(self, now, f, fresh):
        """Continuous visual-servo forward approach right into pocket without mid-way stutter."""
        near = self.mode in ('NEAR', 'RELOOK')
        b, dx = f.get('bottom'), f.get('dx')
        tol = self.cfg['near_tol_px' if near else 'far_tol_px']
        stop_y = 435 if near else self.cfg['switch_y']
        if (b is None or dx is None or now - f['stamp'] > .16 or abs(dx) > tol
                or (near and (f.get('pocket') == 'SINGLE' or f.get('foot_y', 0) >= 425))
                or b >= stop_y or (not near and f.get('inspect'))):
            self.note = 'RECHECK_RANGE'
            return self.rest(now)
        if not fresh:
            return self.motor
        self.target = (f['cx'], b)
        if b >= self.progress_y + 4:
            self.progress_y, self.progress_at = b, now
        if now - self.progress_at > .65 or now >= self.until:
            self.note = 'CHECK_PROGRESS'
            return self.rest(now)
        pwm = self.cfg['forward_pwm'] if b < 300 else min(22, self.cfg['forward_pwm'])
        trim = 0 if abs(dx) < 18 else (2 if dx > 0 else -2)
        self.motor = ('drive', min(32, max(20, pwm + trim)), min(32, max(20, pwm - trim)))
        return self.motor

    def align_turn(self, now, f, fresh):
        """Smooth visual-servo turn with staged PWM and early brake to prevent coasting overshoot."""
        dx = f.get('dx')
        near = self.mode in ('NEAR', 'RELOOK')
        tol = self.cfg['near_tol_px' if near else 'far_tol_px']
        stop_tol = max(22, int(tol * 0.85))
        if (dx is None or now - f['stamp'] > .16 or now >= self.until
                or (near and f.get('pocket') == 'SINGLE')
                or abs(dx) <= stop_tol or (dx * self.align_dir) > 0):
            return self.rest(now)
        if not fresh:
            return self.motor
        self.target = (f['cx'], f['bottom'])
        pwm = min(23, self.cfg['turn_pwm']) if abs(dx) >= 120 else 20
        self.motor = turn(self.align_dir * pwm)
        return self.motor

    def step(self, now, yaw, f, imu, done):
        if self.result:
            return STOP
        cfg = self.cfg
        age = now - self.since
        if now >= self.deadline:
            return self.finish('TIME_LIMIT')
        stamp = f['stamp']
        fresh = stamp > self.last
        self.last = max(self.last, stamp)

        if self.state == 'COUNTDOWN':
            return self.enter('POSE_FAR', now, done) if age >= 2 else STOP

        # Hard safety 1: IMU tilt jam detection during gate closure.
        if self.state in ('ARM', 'CLOSE', 'CHECK') and self.tilt is not None:
            err = self.tilt.read(now, imu, arm=self.state == 'ARM')
            if err or self.tilt.degrees >= GATE['jam_tilt_deg']:
                return self.recover(now, err or 'GATE_JAMMED', self.state != 'ARM')

        if self.state in self.poses:
            (r0, a0), (r1, a1), nxt = self.poses[self.state]
            if done(r0, a0) and done(r1, a1):
                return self.enter(nxt, now, done)
            return ('servos', a0, a1)

        if self.state in self.servos:
            role, angle, nxt = self.servos[self.state]
            if done(role, angle):
                return self.enter(nxt, now, done)
            if self.state == 'CLOSE' and not self.closing:
                if not 0 <= now - stamp <= MAX_AGE or f.get('veto') or not f.get('ready'):
                    self.tilt = None
                    return self.enter('TAKE', now, done)
                self.closing = True
            return ('servo', role, angle)

        # Open-loop timed reverse strokes do not wait for camera mode switch.
        if self.state == 'ESCAPE_BACK':
            if now >= self.until:
                self.rest(now)
                self.retries += 1
                nxt = 'POSE_FAR' if self.retries >= 2 else 'TAKE'
                return self.enter(nxt, now, done)
            return self.motor

        if self.state == 'BACK':
            if now >= self.until:
                return self.enter('TAKE', now, done)
            return self.motor

        if not 0 <= now - stamp <= MAX_AGE or f['mode'] != self.mode:
            self.note = 'WAIT_CAMERA'
            self.split.reset_phase()
            return self.rest(now)

        if self.state == 'CHECK':
            self.note = 'CHECK_LOAD'
            if fresh and stamp >= self.after:
                dx, dy = GATE['max_slip_xy']
                strict_ok = (f.get('inside') and self.target is not None
                             and f.get('cx') is not None and f.get('bottom') is not None
                             and abs(f['cx'] - self.target[0]) <= dx
                             and self.target[1] - f['bottom'] <= dy)
                # Lowered black V-bar can trigger dark_object/NO_BOX inside pocket_roi;
                # accept clean single-green area with zero foreign pixels when pose is down.
                gpx = f.get('green_px') or 0
                clean_down = (f.get('pose') == 'down' and f.get('foreign_px', 1) == 0
                              and 18000 <= gpx <= 39000
                              and f.get('error') not in ('EMPTY', 'FOREIGN', 'AREA_HIGH', 'TWO_GREENS'))
                self.good = self.good + 1 if (strict_ok or clean_down) else 0
                if self.good >= 3 and age >= GATE['close_watch_s']:
                    return self.finish('CLOSED_SINGLE')
            if age > 1.5:
                if f.get('error') in ('EMPTY', 'FOREIGN', 'AREA_HIGH', 'TWO_GREENS'):
                    return self.recover(now, 'RETRY_' + f['error'], True)
                return self.finish('CLOSED_UNVERIFIED')
            return STOP

        # Calibrated V-tip (WEDGE) and Fork-arm (TAKE) strokes take priority over generic vetoes.
        if self.state in ('WEDGE', 'TAKE'):
            cmd = self.split.observe(self, f, now, yaw, fresh)
            if cmd is not None:
                return cmd

        near = self.mode in ('NEAR', 'RELOOK')
        x, b = f.get('cx'), f.get('bottom')
        single = near and f.get('pocket') == 'SINGLE' and not f.get('veto')

        if self.state == 'ARM':
            if not single or not f.get('ready') or age > 1.5:
                self.note = 'REACQUIRE'
                self.tilt = None
                return self.enter('TAKE', now, done)
            if fresh and self.tilt.ready():
                self.target = (x, b)
                self.note = 'SINGLE_STABLE'
                self.closing = True
                self.enter('CLOSE', now, done)
                return ('servo', 'gate', FLAT)
            return STOP

        # Hard safety 2: danger block or real target loss.
        problem = f.get('veto')
        if not problem and x is None and (near or self.target):
            problem = 'LOST_TARGET'
        if problem:
            self.note = problem
            if problem == 'OBSTACLE_danger':
                if near and now - self.lost > 1.5:
                    self.lost = None
                    self.retries = max(self.retries, 2)
                    return self.enter('ESCAPE_BACK', now, done)
                return self.rest(now)
            if self.lost is None:
                self.lost = now
            if self.aligning and problem in ('NO_ISOLATED_GREEN', 'LOST_TARGET') and now - self.lost < .22:
                return self.motor
            if (problem == 'NO_ISOLATED_GREEN' and not near
                    and self.layout in ('V', 'FORK') and self.target is not None
                    and self.motor == STOP and now - self.lost < .45):
                self.note = 'DEBOUNCE_' + self.layout
                return STOP
            if now - self.lost < .25:
                return self.rest(now)
            self.target = None
            if near:
                gmode = (f.get('guidance') or {}).get('mode')
                if (now - self.lost > .55 and (gmode == 'HOLD' or f.get('pocket') == 'MULTIPLE')) or (
                        now - self.lost > .90 and gmode not in ('V', 'FORK')):
                    if f.get('pocket') == 'EMPTY' and not f.get('locked'):
                        self.note = 'ESCAPE_FIND'
                        return self.enter('POSE_FAR', now, done)
                    self.note = 'ESCAPE_BACK'
                    return self.enter('ESCAPE_BACK', now, done)
                if self.travel >= .06 and now - self.lost > .50:
                    return self.recover(now, problem)
                return self.rest(now)
            self.layout = None
            x = None
        else:
            self.lost = None

        if self.aligning:
            return self.align_turn(now, f, fresh)
        if self.tracking:
            return self.follow(now, f, fresh)

        if self.motor != STOP:
            if now >= self.until or (x is not None and self.target is None) or single:
                return self.rest(now)
            return self.motor

        if not fresh or stamp < self.after:
            return STOP

        if x is None:
            self.good += 1
            if self.good >= 3:
                return self.scan_step(now, yaw)
            return STOP

        # Immediate ARM once GatePreview confirms ready (no redundant double-debounce).
        if single:
            self.target = (x, b)
            if f.get('ready'):
                self.tilt = Tilt(now)
                return self.enter('ARM', now, done)
            self.note = 'WAIT_STABLE'
            return STOP

        if (not self.target or abs(x - self.target[0]) > 45 or abs(b - self.target[1]) > 40
                or self.layout != f.get('layout')):
            self.good = 0
        self.layout = f.get('layout')
        self.target = (x, b)
        self.good += 1

        if self.good < 2:
            return STOP

        dx = f['dx']
        if near and (b >= GATE['y_safe_close'] or (b >= 340 and abs(dx) > cfg['near_tol_px'])):
            return self.recover(now, 'REALIGN')

        if not near and b >= 420:
            self.retries = 0
            self.note = 'UNJAM_BACK'
            return self.enter('ESCAPE_BACK', now, done)

        if abs(dx) > cfg['near_tol_px' if near else 'far_tol_px']:
            self.probe = None
            self.align_dir = -1 if dx > 0 else 1
            self.aligning = True
            return self.pulse(now, turn(self.align_dir * cfg['turn_pwm']), 1.5, 'ALIGN')

        # If blocks are jammed right under the bumper in FIND (b >= 420), back out first!
        if not near and b >= 420:
            self.retries = 0
            self.note = 'UNJAM_BACK'
            return self.enter('ESCAPE_BACK', now, done)

        # Switch to calibrated H2=0 tool mode with simultaneous dual-servo movement!
        # NEVER lower the V-gate (POSE_WEDGE) when blocks are already under the gate (b >= 360)!
        if not near and (b >= cfg['switch_y'] or f.get('inspect')):
            use_wedge = self.layout == 'V' and not self.split.wedge_used and b < 360
            self.note = 'SWITCH_WEDGE' if use_wedge else 'SWITCH_NEAR'
            return self.enter('POSE_WEDGE' if use_wedge else 'POSE_NEAR', now, done)

        if self.probe is not None:
            self.stalls = self.stalls + 1 if b < self.probe + 3 else 0
            if self.stalls >= 4:
                if near:
                    return self.enter('ESCAPE_BACK', now, done)
                self.target = self.probe = None
                self.stalls = 0
                return self.scan_step(now, yaw)
        self.probe = b

        # Smooth continuous visual-servo approach in both FAR and NEAR!
        if (not near and b < cfg['switch_y']) or (
                near and b < 435 and f.get('foot_y', 0) < 425
                and f.get('pose') == 'open' and not f.get('locked')):
            self.progress_y, self.progress_at = b, now
            self.pulse(now, drive(cfg['forward_pwm']), 3.0, 'FOLLOW_GREEN' if near else 'APPROACH')
            self.tracking = True
            return self.follow(now, f, True)

        seconds = cfg['near_s' if near else 'far_s']
        return self.pulse(now, drive(cfg['forward_pwm']), seconds, 'ADVANCE')
