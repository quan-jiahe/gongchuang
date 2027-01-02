"""Clean 4-state, 3-zone foot-point pickup state machine with simultaneous dual-servo poses and zero kowtowing."""
import math

from .race import STOP, drive, turn
from .poses import FLAT, OPEN, DOWN
from .pocket_check import Tilt, angle, gate_profile
from .separation import PARAMS

ALIGN_LIMITS = {
    # PWM above the NAV minimum, error in pixels, camera time in seconds.
    'align_kp': (.04, 0, .2), 'align_ki': (.24, 0, .6),
    'align_kd': (.016, 0, .05), 'align_max_pwm': (28, 20, 32),
    'align_coast_s': (.075, 0, .15), 'align_px_deg': (7.5, 3, 12),
}
LIMITS = {  # initial, min, max (kept compatible with pick-settings.json)
    **PARAMS,
    **ALIGN_LIMITS,
    'turn_pwm': (26, 20, 32), 'forward_pwm': (24, 20, 32),
    'turn_s': (.12, .06, .20), 'far_s': (.18, .08, .25),
    'near_s': (.10, .06, .16), 'settle_s': (.08, .08, .50),
    'far_tol_px': (32, 15, 45), 'near_tol_px': (38, 20, 55),
    'switch_y': (265, 245, 280), 'scan_deg': (60, 15, 180),
    'retry_s': (.22, .10, .35), 'timeout_s': (60, 20, 120),
    'pickup_reserve_s': (25, 0, 30)
}
DEFAULTS = {k: v[0] for k, v in LIMITS.items()}
MAX_AGE = .22
GATE = gate_profile()
APEX_Y = 246.0
FORK_Y = 295.0
DIRECT_FRAMES = 3
DIRECT_TOL_PX = 32


def validate(cfg):
    if type(cfg) is dict:
        optional = (*PARAMS, *ALIGN_LIMITS, 'pickup_reserve_s')
        cfg = {**{k: DEFAULTS[k] for k in optional}, **cfg}
    if type(cfg) is not dict or cfg.keys() != LIMITS.keys():
        raise ValueError('pick-settings.json 字段不符')
    for k, (default, lo, hi) in LIMITS.items():
        v = cfg[k]
        if (type(v) not in (int, float) or not lo <= v <= hi
                or (type(default) is int and type(v) is not int)):
            raise ValueError(f'{k} 超出范围 {lo}..{hi}')
    return cfg


class _AlignPID:
    """One turn towards a visual target. Stop before reversing across center."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.stamp = None
        self.report = {}

    def start(self, dx, stamp):
        self.direction = 1 if dx < 0 else -1
        self.stamp = None
        return self.update(dx, stamp)

    def update(self, dx, stamp):
        # The caller stops on a sign change. PID controls turn magnitude only.
        error = abs(dx)
        cfg = self.cfg
        headroom = cfg['align_max_pwm'] - 20
        p = cfg['align_kp'] * error
        dt = stamp - self.stamp if self.stamp is not None else 0
        if dt <= 0 or dt > MAX_AGE or abs(error - self.error) > 80:
            # First frame, camera gap or probable target switch.
            self.i = self.rate = 0.0
        else:
            # Low-pass the pixel velocity to suppress box jitter. Limit stored
            # effort so a stalled turn can slow down as soon as the car moves.
            self.rate += (error - self.error - dt * self.rate) / (.08 + dt)
            self.i = min(6.0, max(0.0, headroom - p),
                         self.i + cfg['align_ki'] * error * dt)
        self.error, self.stamp = error, stamp
        d = cfg['align_kd'] * self.rate
        pwm = 20 + min(headroom, max(0, round(p + self.i + d)))
        self.report = dict(align_p=round(p, 3), align_i=round(self.i, 3),
                           align_d=round(d, 3), align_pwm=pwm)
        return turn(self.direction * pwm)


class _SplitTracker:
    """Minimal split state kept for pick_test.py telemetry compatibility."""
    def __init__(self):
        self.steps = 0
        self.wedge_used = False
        self.clear_votes()
        self.phase = None      # None | 'FORK_ADV' | 'FORK_SWEEP' | 'FORK_BACK' | 'V_ALIGN' | 'V_PUSH' | 'V_BACK'
        self.side = 'right'
        self.start_yaw = 0.0
        self.contact_at = None
        self.max_bot = 0
        self.missing = None

    def clear_votes(self):
        self.clear_target = self.clear_stamp = None
        self.vote_kind = None
        self.clear_hits = 0

    def confirm_target(self, f, fork):
        x, y = (f.get('cx'), f.get('bottom')) if fork else (f.get('direct_x'), f.get('direct_y'))
        # The adjacent orange may flicker, changing the preferred side. Confirm
        # the pair's position, then choose the free side at contact.
        kind = 'fork' if fork else 'direct'
        if x is None or y is None:
            self.clear_votes()
            return 0
        if (self.clear_target is None or kind != self.vote_kind or f['stamp'] - self.clear_stamp > MAX_AGE
                or abs(x - self.clear_target[0]) > DIRECT_TOL_PX
                or abs(y - self.clear_target[1]) > DIRECT_TOL_PX):
            self.clear_hits = 0
        if not self.clear_hits or fork:
            self.clear_target = (x, y)
        self.vote_kind = kind
        self.clear_stamp = f['stamp']
        self.clear_hits += 1
        return self.clear_hits

    def reset_phase(self):
        self.clear_votes()
        self.phase = None
        self.contact_at = None
        self.max_bot = 0
        self.missing = None


class _GateWatch:
    """Gravity is meaningful while stationary, except during a gate impact."""
    def __init__(self, reference, start, last_motion=None):
        self.reference = reference
        self.last = start
        self.gravity_from = start if last_motion is None else max(start, last_motion + .30)
        self.gyro_stamp = None
        self.xy = [0., 0.]
        self.pending = None
        self.shock = self.gravity_from > start
        self.degrees = 0.

    def pose_gyro(self, now, imu):
        # Pose changes have no stationary ARM window. Use the short relative
        # rotation during the stroke to distinguish lifting from deceleration.
        stamp, rates = imu.get('gyro_stamp'), imu.get('gyro_xyz')
        if (isinstance(stamp, (float, int)) and 0 <= now-stamp <= .20
                and isinstance(rates, (list, tuple)) and len(rates) == 3):
            if self.gyro_stamp is not None:
                dt = stamp-self.gyro_stamp
                if 0 < dt <= .20:
                    for i in (0, 1):
                        self.xy[i] += rates[i]*dt
            self.gyro_stamp = stamp
        return math.hypot(*self.xy)

    def jammed(self, now, imu, gyro_deg=0.):
        limit = GATE['jam_tilt_deg']
        if gyro_deg >= limit:
            self.degrees = gyro_deg
            return True
        stamp = imu.get('accel_stamp')
        v = imu.get('accel_xyz')
        if (not self.reference or not isinstance(stamp, (float, int))
                or stamp < self.gravity_from or stamp <= self.last or not 0 <= now-stamp <= .30
                or not isinstance(v, (list, tuple)) or len(v) != 3):
            return False
        prev, self.last = self.last, stamp
        ratio = math.hypot(*v)/math.hypot(*self.reference)
        if not .88 <= ratio <= 1.12:
            self.shock = True
            self.pending = None
            self.degrees = gyro_deg
            return False
        self.degrees = angle(self.reference, v)
        # After an impact, require fresh, consistent gravity samples. Repeated
        # control ticks with the same accelerometer packet never add votes.
        # A changing pose can briefly show 3.6 degrees from braking alone.
        if not self.shock and (self.degrees >= 5. or (self.degrees >= 3. and gyro_deg >= .7)):
            return True
        if (self.pending is not None and stamp-prev <= .30
                and self.degrees >= limit-.3 and angle(self.pending, v) <= self.degrees + .5):
            return True
        self.pending = v if self.degrees >= limit else None
        if self.pending is None:
            self.shock = False
        return False


class Trial:
    poses = {
        'POSE_FAR':   (('gate', FLAT), ('gimbal', 50),   'FIND'),
        'POSE_NEAR':  (('gate', OPEN), ('gimbal', DOWN), 'TAKE'),
        'POSE_PEEL':  (('gate', OPEN), ('gimbal', DOWN), 'PEEL'),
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
        self.result = self.tilt = None
        self.note = ''
        self.motor = STOP
        self.scan = 1
        self.retries = self.pulses = 0
        self.unjam_streak = 0
        self.level = self.watch = None
        self.last_motion = None
        self.gate_flat = False
        self.reset_next = 'TAKE'
        self.wing_side = self.peel_side = None
        self.wing_hits = self.peel_tries = 0
        self.wing_time = -1.
        self.black_stamp = None
        self.gate_report = {}
        self.sweep_started = 0.0
        self.bar_clear_only = False
        self.stagger_sweep = False
        self.brake_px = 0.
        self.find_back_used = False
        self.last = -1.0
        self.split = _SplitTracker()
        self.wedge_cooldown_until = 0.0
        self.take_moved = False
        self.take_start_y = None
        self.view_misses = 0
        self.probe_yaw = None
        self.danger_since = None
        self.lost_since = None
        self.good = 0
        self.tracking = False
        self.aligning = False
        self.align_pid = _AlignPID(self.cfg)
        self.closing = False
        self.back_next = 'TAKE'
        self._enter('POSE_FAR', now, 'START')

    @property
    def mode(self):
        return {
            'FIND': 'FAR',
            'TAKE': 'NEAR',
            'ARM': 'NEAR',
            'PEEL': 'NEAR',
            'PEEL_SWEEP': 'NEAR',
            'WEDGE': 'WEDGE',
            'CHECK': 'CHECK',
        }.get(self.state, 'WAIT')

    def _pose_cmd(self, state):
        if state in self.poses:
            (_, gate_deg), (_, gimbal_deg), _ = self.poses[state]
            return ('servos', gate_deg, gimbal_deg)
        role, angle, _ = self.servos[state]
        return ('servo', role, angle)

    def _enter(self, state, now, note=None):
        if note is not None:
            self.note = note
        if state in ('POSE_FAR', 'POSE_WEDGE'):
            self.watch = None if self.gate_flat else _GateWatch(self.level, now, self.last_motion)
        elif state == 'CLOSE':
            self.watch = _GateWatch(self.tilt.gravity, now)
        elif state not in ('FIND', 'WEDGE', 'CHECK'):
            self.watch = None
        if state == 'FIND':
            self.unjam_streak = 0
            self.peel_tries = 0
            if not self.watch:
                self.wing_side, self.wing_hits = None, 0
            if self.split.wedge_used:
                self.wedge_cooldown_until = max(self.wedge_cooldown_until, now + 3.0)
            self.split = _SplitTracker()
            if now < self.wedge_cooldown_until:
                self.split.wedge_used = True
        if state == 'POSE_WEDGE':
            self.split.reset_phase()
        if state == 'TAKE':
            self.peel_side = None
            self.take_moved = False
            self.take_start_y = None
            self.wing_side, self.wing_hits = None, 0
        if state == 'PEEL':
            self.split.reset_phase()
            self.peel_tries += 1
        self.state = state
        self.black_stamp = None
        self.entered = now
        self.motor = STOP
        self.until = now
        self.after = now + (0.04 if state in ('TAKE', 'FIND', 'WEDGE', 'CHECK', 'PEEL') else 0.0)
        self.good = 0
        self.tracking = self.aligning = False
        self.danger_since = self.lost_since = None
        if state in self.poses or state in self.servos:
            return self._pose_cmd(state)
        return STOP

    def _pulse(self, now, motor, dur, note):
        if self.state == 'TAKE' and motor != STOP:
            self.take_moved = True
        if note == 'V_WEDGE_PUSH' or self.split.phase == 'FORK_SWEEP':
            self.view_misses = 0
        self.motor = motor
        self.until = now + dur
        self.note = note
        self.pulses += 1
        return motor

    def _rest(self, now):
        self.motor = STOP
        self.tracking = self.aligning = False
        self.after = now + self.cfg['settle_s']
        return STOP

    def _back(self, now, dur, note, next_state='TAKE', pwm=-26):
        self.split.reset_phase()
        self.back_next = next_state
        self.state = 'BACK'
        self.entered = now
        self.tracking = self.aligning = False
        return self._pulse(now, drive(pwm), dur, note)

    def _finish(self, result):
        self.result = result
        self.state = 'DONE'
        self.motor = STOP
        return STOP

    def _empty_view(self, now, note):
        # A brief drive command is not proof of progress (no wheel encoders).
        # Two failed inspections require a different view before another pose change.
        self.view_misses += 1
        return self._enter('POSE_FAR', now, note)

    def _drive_straight(self, dx, pwm, k=0.14):
        trim = max(-4, min(4, round(dx * k)))
        return ('drive', min(32, max(20, pwm + trim)), min(32, max(20, pwm - trim)))

    def _start_align(self, now, dx, stamp, duration, note):
        self.aligning = True
        return self._pulse(now, self.align_pid.start(dx, stamp), duration, note)

    def _coasting(self, now, dx, stamp):
        # Positive yaw moves the target right. Only predict when closing the error.
        if self.yaw_rate * dx >= 0 or not self.cfg['align_coast_s']:
            return False
        horizon = min(.08, now - stamp) + self.cfg['align_coast_s']
        self.brake_px = min(80., abs(self.yaw_rate) * horizon * self.cfg['align_px_deg'])
        return abs(dx) <= self.brake_px

    def _align(self, now, dx, stamp, fresh, tolerance):
        if now >= self.until or abs(dx) <= tolerance or dx * self.align_pid.direction > 0:
            return self._rest(now)
        if self._coasting(now, dx, stamp):
            self.note = 'ALIGN_BRAKE'
            return self._rest(now)
        if fresh:
            self.motor = self.align_pid.update(dx, stamp)
        return self.motor

    def _step_wedge(self, now, f, fresh):
        cfg = self.cfg
        sp = self.split
        far = self.state == 'FIND'

        # Captured cleanly just by lowering the gate -> go straight to CHECK!
        if f.get('reason') == 'WEDGE_CAPTURED':
            sp.reset_phase()
            return self._enter('CHECK', now, 'WEDGE_CAPTURED')

        if f.get('veto') == 'OBSTACLE_danger':
            sp.reset_phase()
            return self._back(now, 0.48, 'WEDGE_DANGER', 'POSE_FAR')

        # Active wedge phase
        if sp.phase == 'V_ALIGN':
            if f.get('direct_x') is not None:
                sp.reset_phase()
                self.note = 'V_SETTLE'
                return self._rest(now)
            dx = f.get('dx') if f.get('layout') == 'V' else None
            if dx is not None and self._coasting(now, dx, f['stamp']):
                sp.reset_phase()
                self.note = 'V_BRAKE'
                return self._rest(now)
            if dx is None or now >= self.until or abs(dx) <= cfg['seam_px'] or (dx * self.align_pid.direction) > 0:
                if dx is not None and abs(dx) <= cfg['seam_px'] + 16:
                    sp.phase = 'V_PUSH'
                    sp.contact_at = None
                    sp.max_bot = 0
                    sp.steps += 1
                    return self._pulse(now, drive(max(28, cfg['split_pwm'])), 1.15, 'V_WEDGE_PUSH')
                sp.reset_phase()
                return self._rest(now)
            if fresh:
                self.motor = self.align_pid.update(dx, f['stamp'])
            return self.motor

        if sp.phase == 'V_PUSH':
            bot = f.get('bottom') or 0
            if bot > sp.max_bot:
                sp.max_bot = bot
            # The tip appears about 110 rows lower at H2=50 than at H2=0.
            contact = 350 if far else APEX_Y - 6
            if sp.contact_at is None and (bot >= contact or (bot == 0 and sp.max_bot >= contact-30)):
                sp.contact_at = now
            if far and sp.contact_at is None and not bot:
                if sp.missing is None:
                    sp.missing = now
                if now-sp.missing > MAX_AGE:
                    sp.reset_phase()
                    self.note = 'FAR_RELOOK'
                    return self._rest(now)
            elif far:
                sp.missing = None
            done_push = sp.contact_at is not None and (now - sp.contact_at) >= max(cfg['wedge_s'], 0.35)
            if done_push or f.get('layout') == 'APART' or now >= self.until:
                sp.phase = 'V_BACK'
                return self._pulse(now, drive(-26), cfg['wedge_back_s'], 'V_WEDGE_BACK')
            if fresh:
                dx = f.get('dx') if f.get('layout') == 'V' else None
                self.motor = self._drive_straight(dx if (dx is not None and abs(dx) < 80) else 0.0, cfg['split_pwm'], k=0.06)
            return self.motor

        if sp.phase == 'V_BACK':
            if now >= self.until:
                sp.reset_phase()
                self.note = 'V_SETTLE'
                return self._rest(now)
            return self.motor

        # Only settled, distinct frames of the same pickup or fork plan may open.
        if not fresh or f['stamp'] < self.after:
            return STOP
        fork = f.get('reason') == 'STAGGER_FORK' and f.get('layout') == 'FORK'
        hits = sp.confirm_target(f, fork)
        if hits >= DIRECT_FRAMES:
            sp.wedge_used = True
            self.wedge_cooldown_until = now + 3.0
            if fork:
                # The wedge budget must not preclude the first fork stroke.
                sp.steps = 0
                sp.clear_votes()
                return self._enter('V_OPEN', now, 'V_FORK_OPEN')
            return self._enter('V_OPEN', now, 'V_CLEAR_OPEN')
        if hits:
            # One or two intermittent hits must not restart the search timer forever.
            self.note = ('V_FORK_' if fork else 'V_CLEAR_') + f'{hits}/{DIRECT_FRAMES}'
            if sp.missing is None:
                sp.missing = now
            if now - sp.missing > .70:
                return self._empty_view(now, 'V_RESCAN')
            return STOP
        if sp.steps >= cfg['split_steps']:
            return self._enter('POSE_FAR', now, 'V_LIMIT_RESCAN')
        dx = f.get('dx') if f.get('layout') == 'V' else None
        if dx is None:
            self.note = 'FIND_SEAM'
            if sp.missing is None:
                sp.missing = now
            if now - sp.missing > 0.55:
                return self._empty_view(now, 'V_RESCAN')
            return STOP
        sp.missing = None
        if abs(dx) > cfg['seam_px']:
            sp.phase = 'V_ALIGN'
            return self._pulse(now, self.align_pid.start(dx, f['stamp']), 1.0, 'V_ALIGN')
        sp.phase = 'V_PUSH'
        sp.contact_at = None
        sp.max_bot = 0
        sp.steps += 1
        return self._pulse(now, drive(max(28, cfg['split_pwm'])), 1.15, 'V_WEDGE_PUSH')

    def _step_fork(self, now, yaw, f, fresh):
        cfg = self.cfg
        sp = self.split
        if sp.phase == 'FORK_ADV':
            bot = f.get('bottom') or 0
            if f.get('pocket') == 'MULTIPLE':
                return self._back(now, 0.52, 'FORK_UNJAM_BACK', 'TAKE')
            if f.get('pocket') in ('SINGLE', 'ENTERING'):
                sp.reset_phase()
                return self._rest(now)
            if now >= self.until or bot >= FORK_Y:
                if bot < 245:
                    # Still too far from forks after short advance -> abort instead of swinging in thin air!
                    sp.reset_phase()
                    return self._rest(now)
                sign = -1 if sp.side == 'left' else 1
                sp.phase = 'FORK_SWEEP'
                sp.start_yaw = yaw
                self.sweep_started = now
                self.bar_clear_only = False
                self.stagger_sweep = False
                sp.steps += 1
                return self._pulse(now, turn(sign * max(27, cfg['turn_pwm'])), min(cfg['fork_s'], 0.40), 'FORK_' + sp.side.upper())
            return self.motor
        if sp.phase == 'FORK_SWEEP':
            swept_s = now - self.sweep_started
            if not self.bar_clear_only and not self.stagger_sweep and swept_s >= 0.28 and f.get('pocket') == 'SINGLE':
                sp.reset_phase()
                return self._rest(now)
            if now >= self.until or abs(yaw - sp.start_yaw) >= cfg['fork_deg']:
                if self.bar_clear_only:
                    self.bar_clear_only = False
                    sp.reset_phase()
                    return self._rest(now)
                sp.phase = 'FORK_BACK'
                if self.stagger_sweep:
                    # A cropped pair can look like a single during the turn (201015).
                    return self._pulse(now, drive(-25), .22, 'STAGGER_BACK')
                return self._pulse(now, drive(-25), 0.46, 'FORK_BACK')
            return self.motor
        if sp.phase == 'FORK_BACK':
            if now >= self.until or (not self.stagger_sweep and f.get('pocket') == 'SINGLE'):
                sp.reset_phase()
                if self.stagger_sweep:
                    self.stagger_sweep = False
                    sp.phase = 'FORK_RECHECK'
                    self.note = 'STAGGER_RECHECK'
                return self._rest(now)
            return self.motor
        if sp.phase == 'FORK_RECHECK':
            if not fresh or f['stamp'] < self.after:
                return STOP
            sp.reset_phase()
        return None

    def _observe_wings(self, f):
        sides = [s for s in ('left', 'right') if (f.get('wing_'+s) or [0]*4)[3] >= 275]
        if len(sides) != 1 or f.get('wing_danger'):
            self.wing_hits = 0
            return
        if sides[0] != self.wing_side or f['stamp']-self.wing_time > MAX_AGE:
            self.wing_hits = 0
        self.wing_side, self.wing_time = sides[0], f['stamp']
        self.wing_hits += 1

    def _step_peel(self, now, yaw, f, fresh):
        # Use the outside of the fork on the obstructed side. Unlike a
        # staggered pair inside the mouth, the right fork must sweep RIGHT.
        side = self.peel_side
        if f.get('wing_danger') or f.get('veto') == 'OBSTACLE_danger':
            return self._enter('TAKE', now, 'PEEL_VETO')
        if self.state == 'PEEL_SWEEP':
            if (now >= self.until or abs(yaw-self.sweep_yaw) >= self.sweep_deg
                    or self.motor == STOP):
                self.peel_side = None
                self._enter('TAKE', now, 'PEEL_RELOOK')
                return self._rest(now)
            return self.motor
        wing = f.get('wing_'+side)
        if now-self.entered > 1.1 or (not wing and now-self.entered > .35):
            self.peel_side = None
            return self._enter('TAKE', now, 'PEEL_RELOOK')
        if not wing or f['stamp'] < self.after:
            self.motor = STOP
            self.good = 0
            return STOP
        if not fresh:
            return self.motor
        self.good += 1
        if self.good < 2:
            return STOP
        x, _, r, bottom = wing
        # Reacquire after retreat. Approach only while the wing is visible.
        if bottom < 265 and f.get('pocket') not in ('SINGLE', 'MULTIPLE'):
            self.note = 'PEEL_APPROACH_' + side.upper()
            aim = 305 + (205 if side == 'right' else -205)*bottom/285
            self.motor = self._drive_straight((x+r)*.5-aim, self.cfg['forward_pwm'], k=.07)
            return self.motor
        if bottom < 245 or f.get('pocket') == 'MULTIPLE':
            self.peel_side = None
            return self._enter('TAKE', now, 'PEEL_RELOOK')
        self.sweep_yaw = yaw
        self.sweep_deg = min(self.cfg['fork_deg'], 18 if self.peel_tries == 1 else 24)
        self._enter('PEEL_SWEEP', now)
        sign = -1 if side == 'right' else 1
        return self._pulse(now, turn(sign*max(28,self.cfg['turn_pwm'])),
                           min(.38, self.cfg['fork_s']), 'PEEL_OUT_'+side.upper())

    def step(self, now, yaw, f, imu, done):
        cfg = self.cfg
        if self.motor != STOP:
            self.last_motion = now
        self.yaw_rate = (imu or {}).get('yaw_rate', 0.)
        self.brake_px = 0.
        if self.result:
            return STOP
        if now >= self.deadline and self.state not in ('CLOSE', 'CHECK'):
            return self._finish('TIME_LIMIT')

        # 2. Monitor every lowering, including returning to FAR after losing a block.
        imu = imu or {}
        if self.level is None and self.state in self.poses:
            v = imu.get('accel_xyz')
            if isinstance(v, (tuple, list)) and len(v) == 3 and .90 <= math.hypot(*v) <= 1.10:
                self.level = v
                if self.watch:
                    self.watch.reference = v
        self.gate_report = {}
        err = None
        if self.tilt is not None:
            # Tilt supplies calibrated gyro integration. GateWatch validates gravity separately.
            err = self.tilt.read(now, imu, arm=self.state == 'ARM', moving=self.state != 'ARM')
        if self.watch and self.state in ('FIND', 'WEDGE') and (
                self.motor != STOP or now-self.entered > GATE['close_watch_s']):
            self.watch = None
        jammed = False
        if self.watch:
            gyro = self.tilt.degrees if self.tilt else self.watch.pose_gyro(now, imu)
            jammed = self.watch.jammed(now, imu, gyro)
            self.gate_report = dict(tilt_deg=max(gyro, self.watch.degrees), gyro_tilt_deg=gyro,
                                    gate_shock=self.watch.shock, gate_watch=self.state,
                                    gate_braking=now < self.watch.gravity_from)
        if err or jammed:
            far = self.state in ('POSE_FAR', 'FIND')
            self.reset_next = 'POSE_FAR' if far else (
                'POSE_NEAR' if self.state in ('POSE_WEDGE', 'WEDGE') else 'TAKE')
            if jammed and self.wing_side and now-self.wing_time <= 1.8:
                self.peel_side = self.wing_side
                self.reset_next = 'POSE_PEEL' if self.reset_next != 'TAKE' else 'PEEL'
            self.tilt = None
            self.closing = False
            self.retries += 1
            return self._enter('RESET_OPEN', now, 'JAM_' + (err or 'TILT'))
        if self.watch and self.state in ('FIND', 'WEDGE') and self.watch.pending is not None:
            return STOP

        # 3. Servo / Pose transitions (done is Driver.servo_done(role, angle) callable!)
        if self.state in self.poses:
            (r1, a1), (r2, a2), nxt = self.poses[self.state]
            if done(r1, a1) and done(r2, a2):
                self.gate_flat = a1 == FLAT
                return self._enter(nxt, now)
            return self._pose_cmd(self.state)
        if self.state in self.servos:
            role, angle, nxt = self.servos[self.state]
            if done(role, angle):
                self.gate_flat = angle == FLAT
                if self.state == 'RESET_OPEN':
                    nxt, self.reset_next = self.reset_next, 'TAKE'
                    return self._back(now, 0.52, 'JAM_BACK', nxt)
                if self.state == 'CLOSE':
                    self.closing = False
                return self._enter(nxt, now)
            return self._pose_cmd(self.state)

        # 4. Timed retreat / avoid maneuvers
        if self.state in ('BACK', 'AVOID'):
            if now >= self.until:
                nxt = self.back_next
                if nxt == 'POSE_FAR':
                    return self._enter('POSE_FAR', now, 'RESCAN')
                return self._enter(nxt, now, 'REACQUIRE')
            return self.motor

        # 5. Camera freshness & mode match check
        stamp = f.get('stamp', -1.0)
        fresh = stamp > self.last
        if fresh:
            self.last = stamp
        if not (0 <= now - stamp <= MAX_AGE) or f.get('mode') != self.mode:
            self.split.clear_votes()
            self.black_stamp = None
            if self.state == 'PEEL':
                self.good = 0
            if self.split.phase == 'V_ALIGN' or self.state == 'FIND':
                self.split.reset_phase()
            self.note = 'WAIT_CAMERA'
            return self._rest(now)

        age = now - self.entered
        if f.get('black_contact'):
            # Stop on the first sighting. Never count a repeated camera packet.
            self.good = 0
            self.note = 'BLACK_VERIFY'
            self.split.reset_phase()
            self.motor = STOP
            self.tracking = self.aligning = False
            if not fresh:
                return STOP
            previous, self.black_stamp = self.black_stamp, stamp
            if previous is None or stamp-previous > MAX_AGE:
                return STOP
            self.tilt = self.watch = self.peel_side = None
            self.retries += 1
            self.view_misses = 2
            if self.state in ('CHECK', 'WEDGE'):
                self.reset_next = 'POSE_FAR'
                return self._enter('RESET_OPEN', now, 'BLACK_RELEASE')
            return self._back(now, .42, 'BLACK_RELEASE', 'POSE_FAR')
        self.black_stamp = None
        if self.state in ('PEEL', 'PEEL_SWEEP'):
            return self._step_peel(now, yaw, f, fresh)
        if self.state in ('TAKE', 'ARM') and fresh and stamp >= self.after:
            self._observe_wings(f)

        # 6. CHECK (gate FLAT=120°, verify clean single green inside Zone A)
        if self.state == 'CHECK':
            self.note = 'CHECK_LOAD'
            if fresh and stamp >= self.after:
                self.good = self.good + 1 if f.get('inside') else 0
                settled = not self.watch or (not self.watch.shock and self.watch.pending is None)
                if self.good >= 3 and age >= GATE['close_watch_s'] and settled:
                    self.tilt = None
                    return self._finish('CLOSED_SINGLE')
            if age > 1.3:
                self.tilt = None
                if f.get('error') in ('EMPTY', 'FOREIGN', 'AREA_HIGH'):
                    self.retries += 1
                    return self._enter('RESET_OPEN', now, 'RETRY_' + f['error'])
                return self._finish('CLOSED_UNVERIFIED')
            return STOP

        # 7. ARM (brief IMU baseline before closing gate)
        if self.state == 'ARM':
            gpx = f.get('green_px') or 0
            # HSV may bridge a dropout, but cannot overrule a visible cube
            # still entering the pocket or an explicit obstruction.
            still_held = (f.get('pocket') == 'SINGLE'
                          or (f.get('pocket') in (None, 'EMPTY') and gpx >= 8500
                              and (f.get('foreign_px') or 0) < 140))
            if (not still_held or f.get('layout') == 'FORK'
                    or f.get('veto') == 'OBSTACLE_danger' or age > 2.0):
                self.tilt = None
                return self._enter('TAKE', now, 'REARM')
            if fresh and self.tilt.ready():
                self.closing = True
                return self._enter('CLOSE', now, 'CLOSE_SINGLE')
            return STOP

        # 8. WEDGE (keep gate flat until a direct pickup is confirmed)
        if self.state == 'WEDGE':
            return self._step_wedge(now, f, fresh)

        # 9. Active Fork stroke in TAKE
        if self.state == 'TAKE' and self.split.phase is not None:
            if f.get('veto') == 'OBSTACLE_danger':
                self.split.reset_phase()
                return self._rest(now)
            cmd = self._step_fork(now, yaw, f, fresh)
            if cmd is not None:
                return cmd

        # 10. Corridor Danger Guard (works in BOTH FIND and TAKE; NEVER freezes forever!)
        if f.get('veto') == 'OBSTACLE_danger':
            self.split.reset_phase()
            self.probe_yaw = None
            self.tracking = self.aligning = False
            self.note = 'OBSTACLE_danger'
            if self.danger_since is None:
                self.danger_since = now
            if now - self.danger_since > 0.45:
                self.danger_since = None
                d_side = f.get('fork') or 'right'
                if self.state == 'TAKE':
                    return self._back(now, 0.48, 'AVOID_DANGER_BACK', 'POSE_FAR')
                # In FIND: turn away from the corridor danger side
                sign = 1 if d_side == 'right' else -1
                self.back_next = 'FIND'
                self.state = 'AVOID'
                self.entered = now
                return self._pulse(now, turn(sign * 24), 0.48, 'AVOID_DANGER_TURN')
            return STOP
        self.danger_since = None

        # 11. TAKE (Zone A + Zone B rules, gate OPEN=210°)
        if self.state == 'TAKE':
            pocket = f.get('pocket')
            depth = bool(f.get('depth_source'))
            if not depth:
                self.split.clear_votes()
            elif fresh and stamp >= self.after:
                self.split.confirm_target(f, True)

            # Clear the gate sweep once before lowering on a pair already between the forks.
            if pocket == 'MULTIPLE':
                self.retries += 1
                self.unjam_streak += 1
                if (f.get('reason') == 'MERGED_GREEN' or f.get('green_overflow')):
                    return self._back(now, .52, 'CLEAR_FOR_WEDGE', 'POSE_WEDGE')
                nxt = 'POSE_FAR' if self.unjam_streak >= 2 else 'TAKE'
                return self._back(now, 0.52, 'ZONE_A_UNJAM', nxt)
            self.unjam_streak = 0
            self.find_back_used = False

            # HARD RULE 2: Clean single green foot-point inside Zone A -> ARM & CLOSE!
            if pocket == 'SINGLE':
                self.view_misses = 0
                self.motor = STOP
                self.tracking = self.aligning = False
                if f.get('ready'):
                    self.tilt = Tilt(now, rolling=True)
                    return self._enter('ARM', now, 'SINGLE_READY')
                self.note = 'HOLD_SINGLE'
                return STOP

            # HARD RULE 3: Clean green already entering Zone A -> drive straight in!
            if pocket == 'ENTERING':
                self.aligning = False
                self.view_misses = 0
                self.lost_since = None
                dx = f.get('dx') or 0.0
                if not self.tracking:
                    self.tracking = True
                    return self._pulse(now, self._drive_straight(dx, cfg['forward_pwm']), 2.5, 'SCOOP_ENTER')
                if now >= self.until:
                    self.tracking = False
                    return self._rest(now)
                if fresh:
                    self.motor = self._drive_straight(dx, cfg['forward_pwm'])
                return self.motor

            # Zone A is EMPTY -> check Zone B/C target
            x, b = f.get('cx'), f.get('bottom')
            if x is None or b is None:
                if self.wing_hits >= 3 and self.peel_tries < 2 and f.get('reason') == 'NEAR_NO_GREEN':
                    self.peel_side = self.wing_side
                    return self._enter('PEEL', now, 'PEEL_AT_FORK')
                if self.lost_since is None:
                    self.lost_since = now
                lost = now - self.lost_since
                if lost > .70 or (age > 1.5 and lost > .15):
                    return self._empty_view(now, 'NEAR_LOST_FAR')
                self.note = 'NEAR_WAIT'
                # Restart the settling interval only when actually braking.
                # Moving it forward on every empty frame starves the wing votes.
                return self._rest(now) if self.motor != STOP else STOP
            self.lost_since = None
            if self.take_start_y is None:
                self.take_start_y = b
            elif self.take_moved and b >= self.take_start_y + 35:
                self.view_misses = 0
                self.take_start_y = b
                self.entered = now

            # Active tracking/aligning in TAKE
            dx = f.get('dx') or 0.0
            layout = f.get('layout')
            if (layout == 'V' and f.get('pile_source')
                    and self.split.steps < cfg['split_steps'] and now >= self.wedge_cooldown_until):
                # Align the closed tip in WEDGE. Do not advance open forks into a merged pile.
                if not fresh or stamp < self.after:
                    return STOP
                return self._enter('POSE_WEDGE', now, 'HSV_SWITCH_WEDGE')

            # Crowded cluster in Zone B (or STAGGER_FORK / BAR_CLEAR right at mouth) -> split cleanly!
            is_bar = f.get('reason') == 'BAR_CLEAR'
            is_stagger = f.get('reason') == 'STAGGER_FORK'
            tol_ok = is_bar or abs(dx) <= (95 if is_stagger else cfg['near_tol_px'])
            min_b = 190 if layout == 'V' else 265
            if depth and b >= min_b and self.split.clear_hits < 2 and not self.aligning:
                self.tracking = False
                self.motor = STOP
                self.note = 'FORK_CONFIRM'
                return STOP
            if (layout in ('V', 'FORK') and (not self.tracking or is_stagger) and not self.aligning
                    and tol_ok and b >= min_b):
                if self.split.steps >= cfg['split_steps']:
                    return self._back(now, 0.50, 'SPLIT_LIMIT_BACK', 'POSE_FAR')
                can_wedge = (not self.split.wedge_used) or (now >= self.wedge_cooldown_until)
                if layout == 'V' and can_wedge and b < 340:
                    return self._enter('POSE_WEDGE', now, 'SWITCH_WEDGE')
                # Single-arm FORK sweep with gate staying OPEN
                self.split.side = f.get('fork') or ('left' if x < 300 else 'right')
                if not is_stagger and not is_bar and b < FORK_Y - 10:
                    self.split.phase = 'FORK_ADV'
                    return self._pulse(now, drive(cfg['split_pwm']), 0.32, 'FORK_ADVANCE')
                sign = -1 if self.split.side == 'left' else 1
                self.split.phase = 'FORK_SWEEP'
                self.tracking = False
                self.stagger_sweep = is_stagger
                self.split.clear_votes()
                self.split.start_yaw = yaw
                self.sweep_started = now
                self.bar_clear_only = is_bar
                self.split.steps += 1
                pwm = max(28, cfg['turn_pwm']) if (is_stagger or is_bar) else max(27, cfg['turn_pwm'])
                dur = 0.28 if is_bar else (0.38 if is_stagger else min(cfg['fork_s'], 0.40))
                tag = 'BAR_CLEAR_' if is_bar else ('STAGGER_' if is_stagger else 'FORK_')
                return self._pulse(now, turn(sign * pwm), dur, tag + self.split.side.upper())

            if self.aligning:
                return self._align(now, dx, stamp, fresh, cfg['near_tol_px'] * .6)

            if self.tracking:
                if now >= self.until or abs(dx) > 120 or (layout == 'V' and b >= 190) or (layout == 'FORK' and b >= 265):
                    return self._rest(now)
                if fresh:
                    self.motor = self._drive_straight(dx, cfg['forward_pwm'])
                return self.motor

            if not fresh or stamp < self.after:
                return STOP

            if abs(dx) > cfg['near_tol_px']:
                return self._start_align(now, dx, stamp, 1.2, 'NEAR_ALIGN')

            self.tracking = True
            return self._pulse(now, self._drive_straight(dx, cfg['forward_pwm']), 2.5, 'FOLLOW_GREEN')

        # 12. FIND (H2=50°, locate green & approach to switch_y)
        x, b = f.get('cx'), f.get('bottom')
        if self.split.phase in ('V_PUSH', 'V_BACK'):
            return self._step_wedge(now, f, fresh)
        if (f.get('direct_x') is None or b is None or b < cfg['switch_y']
                or abs(f.get('dx') or 0) > cfg['far_tol_px']):
            self.split.clear_votes()
        if self.probe_yaw is not None:
            if self.motor == STOP or now >= self.until or abs(yaw - self.probe_yaw) >= 8.0:
                self.probe_yaw = None
                return self._rest(now)
            return self.motor
        if self.view_misses >= 2:
            if not fresh or stamp < self.after:
                return STOP
            self.view_misses = 0
            self.probe_yaw = yaw
            dx = f.get('dx') or 0
            direction = (-1 if dx > 0 else 1) if abs(dx) > cfg['far_tol_px'] else self.scan
            self.scan = -direction
            return self._pulse(now, turn(direction * cfg['turn_pwm']), min(.16, cfg['turn_s']), 'CHANGE_VIEW')
        if x is None or b is None:
            if self.aligning:
                return self._rest(now)
            if self.motor != STOP:
                if now >= self.until:
                    return self._rest(now)
                return self.motor
            if not fresh or stamp < self.after:
                return STOP
            self.good += 1
            if self.good >= 3:
                self.good = 0
                dyaw = yaw - self.origin
                if abs(dyaw) > 15.0:
                    self.scan = -1 if dyaw > 0 else 1
                return self._pulse(now, turn(self.scan * max(26, cfg['turn_pwm'])), 0.38, 'SCAN')
            return STOP

        self.good = 0
        dx = f.get('dx') or 0.0

        # Keep searching and separating at 50 degrees, even after a missed pickup.
        if b < 380:
            self.find_back_used = False
        use_wedge = f.get('layout') == 'V'
        if b >= 435 and not use_wedge:
            if not self.find_back_used:
                self.find_back_used = True
                return self._back(now, 0.42, 'FIND_UNJAM_BACK', 'FIND')

        if self.aligning:
            return self._align(now, dx, stamp, fresh, cfg['far_tol_px'] * .65)

        if self.tracking:
            if now >= self.until or b >= cfg['switch_y'] or abs(dx) > 110:
                return self._rest(now)
            if fresh:
                self.motor = self._drive_straight(dx, cfg['forward_pwm'])
            return self.motor

        if self.motor != STOP:
            return self._rest(now)

        if not fresh or stamp < self.after:
            return STOP

        if abs(dx) > cfg['far_tol_px']:
            return self._start_align(now, dx, stamp, 1.4, 'FAR_ALIGN')

        if b >= cfg['switch_y']:
            if use_wedge:
                if self.split.steps >= cfg['split_steps']:
                    self.split.steps = 0
                    self.view_misses = 2
                    return self._rest(now)
                self.split.reset_phase()
                self.split.phase = 'V_PUSH'
                self.split.steps += 1
                self.split.max_bot = b
                return self._pulse(now, drive(max(28, cfg['split_pwm'])), 1.15, 'V_WEDGE_PUSH')
            hits = self.split.confirm_target(f, False)
            if hits < DIRECT_FRAMES:
                self.note = f'FAR_CLEAR_{hits}/{DIRECT_FRAMES}'
                return STOP
            self.split.reset_phase()
            return self._enter('POSE_NEAR', now, 'SWITCH_NEAR')

        self.tracking = True
        return self._pulse(now, self._drive_straight(dx, cfg['forward_pwm']), 2.8, 'APPROACH')
