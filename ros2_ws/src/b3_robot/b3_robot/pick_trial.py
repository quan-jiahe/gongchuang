"""Clean 4-state, 3-zone foot-point pickup state machine with simultaneous dual-servo poses and zero kowtowing."""
from .race import STOP, drive, turn
from .poses import FLAT, OPEN, DOWN
from .pocket_check import Tilt, gate_profile
from .separation import PARAMS

LIMITS = {  # initial, min, max (kept compatible with pick-settings.json)
    **PARAMS,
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


class _SplitTracker:
    """Minimal split state kept for pick_test.py telemetry compatibility."""
    def __init__(self):
        self.steps = 0
        self.wedge_used = False
        self.wedge_pushes = 0
        self.phase = None      # None | 'FORK_ADV' | 'FORK_SWEEP' | 'FORK_BACK' | 'V_ALIGN' | 'V_PUSH' | 'V_BACK'
        self.side = 'right'
        self.phase_dir = 0
        self.start_yaw = 0.0
        self.contact_at = None
        self.max_bot = 0
        self.missing = None

    def reset_phase(self):
        self.phase = None
        self.phase_dir = 0
        self.contact_at = None
        self.max_bot = 0
        self.missing = None


class Trial:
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
        self.result = self.tilt = None
        self.note = ''
        self.motor = STOP
        self.scan = 1
        self.retries = self.pulses = 0
        self.unjam_streak = 0
        self.jam_hits = 0
        self.sweep_started = 0.0
        self.bar_clear_only = False
        self.find_back_used = False
        self.last = -1.0
        self.split = _SplitTracker()
        self.wedge_cooldown_until = 0.0
        self.danger_since = None
        self.lost_since = None
        self.good = 0
        self.jam_hits = 0
        self.tracking = False
        self.aligning = False
        self.align_dir = 0
        self.closing = False
        self.back_next = 'TAKE'
        self.state = 'COUNTDOWN'
        self.entered = now
        self.until = now + 2.0
        self.after = now + 2.0

    @property
    def mode(self):
        return {
            'FIND': 'FAR',
            'TAKE': 'NEAR',
            'ARM': 'NEAR',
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
        if state == 'FIND':
            self.unjam_streak = 0
            if self.split.wedge_used:
                self.wedge_cooldown_until = max(self.wedge_cooldown_until, now + 3.0)
            self.split = _SplitTracker()
            if now < self.wedge_cooldown_until:
                self.split.wedge_used = True
        if state == 'POSE_WEDGE':
            self.split.wedge_pushes = 0
        self.state = state
        self.entered = now
        self.motor = STOP
        self.until = now
        self.after = now + (0.04 if state in ('TAKE', 'FIND', 'WEDGE', 'CHECK') else 0.0)
        self.good = 0
        self.tracking = self.aligning = False
        self.danger_since = self.lost_since = None
        if state in self.poses or state in self.servos:
            return self._pose_cmd(state)
        return STOP

    def _pulse(self, now, motor, dur, note):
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

    def _drive_straight(self, dx, pwm, k=0.14):
        trim = max(-4, min(4, round(dx * k)))
        return ('drive', min(32, max(20, pwm + trim)), min(32, max(20, pwm - trim)))

    def _step_wedge(self, now, f, fresh):
        cfg = self.cfg
        sp = self.split

        # Captured cleanly just by lowering the gate -> go straight to CHECK!
        if f.get('reason') == 'WEDGE_CAPTURED':
            sp.reset_phase()
            return self._enter('CHECK', now, 'WEDGE_CAPTURED')

        if f.get('veto') == 'OBSTACLE_danger':
            sp.reset_phase()
            return self._enter('V_OPEN', now, 'WEDGE_DANGER')

        # Active wedge phase
        if sp.phase == 'V_ALIGN':
            dx = f.get('dx') if f.get('layout') == 'V' else None
            if dx is None or now >= self.until or abs(dx) <= cfg['seam_px'] or (dx * sp.phase_dir) > 0:
                if dx is not None and abs(dx) <= cfg['seam_px'] + 16:
                    sp.phase = 'V_PUSH'
                    sp.contact_at = None
                    sp.max_bot = 0
                    sp.wedge_pushes += 1
                    sp.steps += 1
                    return self._pulse(now, drive(max(28, cfg['split_pwm'])), 1.15, 'V_WEDGE_PUSH')
                sp.reset_phase()
                return self._rest(now)
            if fresh:
                self.motor = turn(sp.phase_dir * 21)
            return self.motor

        if sp.phase == 'V_PUSH':
            bot = f.get('bottom') or 0
            if bot > sp.max_bot:
                sp.max_bot = bot
            if sp.contact_at is None and (bot >= APEX_Y - 6 or (bot == 0 and sp.max_bot >= 210)):
                sp.contact_at = now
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
                if sp.wedge_pushes >= 3:
                    sp.wedge_used = True
                    self.wedge_cooldown_until = max(self.wedge_cooldown_until, now + 3.0)
                    return self._enter('V_OPEN', now, 'V_OPEN_MAX')
                # Stay in WEDGE (gate remains FLAT) to check if pile needs another push!
                return self._rest(now)
            return self.motor

        # Idle in WEDGE: acquire seam once, else exit to V_OPEN (never kowtow!)
        if not fresh or f['stamp'] < self.after:
            return STOP
        if f.get('layout') == 'APART':
            sp.wedge_used = True
            sp.steps += 1
            return self._enter('V_OPEN', now, 'V_APART_OPEN')
        dx = f.get('dx') if f.get('layout') == 'V' else None
        if dx is None:
            self.note = 'FIND_SEAM'
            if sp.missing is None:
                sp.missing = now
            if now - sp.missing > 0.55:
                sp.missing = None
                sp.wedge_used = True
                sp.steps += 1
                return self._enter('V_OPEN', now, 'SEAM_TIMEOUT')
            return STOP
        sp.missing = None
        if abs(dx) > cfg['seam_px']:
            sp.phase = 'V_ALIGN'
            sp.phase_dir = 1 if dx < 0 else -1
            return self._pulse(now, turn(sp.phase_dir * 22), 1.0, 'V_ALIGN')
        sp.phase = 'V_PUSH'
        sp.contact_at = None
        sp.max_bot = 0
        sp.wedge_pushes += 1
        sp.steps += 1
        return self._pulse(now, drive(max(28, cfg['split_pwm'])), 1.15, 'V_WEDGE_PUSH')

    def _step_fork(self, now, yaw, f):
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
                sp.steps += 1
                return self._pulse(now, turn(sign * max(27, cfg['turn_pwm'])), min(cfg['fork_s'], 0.40), 'FORK_' + sp.side.upper())
            return self.motor
        if sp.phase == 'FORK_SWEEP':
            swept_s = now - self.sweep_started
            if not self.bar_clear_only and swept_s >= 0.28 and f.get('pocket') == 'SINGLE':
                sp.reset_phase()
                return self._rest(now)
            if now >= self.until or abs(yaw - sp.start_yaw) >= cfg['fork_deg']:
                if self.bar_clear_only:
                    self.bar_clear_only = False
                    sp.reset_phase()
                    return self._rest(now)
                sp.phase = 'FORK_BACK'
                return self._pulse(now, drive(-25), 0.46, 'FORK_BACK')
            return self.motor
        if sp.phase == 'FORK_BACK':
            if f.get('pocket') == 'SINGLE' or now >= self.until:
                sp.reset_phase()
                return self._rest(now)
            return self.motor
        return None

    def step(self, now, yaw, f, imu, done):
        cfg = self.cfg
        if self.result:
            return STOP
        if now >= self.deadline and self.state not in ('CLOSE', 'CHECK'):
            return self._finish('TIME_LIMIT')

        # 1. Startup countdown
        if self.state == 'COUNTDOWN':
            if now >= self.until:
                return self._enter('POSE_FAR', now, 'START')
            return STOP

        # 2. IMU jam guard during ARM, CLOSE & CHECK (ignore 1-tick drop shock during CLOSE!)
        if self.tilt is not None:
            err = self.tilt.read(now, imu, arm=self.state == 'ARM')
            jammed = False
            if self.state == 'CHECK':
                jammed = self.tilt.degrees >= GATE['jam_tilt_deg']
            elif self.state == 'CLOSE':
                if self.tilt.degrees >= 3.5:
                    jammed = True
                elif self.tilt.degrees >= GATE['jam_tilt_deg']:
                    self.jam_hits += 1
                    jammed = self.jam_hits >= 4
                else:
                    self.jam_hits = 0
            if err or jammed:
                self.tilt = None
                self.closing = False
                self.retries += 1
                return self._enter('RESET_OPEN', now, 'JAM_' + (err or 'TILT'))

        # 3. Servo / Pose transitions (done is Driver.servo_done(role, angle) callable!)
        if self.state in self.poses:
            (r1, a1), (r2, a2), nxt = self.poses[self.state]
            if done(r1, a1) and done(r2, a2):
                return self._enter(nxt, now)
            return self._pose_cmd(self.state)
        if self.state in self.servos:
            role, angle, nxt = self.servos[self.state]
            if done(role, angle):
                if self.state == 'RESET_OPEN':
                    return self._back(now, 0.52, 'JAM_BACK', 'TAKE')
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
            self.note = 'WAIT_CAMERA'
            return self._rest(now)

        age = now - self.entered

        # 6. CHECK (gate FLAT=120°, verify clean single green inside Zone A)
        if self.state == 'CHECK':
            self.note = 'CHECK_LOAD'
            if fresh and stamp >= self.after:
                self.good = self.good + 1 if f.get('inside') else 0
                if self.good >= 3 and age >= GATE['close_watch_s']:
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
            still_held = (f.get('pocket') == 'SINGLE'
                          or (f.get('pocket') != 'MULTIPLE' and gpx >= 8500 and (f.get('foreign_px') or 0) < 140))
            if not still_held or f.get('veto') == 'OBSTACLE_danger' or age > 2.0:
                self.tilt = None
                return self._enter('TAKE', now, 'REARM')
            if fresh and self.tilt.ready():
                self.closing = True
                return self._enter('CLOSE', now, 'CLOSE_SINGLE')
            return STOP

        # 8. WEDGE (one-shot V-tip separation)
        if self.state == 'WEDGE':
            return self._step_wedge(now, f, fresh)

        # 9. Active Fork stroke in TAKE
        if self.state == 'TAKE' and self.split.phase is not None:
            if f.get('veto') == 'OBSTACLE_danger':
                self.split.reset_phase()
                return self._rest(now)
            cmd = self._step_fork(now, yaw, f)
            if cmd is not None:
                return cmd

        # 10. Corridor Danger Guard (works in BOTH FIND and TAKE; NEVER freezes forever!)
        if f.get('veto') == 'OBSTACLE_danger':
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

            # HARD RULE 1: Zone A overflow / foreign block -> NEVER push forward, IMMEDIATELY back up!
            if pocket == 'MULTIPLE':
                self.retries += 1
                self.unjam_streak += 1
                nxt = 'POSE_FAR' if self.unjam_streak >= 2 else 'TAKE'
                return self._back(now, 0.52, 'ZONE_A_UNJAM', nxt)
            self.unjam_streak = 0
            self.find_back_used = False

            # HARD RULE 2: Clean single green foot-point inside Zone A -> ARM & CLOSE!
            if pocket == 'SINGLE':
                self.motor = STOP
                self.tracking = self.aligning = False
                if f.get('ready'):
                    self.tilt = Tilt(now)
                    return self._enter('ARM', now, 'SINGLE_READY')
                self.note = 'HOLD_SINGLE'
                return STOP

            # HARD RULE 3: Clean green already entering Zone A -> drive straight in!
            if pocket == 'ENTERING':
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
                if self.lost_since is None:
                    self.lost_since = now
                if now - self.lost_since > 0.70:
                    return self._enter('POSE_FAR', now, 'NEAR_LOST_FAR')
                self.note = 'NEAR_WAIT'
                return self._rest(now)
            self.lost_since = None

            # Active tracking/aligning in TAKE
            dx = f.get('dx') or 0.0
            layout = f.get('layout')

            # Crowded cluster in Zone B (or STAGGER_FORK / BAR_CLEAR right at mouth) -> split cleanly!
            is_bar = f.get('reason') == 'BAR_CLEAR'
            is_stagger = f.get('reason') == 'STAGGER_FORK'
            tol_ok = is_bar or abs(dx) <= (95 if is_stagger else cfg['near_tol_px'])
            min_b = 190 if layout == 'V' else 265
            if (layout in ('V', 'FORK') and not self.tracking and not self.aligning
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
                self.split.start_yaw = yaw
                self.sweep_started = now
                self.bar_clear_only = is_bar
                self.split.steps += 1
                pwm = max(28, cfg['turn_pwm']) if (is_stagger or is_bar) else max(27, cfg['turn_pwm'])
                dur = 0.28 if is_bar else (0.38 if is_stagger else min(cfg['fork_s'], 0.40))
                tag = 'BAR_CLEAR_' if is_bar else ('STAGGER_' if is_stagger else 'FORK_')
                return self._pulse(now, turn(sign * pwm), dur, tag + self.split.side.upper())

            if self.aligning:
                if now >= self.until or abs(dx) <= cfg['near_tol_px'] * 0.6 or (dx * self.align_dir) > 0:
                    return self._rest(now)
                if fresh:
                    self.motor = turn(self.align_dir * (22 if abs(dx) > 90 else 20))
                return self.motor

            if self.tracking:
                if now >= self.until or abs(dx) > 120 or (layout == 'V' and b >= 190) or (layout == 'FORK' and b >= 265):
                    return self._rest(now)
                if fresh:
                    self.motor = self._drive_straight(dx, cfg['forward_pwm'])
                return self.motor

            if not fresh or stamp < self.after:
                return STOP

            if abs(dx) > cfg['near_tol_px']:
                self.align_dir = -1 if dx > 0 else 1
                self.aligning = True
                return self._pulse(now, turn(self.align_dir * 22), 1.2, 'NEAR_ALIGN')

            self.tracking = True
            return self._pulse(now, self._drive_straight(dx, cfg['forward_pwm']), 2.5, 'FOLLOW_GREEN')

        # 12. FIND (H2=50°, locate green & approach to switch_y)
        x, b = f.get('cx'), f.get('bottom')
        if x is None or b is None:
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

        # Anti-jam: block stuck right under front bumper in FIND -> back out once, then let H2=0° inspect!
        if b < 380:
            self.find_back_used = False
        if b >= 435:
            if not self.find_back_used:
                self.find_back_used = True
                return self._back(now, 0.42, 'FIND_UNJAM_BACK', 'FIND')
            return self._enter('POSE_NEAR', now, 'CLOSE_SWITCH_NEAR')

        if self.aligning:
            if now >= self.until or abs(dx) <= cfg['far_tol_px'] * 0.65 or (dx * self.align_dir) > 0:
                return self._rest(now)
            if fresh:
                self.motor = turn(self.align_dir * (23 if abs(dx) > 110 else 20))
            return self.motor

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
            self.align_dir = -1 if dx > 0 else 1
            self.aligning = True
            return self._pulse(now, turn(self.align_dir * 23), 1.4, 'FAR_ALIGN')

        if b >= cfg['switch_y']:
            use_wedge = f.get('layout') == 'V' and ((not self.split.wedge_used) or now >= self.wedge_cooldown_until) and b < 340
            return self._enter('POSE_WEDGE' if use_wedge else 'POSE_NEAR', now,
                               'SWITCH_WEDGE' if use_wedge else 'SWITCH_NEAR')

        self.tracking = True
        return self._pulse(now, self._drive_straight(dx, cfg['forward_pwm']), 2.8, 'APPROACH')
