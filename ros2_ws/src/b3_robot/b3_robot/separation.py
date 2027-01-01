"""Decisive single-arm fork sweeps (gate open) and one-shot V-tip wedges with zero gate kowtowing."""
from .race import STOP, drive, turn

APEX_X = 287.0   # Calibrated V-tip apex X in 640x480 H2=0 frame (gate_pixels.OUTER)
APEX_Y = 246.0   # Calibrated V-tip apex Y in 640x480 H2=0 frame
FORK_Y = 300.0   # Calibrated fork-arm contact engagement Y (gate_pixels.LEFT/RIGHT ~338)

PARAMS = {
    'split_pwm': (26, 20, 32), 'fork_s': (.42, .06, .60), 'fork_deg': (24, 3, 35),
    'wedge_s': (.36, .06, .90), 'wedge_back_s': (.52, .20, .90),
    'seam_px': (18, 6, 30), 'split_steps': (5, 3, 12)
}


class Separation:
    def __init__(self):
        self.last = None
        self.count = self.steps = 0
        self.active = False
        self.relook = False
        self.retreated = False
        self.missing = None
        self.wedge_used = False   # Hard anti-kowtow lock: V-wedge closes gate at most ONCE per approach
        self.last_fork = None
        self.phase = None         # None | 'V_ALIGN' | 'V_PUSH' | 'V_BACK' | 'V_ROOM' | 'FORK_ADV' | 'FORK_SWEEP' | 'FORK_BACK'
        self.phase_dir = 0
        self.start_yaw = 0.0
        self.contact_at = None
        self.apart_hits = 0
        self.max_bot = 0

    def reset_phase(self):
        self.active = False
        self.phase = None
        self.phase_dir = 0
        self.last = None
        self.count = 0
        self.contact_at = None
        self.apart_hits = 0
        self.max_bot = 0

    def _start_v_push(self, q, now):
        self.active = True
        self.phase = 'V_PUSH'
        self.phase_dir = 0
        self.contact_at = None
        self.apart_hits = 0
        self.max_bot = 0
        self.wedge_used = True
        self.steps += 1
        # Max 1.05s covers approach to V-tip (y>=240) PLUS controlled wedge penetration.
        return q.pulse(now, drive(q.cfg['split_pwm']), 1.05, 'V_WEDGE_PUSH')

    def _pick_fork_side(self, f, p):
        side = p.get('fork') or f.get('fork')
        if side in ('left', 'right'):
            return side
        cx = f.get('cx')
        if cx is not None:
            return 'left' if cx < 300.0 else 'right'
        return 'right' if self.last_fork == 'left' else 'left'

    def _start_fork(self, q, f, p, now, yaw):
        cfg = q.cfg
        side = self._pick_fork_side(f, p)
        self.last_fork = side
        gpx = f.get('green_px') or 0
        # If multiple blocks are already crammed deep inside the pocket (gpx >= 32000),
        # NEVER drive forward into them—back out first so the fork arm has room to sweep!
        if f.get('pocket') == 'MULTIPLE' and gpx >= 32000:
            self.active = True
            self.phase = 'FORK_BACK'
            self.steps += 1
            return q.pulse(now, drive(-26), .50, 'FORK_UNJAM_BACK')
        aim_y = p['aim'][1] if p.get('mode') == 'FORK' and 'aim' in p else (f.get('bottom') or 0)
        already_close = f.get('pocket') in ('MULTIPLE', 'BLOCKED', 'ENTERING') or gpx >= 12000
        self.active = True
        if not already_close and 0 < aim_y < FORK_Y - 15 and not p.get('overlap'):
            self.phase = 'FORK_ADV'
            return q.pulse(now, drive(cfg['split_pwm']), .38, 'FORK_ADVANCE')
        sign = -1 if side == 'left' else 1
        self.phase = 'FORK_SWEEP'
        self.phase_dir = sign
        self.start_yaw = yaw
        self.steps += 1
        return q.pulse(now, turn(sign * max(25, cfg['turn_pwm'])), cfg['fork_s'], 'FORK_' + side.upper())

    def observe(self, q, f, now, yaw, fresh):
        """Execute decisive single-arm fork sweeps (gate open) or one-shot V-tip wedges without kowtowing."""
        wedge = q.state == 'WEDGE'
        cfg = q.cfg
        p = f.get('guidance') or {}
        kind = p.get('mode')
        layout = f.get('layout')

        # Hard safety veto: stop immediately on danger; if blocked > 1.5s in TAKE, back out safely.
        if f.get('veto') == 'OBSTACLE_danger' or f.get('tool_block') == 'OBSTACLE_danger':
            self.reset_phase()
            q.note = 'OBSTACLE_danger'
            if q.lost is None:
                q.lost = now
            if not wedge and now - q.lost > 1.5:
                q.lost = None
                q.retries = max(q.retries, 2)
                return q.enter('ESCAPE_BACK', now)
            return q.rest(now)

        # Wait silently if gate pose doesn't match the current tool state yet.
        if f.get('pose') != ('down' if wedge else 'open'):
            self.reset_phase()
            q.note = 'CHECK_POSE'
            return q.rest(now)

        # If lowering to WEDGE already cleanly trapped a single green inside the closed gate,
        # keep it closed and verify via CHECK instead of reopening with V_OPEN!
        if wedge and f.get('reason') == 'GREEN INSIDE' and f.get('foreign_px', 0) == 0:
            self.reset_phase()
            q.target = (f.get('cx', 300.0), f.get('bottom', 480.0))
            q.tilt = None
            q.note = 'WEDGE_CAPTURED'
            return q.enter('CHECK', now)

        # --- Active continuous stroke execution ---
        if self.active:
            if f.get('pocket') == 'SINGLE' and not wedge:
                self.reset_phase()
                return q.rest(now)

            if self.phase == 'V_ALIGN':
                dx = p['dx'] if kind == 'V' else (f.get('dx') if layout == 'V' else None)
                if (dx is None or now - f['stamp'] > .18 or now >= q.until
                        or abs(dx) <= cfg['seam_px'] or (dx * self.phase_dir) > 0):
                    if dx is not None and abs(dx) <= cfg['seam_px'] + 14:
                        return self._start_v_push(q, now)
                    self.reset_phase()
                    return q.rest(now)
                if fresh:
                    pwm = min(23, cfg['turn_pwm']) if abs(dx) >= 110 else 20
                    q.motor = turn(self.phase_dir * pwm)
                return q.motor

            if self.phase == 'V_PUSH':
                bot = f.get('bottom') or 0
                if bot > self.max_bot:
                    self.max_bot = bot
                # Mark contact when blocks reach the V-tip apex (y >= 240), or disappear right after close approach.
                if self.contact_at is None and (bot >= APEX_Y - 6 or (bot == 0 and self.max_bot >= 210)):
                    self.contact_at = now
                if kind == 'APART' and self.contact_at is not None and now - self.contact_at >= .20:
                    self.apart_hits += 1
                else:
                    self.apart_hits = 0
                deep_done = self.contact_at is not None and now - self.contact_at >= cfg['wedge_s']
                if deep_done or self.apart_hits >= 2 or now >= q.until:
                    self.phase = 'V_BACK'
                    # Retreat decisively so separated blocks return cleanly into camera FOV.
                    return q.pulse(now, drive(-26), cfg['wedge_back_s'], 'V_WEDGE_BACK')
                if fresh:
                    dx = p['dx'] if kind == 'V' else (f.get('dx') if layout == 'V' else None)
                    if dx is not None and abs(dx) < 80:
                        trim = 0 if abs(dx) < 15 else (2 if dx > 0 else -2)
                    else:
                        trim = 0
                    pwm = cfg['split_pwm']
                    q.motor = ('drive', min(32, max(20, pwm + trim)), min(32, max(20, pwm - trim)))
                return q.motor

            if self.phase == 'V_BACK':
                if now >= q.until:
                    self.reset_phase()
                    self.relook = True
                    return q.enter('V_OPEN', now)
                return q.motor

            if self.phase == 'V_ROOM':
                if now >= q.until:
                    self.reset_phase()
                    return q.enter('POSE_WEDGE', now)
                return q.motor

            if self.phase == 'FORK_ADV':
                aim_y = p['aim'][1] if kind == 'FORK' and 'aim' in p else (f.get('bottom') or 0)
                if now >= q.until or aim_y >= FORK_Y:
                    side = self.last_fork or self._pick_fork_side(f, p)
                    sign = -1 if side == 'left' else 1
                    self.phase = 'FORK_SWEEP'
                    self.phase_dir = sign
                    self.start_yaw = yaw
                    self.steps += 1
                    return q.pulse(now, turn(sign * max(25, cfg['turn_pwm'])), cfg['fork_s'], 'FORK_' + side.upper())
                return q.motor

            if self.phase == 'FORK_SWEEP':
                if now >= q.until or abs(yaw - self.start_yaw) >= cfg['fork_deg'] or f.get('apart'):
                    self.phase = 'FORK_BACK'
                    return q.pulse(now, drive(-24), .42, 'FORK_BACK')
                return q.motor

            if self.phase == 'FORK_BACK':
                if now >= q.until:
                    self.reset_phase()
                    self.relook = True
                    return q.rest(now)
                return q.motor

            self.reset_phase()
            return q.rest(now)

        # --- Idle: check if a Fork-arm or one-shot V-tip action should start ---
        # If a clean green block is already entering the open pocket with no foreign pixels,
        # let pick_trial drive straight forward and trap it!
        if not wedge and f.get('pocket') == 'ENTERING' and f.get('foreign_px', 0) == 0 and kind not in ('V', 'FORK'):
            self.last = None
            self.count = 0
            return None

        cluster_open = (not wedge and (
            kind in ('V', 'FORK') or layout in ('V', 'FORK')
            or f.get('pocket') == 'MULTIPLE'
            or (kind == 'HOLD' and f.get('bottom') is not None and f.get('bottom') >= 180)
        ))
        if not wedge and not cluster_open:
            self.last = None
            self.count = 0
            return None

        if q.motor != STOP:
            return q.rest(now)
        if not fresh or f['stamp'] < q.after:
            return STOP

        q.target = q.lost = None
        q.good = 0

        if wedge:
            if kind == 'APART':
                self.wedge_used = True
                self.steps += 1
                self.relook = True
                return q.enter('V_OPEN', now)
            dx = p['dx'] if kind == 'V' else (f['cx'] - APEX_X if layout == 'V' and f.get('cx') is not None else None)
            if dx is None:
                q.note = 'FIND_SEAM'
                if self.missing is None:
                    self.missing = now
                if now - self.missing > .55:
                    # Seam not visible with gate down -> mark wedge_used so TAKE uses fork arm instead of kowtowing!
                    self.missing = None
                    self.wedge_used = True
                    self.steps += 1
                    self.relook = True
                    return q.enter('V_OPEN', now)
                return STOP
            self.missing = None
            if self.steps >= cfg['split_steps']:
                self.wedge_used = True
                self.relook = False
                return q.enter('POSE_FAR', now)
            if abs(dx) > cfg['seam_px']:
                self.active = True
                self.phase = 'V_ALIGN'
                self.phase_dir = 1 if dx < 0 else -1
                return q.pulse(now, turn(self.phase_dir * cfg['turn_pwm']), 1.2, 'V_ALIGN')
            return self._start_v_push(q, now)

        # Open-gate (TAKE): never jump straight to POSE_FAR while sitting on top of blocks!
        if self.steps >= cfg['split_steps']:
            if f.get('pocket') != 'EMPTY' or (f.get('bottom') or 0) >= 300 or (f.get('green_px') or 0) >= 8000:
                q.retries = max(q.retries, 2)
                return q.enter('ESCAPE_BACK', now)
            return q.enter('POSE_FAR', now)

        # Prefer single-arm FORK sweep with gate ALREADY OPEN!
        # Only allow V-wedge if NOT yet used this approach, layout is explicitly tight 'V', AND pocket is empty.
        if (kind == 'V' or layout == 'V') and not self.wedge_used and f.get('pocket') == 'EMPTY' and not f.get('locked'):
            q.note = 'POSE_WEDGE'
            return q.enter('POSE_WEDGE', now)

        # Otherwise stay with gate OPEN and sweep decisively with one fork arm (zero gate flaps!).
        return self._start_fork(q, f, p, now, yaw)
