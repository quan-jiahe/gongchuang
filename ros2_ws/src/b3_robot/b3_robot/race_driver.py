"""Single-owner F407 adapter. The caller owns wire.line and runs sample/apply.

One valid sample can authorize at most one apply call. No independent thread
renews outputs, and no failed action is replayed. Angles are commands only.
Supports simultaneous dual-servo motion via BOTH_ANGLE (0x2B) with seamless
sequential fallback on older F407 v2.3.7 firmware.
"""
import math
import statistics
import time

from .poses import DOWN, FRONT, FLAT, OPEN


ACCEL, NAV, BOTH_ANGLE = 0x1B, 0x2A, 0x2B
# See F407 control.c / control.h. The F407 stops at 150 ms without
# KEEP and terminates each NAV segment at 5200 ms, regardless of KEEP.
BEAT_S = .035
SEGMENT_S = 4.9
MAX_GAP_S = .100
SERVO = {'gate': (0, FLAT, OPEN), 'gimbal': (1, DOWN, FRONT)}


class SpinShock:
    """Provisional thresholds in deg/s for adjacent IMU samples during SPIN."""
    XY_JUMP = 65.
    Z_DROP = 90.
    Z_BOUNCE = 45.
    WINDOW = .050

    def __init__(self):
        self.last = None
        self.dz = 0.

    def sample(self, stamp, xyz, pwm):
        if self.last is None:
            self.last = stamp, tuple(xyz)
            return
        t, old = self.last
        if stamp <= t:
            return
        self.last = stamp, tuple(xyz)
        if stamp-t > self.WINDOW:
            self.dz = 0.
            return
        dx, dy, dz = (v-u for v,u in zip(xyz,old))
        sign = 1 if pwm[1]>pwm[0] else -1 if pwm[1]<pwm[0] else 0
        cause = None
        if math.hypot(dx,dy) >= self.XY_JUMP:
            cause = 'xy_shock'
        elif sign and -sign*dz >= self.Z_DROP:
            cause = 'yaw_drop'
        elif sign and dz*self.dz<0 and min(abs(dz),abs(self.dz))>=self.Z_BOUNCE:
            cause = 'yaw_bounce'
        self.dz = dz if sign else 0.
        if cause:
            return dict(cause=cause,delta_dps=[round(v,2) for v in (dx,dy,dz)],
                        dt_ms=round((stamp-t)*1000,2),pwm=list(pwm))


class Driver:
    def __init__(self, board, w, calibration, pulse, clock=time.monotonic):
        self.board, self.w = board, w
        self.calibration, self.pulse, self.clock = calibration, pulse, clock
        self.ready = self.armed = self._closed = False
        self.pwm = (0, 0)
        self._action = None
        self._completed = {}
        self._fresh = False
        self._dual_servo = True
        self._zero = []
        self._last = None
        self._yaw = self._rate = 0.
        board.version()
        # INFO also matches some earlier images that lack NAV and ACCEL.
        marker, *_ = board.frame(ACCEL)
        if not (marker & 0x8000) or (marker & 0x7FFF) > 30:
            raise RuntimeError('需要支持 NAV 与 ACCEL 的 F407 固件和有效的六轴采样')

    def _gyro(self):
        xyz, age = self.board.gyro()
        if (xyz is None or len(xyz) != 3 or age is None or not 0 <= age <= 30
                or not all(math.isfinite(v) and abs(v) < 499.9 for v in xyz)):
            raise RuntimeError('陀螺仪采样失效或超量程')
        t = self.clock() - age * .001
        if self._last is not None:
            dt = t - self._last
            if dt < -.010 or dt > MAX_GAP_S:
                if self.armed:
                    raise RuntimeError('陀螺仪时间跳变或积分中断')
                self._zero.clear()
                self.ready = False
                self._yaw = self._rate = 0.
            elif dt < .003:
                return  # same IMU sample at the 100 Hz sensor boundary
        if not self.ready:
            self._zero.append((t, tuple(xyz)))
            if t - self._zero[0][0] >= 5:
                axes = list(zip(*(v for _, v in self._zero)))
                if len(self._zero) >= 150 and all(
                    abs(statistics.mean(axis)) <= 3 and statistics.pstdev(axis) <= .5
                    and max(axis) - min(axis) <= 4 for axis in axes
                ):
                    self._bias = statistics.mean(axes[2])
                    self._rate = xyz[2] - self._bias
                    self.ready = True
                self._zero.clear()  # a disturbed zero window starts over
        else:
            rate = xyz[2] - self._bias
            # Positive Z = left. Never wrap: +360 is distinct from standing still.
            self._yaw += (self._rate + rate) * .5 * (t - self._last)
            self._rate = rate
        self._last = t

    def sample(self):
        """Return SW1 pressed, unwrapped relative yaw (deg), +Z rate (deg/s)."""
        w = self.w
        try:
            phase = self.board.exchange(w.STATUS)[0]
            key = bool(self.board.key)
            if not self.armed:
                if phase not in (w.IDLE, w.SW_STOP, w.DONE, w.ABORTED):
                    raise RuntimeError('F407 有未结束的其他动作')
            elif key or phase in (w.SW_STOP, w.ABORTED):
                raise RuntimeError('SW1 停机或 F407 已中止，取消本次运行')
            elif self._action and self._action[0] in ('servo', 'servos') and phase == w.DONE:
                self._finish_servo()
            elif phase != (w.RUNNING if self._action else w.IDLE):
                raise RuntimeError('F407 动作状态异常，禁止自动重启')
            self._gyro()
            self._fresh = True
            return key, self._yaw, self._rate
        except Exception:
            if self.armed:
                self.stop()
            raise

    def _recent(self):
        if self._last is None or not 0 <= self.clock() - self._last <= MAX_GAP_S:
            raise RuntimeError('动作前需要新的 IMU 样本')

    def arm(self):
        """Called once on the debounced start event with SW1 released."""
        if self._closed or self.armed or not self.ready or self.board.key:
            raise RuntimeError('等待静止校零、SW1 松开或重新启动程序')
        self._recent()
        if not self.calibration['driver_verified'] or any(
            self.calibration['encoder'][side]['forward_ph_sign'] != 1
            for side in ('left', 'right')
        ):
            raise ValueError('请核对驱动与两轮 PH +1')
        w = self.w
        phase, previous, *_ = self.board.exchange(w.STOP)
        if phase != w.IDLE or previous not in (w.ABORTED, w.DONE, w.IDLE):
            raise RuntimeError('SW1 未释放或底盘忙')
        self.armed = True

    def _halt(self, expected):
        phase, before, *_ = self.board.exchange(self.w.STOP)
        self._action = None
        self.pwm = (0, 0)
        if phase != self.w.IDLE or before not in expected:
            raise RuntimeError('停车时动作状态改变，取消本次运行')

    def stop(self):
        """Final stop, including on exceptions. Does not arm on SW1 release."""
        self.armed, self._closed = False, True
        self._action = None
        self._completed.clear()
        self.pwm = (0, 0)
        if self.board.exchange(self.w.STOP)[0] not in (self.w.IDLE, self.w.SW_STOP):
            raise RuntimeError('未确认撤销输出，请断开动力')

    def servo_done(self, role, degrees):
        """Only DONE + matching commanded REFS. No mechanical feedback."""
        return role in self._completed and self._completed[role] == degrees

    def _finish_servo(self):
        phase, _, *refs = self.board.exchange(self.w.REFS)
        if self._action[0] == 'servos':
            _, g_deg, m_deg = self._action
            t0, t1 = self._target
            if phase != self.w.DONE or refs[0] != t0 or refs[1] != t1:
                raise RuntimeError('双舵机结束时参考脉宽不符')
            self._halt((self.w.DONE,))
            self._completed['gate'] = g_deg
            self._completed['gimbal'] = m_deg
            return
        _, role, degrees = self._action
        if phase != self.w.DONE or refs[SERVO[role][0]] != self._target:
            raise RuntimeError('舵机结束时参考脉宽不符')
        self._halt((self.w.DONE,))
        self._completed[role] = degrees

    def _resolve_servos(self, cmd):
        """Expand ('servos', gate, gimbal) when only one needs to move or firmware lacks 0x2B."""
        if cmd[0] != 'servos':
            return cmd
        _, g_deg, m_deg = cmd
        need_g = not self.servo_done('gate', g_deg)
        need_m = not self.servo_done('gimbal', m_deg)
        if not need_g and not need_m:
            return ('stop',)
        if need_g and need_m and self._dual_servo:
            return cmd
        return ('servo', 'gate', g_deg) if need_g else ('servo', 'gimbal', m_deg)

    def _start(self, cmd):
        w = self.w
        cmd = self._resolve_servos(cmd)
        if cmd == ('stop',):
            return
        if cmd[0] == 'drive':
            start = tuple(20 if x > 0 else -20 for x in cmd[1:])
            op, a, b = NAV, start[0] & 65535, start[1] & 65535
        elif cmd[0] == 'servos':
            _, g_deg, m_deg = cmd
            phase, _, *refs = self.board.exchange(w.REFS)
            if phase != w.IDLE:
                raise RuntimeError('舵机准备时底盘状态改变')
            r0 = refs[0] or 1500
            r1 = refs[1] or 1500
            t0 = self.pulse(self.calibration['servo']['gate'], g_deg)
            t1 = self.pulse(self.calibration['servo']['gimbal'], m_deg)
            op, a, b = BOTH_ANGLE, t0, t1
            self._target = (t0, t1)
            self._completed.pop('gate', None)
            self._completed.pop('gimbal', None)
            span = max(abs(t0 - r0), abs(t1 - r1))
            self._timeout = max(.70, .55 + .02 * math.ceil(span / 5)) + .30
        else:
            _, role, degrees = cmd
            if self.servo_done(role, degrees):
                return
            index = SERVO[role][0]
            phase, _, *refs = self.board.exchange(w.REFS)
            if phase != w.IDLE:
                raise RuntimeError('舵机准备时底盘状态改变')
            op = (w.PC6_ANGLE, w.PC7_ANGLE)[index]
            a = refs[index] or 1500
            b = self.pulse(self.calibration['servo'][role], degrees)
            self._target = b
            self._completed.pop(role, None)
            self._timeout = max(.70, .55 + .02 * math.ceil(abs(b-a) / 5)) + .30
        self._recent()
        phase, token, *_ = self.board.exchange(w.PREP, 0, w.VERSION)
        if phase != w.ARMED or not token:
            raise RuntimeError('F407 未返回有效动作令牌')
        self._recent()
        self._start_at = self._beat_at = self.clock()
        self._token, self._seq = token, 0
        try:
            res_phase = self.board.exchange(op, token, a, b, 0)[0]
        except Exception:
            if op == BOTH_ANGLE:
                # Older F407 v2.3.7 lacks 0x2B; clear ABORTED and fall back cleanly to sequential.
                self._dual_servo = False
                self.board.exchange(w.STOP)
                self._start(('servo', 'gate', cmd[1]))
                return
            raise
        if res_phase != w.RUNNING:
            raise RuntimeError('F407 未启动请求的动作')
        self._action = cmd
        if op == NAV:
            self.pwm = start

    def _update(self, cmd):
        drive = self._action[0] == 'drive'
        now = self.clock()
        elapsed = now - self._start_at
        if drive:
            if (cmd[0] != 'drive' or elapsed >= SEGMENT_S
                    or any(v * old < 0 for v, old in zip(cmd[1:], self.pwm))):
                self._halt((self.w.RUNNING,))
                return
        else:
            effective = self._resolve_servos(cmd)
            if effective != self._action:
                self._halt((self.w.RUNNING, self.w.DONE))
                return
            if elapsed > self._timeout:
                raise RuntimeError('舵机超时')
        if now - self._beat_at < BEAT_S:
            return
        self._seq += 1
        mags = (0, 0)
        if drive:
            mags = tuple(min(abs(old)+4, abs(v)) for old, v in zip(self.pwm, cmd[1:]))
        self._beat_at = now
        phase = self.board.exchange(self.w.KEEP, self._token, self._seq, *mags)[0]
        if phase == self.w.DONE and not drive:
            self._finish_servo()
        elif phase != self.w.RUNNING:
            raise RuntimeError('动作已中断')
        elif drive:
            self.pwm = tuple(m if old > 0 else -m for old, m in zip(self.pwm, mags))

    def apply(self, cmd):
        """Apply a tuple intent. The caller must repeat it while needed."""
        if not self.armed:
            if cmd == ('stop',):
                return
            raise RuntimeError('尚未按键启动或本次运行已结束')
        try:
            if not self._fresh:
                raise RuntimeError('每个采样周期只执行一次动作')
            self._fresh = False
            self._recent()
            if len(cmd) == 3 and cmd[0] == 'drive':
                if any(type(v) is not int or not 20 <= abs(v) <= 70 for v in cmd[1:]):
                    raise ValueError('NAV 两轮必须为 ±20…70 的整数')
            elif len(cmd) == 3 and cmd[0] == 'servo':
                _, role, angle = cmd
                if (role not in SERVO or type(angle) not in (int, float)
                        or not SERVO[role][1] <= angle <= SERVO[role][2]):
                    raise ValueError(f'前门 {FLAT}–{OPEN}°，云台 {DOWN}–{FRONT}°')
            elif len(cmd) == 3 and cmd[0] == 'servos':
                _, g_deg, m_deg = cmd
                if (type(g_deg) not in (int, float) or type(m_deg) not in (int, float)
                        or not FLAT <= g_deg <= OPEN or not DOWN <= m_deg <= FRONT):
                    raise ValueError(f'双舵机范围：前门 {FLAT}–{OPEN}°，云台 {DOWN}–{FRONT}°')
            elif cmd != ('stop',):
                raise ValueError('未知竞赛动作')
            if self._action:
                self._update(cmd)
            elif cmd != ('stop',):
                self._start(cmd)
        except Exception:
            self.stop()
            raise
