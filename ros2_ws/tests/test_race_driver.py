"""Exercise the race driver against a stateful F407 stand-in, without UART."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/b3_robot'))
from b3_robot.race_driver import Driver


class Board:
    IDLE, SW_STOP, ARMED, RUNNING, DONE, ABORTED = range(6)
    STATUS, STOP, PREP, REFS = 0x10, 0x11, 0x12, 0x17
    KEEP, PC6_ANGLE, PC7_ANGLE, NAV = range(0x27, 0x2b)
    VERSION = 0x0203

    def __init__(self):
        self.t = self.gz = 0.
        self.key = self.stuck = self.fail_gyro = self.race_done = False
        self.phase = self.IDLE
        self.marker = 0x8001
        self.starts, self.refs = [], [0, 0]
        self.pwm = (0, 0)
        self.token = 0
        self.age = 1
        self.verified = False

    def version(self):
        self.verified = True

    def frame(self, op):
        assert self.verified and op == 0x1b
        return self.marker, 0, 0, 8192

    def gyro(self):
        if self.fail_gyro:
            raise OSError('gyro link')
        return [0, 0, self.gz + .125], self.age

    def finish(self):
        self.phase = self.DONE
        self.pwm = (0, 0)
        if self.op != self.NAV:
            self.refs[self.op-self.PC6_ANGLE] = self.target

    def exchange(self, op, token=0, a=0, b=0, c=0):
        if self.key:
            self.phase = self.SW_STOP
        elif self.phase == self.SW_STOP:
            self.phase = self.ABORTED
        elif self.phase == self.RUNNING:
            if self.t - self.beat >= .15:
                self.phase = self.ABORTED
            elif self.t >= self.end and not self.stuck:
                self.finish()
        if self.phase != self.RUNNING:
            self.pwm = (0, 0)
        reply = 0
        if op == self.STOP:
            reply = self.phase
            self.phase = self.SW_STOP if self.key else self.IDLE
            self.pwm = (0, 0)
        elif op == self.PREP:
            assert self.phase == self.IDLE and a == self.VERSION
            self.phase = self.ARMED
            self.token += 1
            reply = self.token
        elif op in (self.NAV, self.PC6_ANGLE, self.PC7_ANGLE):
            assert self.phase == self.ARMED and token == self.token and not c
            self.phase = self.RUNNING
            self.seq, self.beat, self.op = 0, self.t, op
            self.starts.append((op, a, b))
            if op == self.NAV:
                self.pwm = tuple(x if x < 32768 else x-65536 for x in (a, b))
                assert all(abs(x) == 20 for x in self.pwm)
                self.end = self.t + 5.2
            else:
                assert a == (self.refs[op-self.PC6_ANGLE] or 1500)
                self.target = b
                self.end = self.t + max(.7, .55 + .02*((abs(b-a)+4)//5))
        elif op == self.KEEP:
            assert self.phase == self.RUNNING and token == self.token and a == self.seq+1
            self.seq, self.beat = a, self.t
            if self.op == self.NAV:
                assert all(20 <= v <= min(70, abs(old)+4)
                           for old,v in zip(self.pwm, (b,c)))
                self.pwm = tuple(m if old > 0 else -m for old,m in zip(self.pwm,(b,c)))
            else:
                assert not b and not c
                if self.race_done:
                    self.finish()
        elif op == self.REFS:
            return self.phase, 0, *self.refs
        else:
            assert op == self.STATUS
        return self.phase, reply, 0, 0


def pulse(role, angle):
    return round(500 + angle*2000/360 if role == 'gate' else 1000 + angle*1000/180)


class RaceDriverTests(unittest.TestCase):
    def setUp(self):
        self.b = Board()
        self.cfg = dict(driver_verified=True, servo=dict(gate='gate', gimbal='gimbal'),
                        encoder={s: dict(forward_ph_sign=1) for s in ('left','right')})
        self.d = self.create()

    def create(self):
        return Driver(self.b, self.b, self.cfg, pulse, lambda: self.b.t)

    def advance(self, count, cmd=None):
        for _ in range(count):
            self.b.t += .02
            sample = self.d.sample()
            if cmd:
                self.d.apply(cmd)
                self.assertEqual(self.d.pwm, self.b.pwm)
        return sample

    def start(self):
        self.advance(260)
        self.assertTrue(self.d.ready)
        self.d.arm()

    def test_version_and_zero(self):
        self.b.marker = 0
        with self.assertRaises(RuntimeError):
            self.create()
        self.b.gz = 20
        self.advance(260)
        self.assertFalse(self.d.ready)
        self.b.gz = 0
        self.advance(520)
        self.assertTrue(self.d.ready)
        self.b.key = True
        self.assertTrue(self.advance(2)[0])
        with self.assertRaises(RuntimeError):
            self.d.arm()
        self.b.key = False
        self.advance(2)
        self.cfg['driver_verified'] = False
        with self.assertRaises(ValueError):
            self.d.arm()
        self.cfg['driver_verified'] = True
        self.d.arm()
        self.assertEqual(self.b.phase, self.b.IDLE)

    def test_unwrapped_yaw(self):
        self.start()
        self.b.gz = 90
        _, yaw, rate = self.advance(226, ('drive', -20, 20))
        self.assertAlmostEqual(yaw, 405.9, places=4)
        self.assertEqual(rate, 90)
        self.advance(1, ('stop',))
        self.b.gz = 0
        # One more sample at 90 deg/s while stopping, then one half step to zero.
        self.assertAlmostEqual(self.advance(10000)[1], 408.6, places=4)

    def test_speed_ramp_and_segment(self):
        self.start()
        self.advance(1, ('drive', 50, 50))
        self.assertEqual(self.d.pwm, (20, 20))
        self.advance(20, ('drive', 50, 50))
        self.assertEqual(self.d.pwm, (50, 50))
        self.advance(20, ('drive', 25, 70))
        self.assertEqual(self.d.pwm, (25, 70))
        self.advance(1, ('drive', -20, 20))
        self.assertEqual(self.d.pwm, (0, 0))
        self.advance(530, ('drive', -20, 20))
        self.assertEqual(len(self.b.starts), 4)
        self.d.stop()
        self.assertEqual(self.b.pwm, (0, 0))

    def test_zero_degree_gimbal(self):
        from b3_robot.control import POSES
        from b3_robot.race import Race
        self.assertEqual(POSES['look_down'], ('gimbal',0))
        self.assertEqual(Race.servos['DOWN'], ('gimbal',0,'TAKE'))
        self.start()
        self.advance(150, ('servo','gimbal',0))
        self.assertTrue(self.d.servo_done('gimbal',0))
        self.assertFalse(self.d.servo_done('gimbal',10))
        self.assertEqual(self.b.refs[1],1000)

    def test_servo_done_and_reference(self):
        self.start()
        self.advance(5, ('drive', 50, 50))
        self.advance(4, ('servo', 'gate', 210))
        self.assertFalse(self.d.servo_done('gate', 210))
        self.advance(90, ('servo', 'gate', 210))
        self.assertTrue(self.d.servo_done('gate', 210))
        self.advance(140, ('servo', 'gate', 120))
        self.assertFalse(self.d.servo_done('gate', 210))
        self.assertTrue(self.d.servo_done('gate', 120))
        self.advance(10, ('servo', 'gimbal', 10))
        self.b.race_done = True
        self.advance(5, ('servo', 'gimbal', 10))
        self.assertTrue(self.d.servo_done('gimbal', 10))
        self.assertTrue(self.d.servo_done('gate', 120))
        self.assertEqual(len(self.b.starts), 4)
        self.assertEqual(self.b.refs, [1167,1056])

    def test_servo_timeout_and_mismatch(self):
        for fault in ('stuck', 'mismatch'):
            self.setUp()
            self.start()
            self.advance(4, ('servo', 'gate', 210))
            if fault == 'stuck':
                self.b.stuck = True
            else:
                self.b.target = 1500
            with self.assertRaises(RuntimeError):
                self.advance(150, ('servo', 'gate', 210))
            self.assertFalse(self.d.armed)
            self.assertFalse(self.d.servo_done('gate', 210))

    def test_cancel_and_no_replay(self):
        move = ('drive', 50, 50)
        for fault in ('key','dropped','age','link','stalled','reused','deadline','done'):
            with self.subTest(fault=fault):
                self.setUp()
                self.start()
                self.advance(24, move)
                if fault == 'key':
                    self.b.key = True
                elif fault == 'dropped':
                    self.b.phase = self.b.ABORTED
                elif fault == 'age':
                    self.b.age = 40
                elif fault == 'link':
                    self.b.fail_gyro = True
                elif fault == 'stalled':
                    self.b.t += .110
                elif fault == 'deadline':
                    self.b.t += .200
                elif fault == 'done':
                    self.b.finish()
                with self.assertRaises((RuntimeError, OSError)):
                    if fault == 'reused':
                        self.d.apply(move)
                    else:
                        self.advance(1, move)
                self.assertEqual(self.b.pwm, (0, 0))
                self.b.key = False
                with self.assertRaises(RuntimeError):
                    self.d.arm()
                self.assertEqual(len(self.b.starts), 1)

    def test_invalid_commands(self):
        for cmd in [('servo','gate',119),('servo','gate',211),
                    ('servo','gimbal',-1),('servo','gimbal',91),('drive',19,30),('drive',71,40)]:
            self.setUp()
            self.start()
            with self.assertRaises(ValueError):
                self.advance(1, cmd)
            self.assertFalse(self.b.starts)


if __name__ == '__main__':
    unittest.main()
