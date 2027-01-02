"""Visual turn control without wheel encoders or hardware."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/b3_robot'))
from b3_robot.pick_trial import ALIGN_LIMITS, DEFAULTS, Trial, validate
from b3_robot.race import STOP, turn


class AlignPID(unittest.TestCase):
    def start(self, state='TAKE', **overrides):
        self.q = Trial(0, 0, dict(DEFAULTS, **overrides))
        self.q._enter(state, 0)

    def step(self, t, dx, **extra):
        f = dict(mode=self.q.mode, stamp=t, pocket='EMPTY')
        if dx is not None:
            f.update(cx=305+dx, dx=dx, bottom=255)
        if self.q.mode == 'WEDGE':
            f['layout'] = 'V'
        f.update(extra)
        return self.q.step(t, 0, f, {}, None)

    def test_stalled_at_45px_in_both_directions(self):
        for state, note in [('FIND', 'FAR_ALIGN'), ('TAKE', 'NEAR_ALIGN'), ('WEDGE', 'V_ALIGN')]:
            for sign in (-1, 1):
                self.start(state)
                seq = [self.step(.1 + i/30, -45*sign) for i in range(25)]
                self.assertEqual(self.q.note, note)
                self.assertEqual(seq[0], turn(22*sign))
                self.assertEqual(seq[-1], turn(28*sign))
                self.assertTrue(all(20 <= sign*c[2] <= 28 and c[1] == -c[2] for c in seq))
                self.assertLessEqual(self.q.align_pid.report['align_i'], 6)

    def test_frame_timing_and_duplicate(self):
        for fps in (15, 30, 50):
            self.start()
            for i in range(int(.4*fps)+1):
                cmd = self.step(.1 + i/fps, -45)
            self.assertEqual(cmd, turn(26))
            for t in (.52, .55, .6):
                self.assertEqual(self.step(t, -45, stamp=.5), cmd)
                self.assertAlmostEqual(self.q.align_pid.report['align_i'], 4.32)
            self.assertEqual(self.step(.75, -45, stamp=.5), STOP)
            self.assertEqual(self.step(.86, -45), turn(22))

    def test_brake_on_approach_and_stop_at_center(self):
        self.start()
        for i in range(16):
            moving = self.step(.1+i/30, -50)
        slower = self.step(.64, -29)
        self.assertLess(slower[2], moving[2])
        self.assertLess(self.q.align_pid.report['align_d'], 0)
        self.assertEqual(self.step(.68, -18), STOP)
        self.assertEqual(self.step(.8, -6)[0], 'drive')
        self.assertEqual(self.q.note, 'FOLLOW_GREEN')

    def test_predict_coast_from_corrected_yaw_and_frame_age(self):
        for state in ('FIND', 'TAKE', 'WEDGE'):
            for sign in (-1, 1):
                for rate, brake in [(-65, True), (0, False), (65, False)]:
                    self.start(state)
                    self.step(.1, 100*sign)
                    f = dict(mode=self.q.mode, stamp=.14, dx=46*sign, cx=305+46*sign,
                             bottom=220, layout='V' if state == 'WEDGE' else None)
                    cmd = self.q.step(.18, 0, f, dict(yaw_rate=rate*sign), None)
                    self.assertEqual(cmd == STOP, brake)
                    if brake:
                        self.assertGreater(self.q.brake_px, 46)
                        self.assertIsNone(self.q.split.phase)
                        self.assertFalse(self.q.aligning)

    def test_reacquire_after_crossing_or_losing_target(self):
        for state in ('FIND', 'TAKE'):
            for dx in (None, 57):
                self.start(state)
                for i in range(10):
                    self.step(.1+i/30, -45)
                self.assertEqual(self.step(.45, dx), STOP)
                self.assertEqual(self.step(.59, 45), turn(-22))
                self.assertEqual(self.q.align_pid.report['align_i'], 0)
                self.assertEqual(self.q.align_pid.report['align_d'], 0)

    def test_danger_and_close_take_precedence(self):
        for state in ('FIND', 'TAKE'):
            self.start(state)
            self.step(.1, 65)
            self.assertEqual(self.step(.14, 65, veto='OBSTACLE_danger'), STOP)
        self.start()
        self.step(.1, 65)
        self.assertEqual(self.step(.14, 0, pocket='SINGLE', ready=True), STOP)
        self.assertEqual(self.q.state, 'ARM')

    def test_legacy_settings_and_configurable_limit(self):
        old = {k: v for k, v in DEFAULTS.items() if k not in ALIGN_LIMITS}
        self.assertEqual(validate(old), DEFAULTS)
        self.start(align_max_pwm=24)
        self.assertEqual(self.step(.1, -210), turn(24))
        self.assertEqual(self.step(.14, -210), turn(24))
        self.assertEqual(self.q.align_pid.report['align_i'], 0)
        with self.assertRaises(ValueError):
            validate(dict(old, align_max_pwm=33))

    def test_driver_ramps_without_restarting_nav(self):
        from test_race_driver import Board, pulse
        from b3_robot.race_driver import Driver
        board = Board()
        cal = dict(driver_verified=True, servo=dict(gate='gate', gimbal='gimbal'),
                   encoder={s: dict(forward_ph_sign=1) for s in ('left', 'right')})
        driver = Driver(board, board, cal, pulse, lambda: board.t)
        for _ in range(260):
            board.t += .02
            driver.sample()
        driver.arm()
        self.start()
        output = []
        for i, dx in enumerate([-45]*36 + [-31, -17]):
            board.t += .02
            driver.sample()
            driver.apply(self.step(.1 + i*.02, dx))
            output.append(board.pwm)
        self.assertEqual(len(board.starts), 1)
        self.assertEqual(output[0], (-20, 20))
        self.assertIn((-28, 28), output)
        self.assertEqual(output[-1], (0, 0))


if __name__ == '__main__':
    unittest.main()
