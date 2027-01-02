"""Run the pick-test command loop with a simulated clock, camera and driver."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pick_test


class PickStart(unittest.TestCase):
    def setUp(self):
        self.driver = Mock(ready=True)
        self.driver.sample.return_value = (False, 0., 0.)
        self.driver.servo_done.return_value = False
        self.log = Mock(start=0., issue=None, dropped=0, path=Path('run'))
        self.log.latest_camera = dict(saved=1, stamp=5.)
        self.proc = Mock()
        self.proc.poll.return_value = None
        self.board = Mock()
        self.link = Mock()

    def run_loop(self, now=5., **packet):
        frame = dict(stamp=now, record_run='run', mode='WAIT')
        self.link.recv.side_effect = [json.dumps({**frame, **packet}).encode(),
                                      BlockingIOError, b'{"quit":true}']
        with patch.object(pick_test, 'time') as clock, patch('builtins.print'):
            clock.monotonic.return_value = now
            return pick_test.control(self.driver, self.board, self.log, self.proc,
                                     self.link, pick_test.DEFAULTS)

    def test_first_ready_tick_starts_pose_without_button_or_countdown(self):
        self.assertEqual(self.run_loop(), 'QUIT')
        self.driver.arm.assert_called_once()
        self.driver.apply.assert_called_once_with(('servos', 120, 50))
        self.board.frame.assert_not_called()
        self.assertEqual(json.loads(self.link.send.call_args.args[0])[0], 'POSE_FAR')

    def test_waits_for_calibration_camera_and_first_saved_frame(self):
        self.driver.ready = False
        self.run_loop()
        self.driver.ready = True
        self.run_loop(stamp=4.)
        self.run_loop(record_run='old')
        self.log.latest_camera['saved'] = 0
        self.run_loop()
        self.driver.arm.assert_not_called()
        self.driver.apply.assert_not_called()

    def test_sw1_cancels_during_warmup(self):
        self.driver.sample.return_value = (True, 0., 0.)
        self.assertEqual(self.run_loop(), 'SW1_STOP')
        self.driver.arm.assert_not_called()
        self.driver.apply.assert_not_called()

    def test_quit_and_timeout_prevent_start(self):
        self.assertEqual(self.run_loop(quit=True), 'QUIT')
        self.log.latest_camera['stamp'] = 121.
        self.assertEqual(self.run_loop(now=121.), 'START_TIMEOUT')
        self.driver.arm.assert_not_called()
        self.driver.apply.assert_not_called()


if __name__ == '__main__':
    unittest.main()
