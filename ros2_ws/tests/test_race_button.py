"""Offline button tests. No serial device, GPIO, or ROS runtime is needed."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/b3_robot'))
from b3_robot.race_button import RaceButton, SW1, SW2, SW3, SW4


class TestRaceButton(unittest.TestCase):
    def setUp(self):
        self.button = RaceButton()
        self.now = 0

    def feed(self, masks, dt=.02):
        events = []
        for mask in masks:
            self.now += dt
            event = self.button.update(self.now, mask)
            if event:
                events.append(event)
        return events

    def press(self, *keys):
        return self.feed([mask for key in keys for mask in [0]*5 + [key]*6])

    def test_select_start_stop_once(self):
        self.assertEqual(self.button.page(),3)
        self.assertEqual(self.press(SW3,SW4),['blue','confirm'])
        self.assertEqual(self.button.page(),6)
        self.assertEqual(self.feed([SW4]*30),[])
        self.assertEqual(self.press(SW4),['start'])
        self.assertEqual(self.button.page(),8)
        self.assertEqual(self.press(SW3,SW4),[])
        self.assertEqual(self.feed([SW1|SW4],.001),['stop'])
        self.assertEqual(self.press(SW4,SW4),[])

    def test_no_auto_start(self):
        self.assertEqual(self.feed([SW4]*20),[])
        self.assertEqual(self.press(SW2,SW4),['confirm'])
        self.assertEqual(self.button.page(),5)
        self.assertFalse(self.button.running)
        self.assertEqual(self.press(SW4),['start'])

    def test_back(self):
        self.assertEqual(self.press(SW3,SW4,SW1),['blue','confirm','back'])
        self.assertEqual(self.button.page(),4)
        self.assertEqual(self.press(SW1),['back'])
        self.assertEqual(self.button.page(),3)
        self.assertEqual(self.press(SW4,SW3),['confirm','blue'])
        self.assertEqual(self.button.page(),4)

    def test_bounce_and_partial_release(self):
        for mask in (SW2,SW3|SW4,SW1|SW4,SW1|SW3):
            self.assertEqual(self.press(mask),[])
            self.assertEqual(self.feed([SW4]*12),[])
        self.assertEqual(self.press(SW4),['confirm'])
        self.assertEqual(self.feed([0,SW4]*15,.005),[])
        self.assertFalse(self.button.running)

    def test_ten_hz(self):
        self.assertEqual(self.feed([0,0,SW4,SW4,0,0,SW4,SW4],.1),['confirm','start'])

    def test_invalid_samples_cannot_complete_pending_press(self):
        for bad in (None,-1,16,True,'8',8.0):
            self.assertEqual(self.press(SW4),['confirm'])
            self.assertEqual(self.feed([0]*5+[SW4,bad]+[SW4]*10),[])
            self.assertEqual(self.button.page(),3)

    def test_loss_during_run(self):
        for mask,dt in ((None,.1),(0,.5),(0,-.1),(0,float('nan'))):
            self.setUp()
            self.assertEqual(self.press(SW4,SW4),['confirm','start'])
            self.assertEqual(self.button.update(self.now+dt,mask),'stop')


if __name__=='__main__':
    unittest.main()
