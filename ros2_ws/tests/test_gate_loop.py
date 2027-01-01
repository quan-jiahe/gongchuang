"""Offline Demo 07. Real pixels + detector boxes, simulated clock and IMU, no I/O."""
import math
import unittest

import cv2
import numpy as np

from check_race import fixture
from b3_robot.race import Race, STOP, FLAT, DOWN, OPEN
from b3_robot.race_view import View


class Run:
    def __init__(self, shift=(0, 0), accel=True):
        cfg = fixture()
        cfg['gate'].update(enabled=True, single_green_area=10000)
        self.view = View.__new__(View)
        self.view.cfg, self.view.digest = cfg, 'offline'
        # No template match, even when the gate/forks move.
        self.view.match = lambda image: None
        self.race = Race(cfg, 'red', 0, 0)
        self.race.target = (.10, 0)
        self.race.go('TAKE', 0, 0)
        self.accel = accel
        self.shift = shift
        self.n = 0
        self.commands = []
        self.before = self.scene(448)
        self.after = self.scene(440)
        self.frame = None

    def scene(self, bottom, width=102, extra=None, neighbor=None):
        image = np.full((480, 640, 3), 185, np.uint8)
        cv2.polylines(image, [np.int32([(0,130),(240,10),(639,140)])], False, (15,)*3, 30)
        image[330:, :95] = image[330:, 525:] = 20
        l = 300-width//2
        image[bottom-100:bottom, l:l+width] = (30,145,30)
        boxes = [dict(kind='green', confidence=.92, xyxy=[l,bottom-100,l+width,bottom])]
        if neighbor:
            boxes.append(dict(kind=neighbor, confidence=.8,xyxy=[265,275,335,310]))
        if extra:
            image[300:330, 395:425] = extra
        dx,dy = self.shift
        moved = cv2.warpAffine(image, np.float32([[1,0,dx],[0,1,dy]]), (640,480))
        for box in boxes:
            box['xyxy'] = [v+d for v,d in zip(box['xyxy'], (dx,dy,dx,dy))]
        return self.view.observe(moved, boxes)

    def tick(self, angle=None, axis=0, rate=0., freeze=False):
        self.n += 1
        now = self.n/50
        r = self.race
        if not freeze and self.n % 2 == 1:
            self.frame = dict(self.after if r.state=='RECHECK' else self.before, stamp=now)
        gyro = [1., -1., 0.]  # nonzero bias
        gyro[axis] += rate
        imu = dict(gyro_stamp=now, gyro_xyz=gyro)
        if self.accel:
            if angle is not None or self.n%5==1:
                tilt = math.radians(angle if angle is not None else
                                    (.3 if r.state in ('CLOSE','CONFIRM','PULL_BACK','RECHECK') else 0.))
                self.gravity = [0.,0.,math.cos(tilt)]
                self.gravity[axis] = math.sin(tilt)
                self.sample = now
            imu.update(accel_stamp=self.sample, accel_xyz=self.gravity)
        def done(role, deg):
            if role=='gimbal':
                return (deg==DOWN) if r.state!='UP' else (deg!=DOWN)
            if r.state=='CLOSE':
                return deg==FLAT and now-r.at >= .64
            return deg==(OPEN if r.state in ('TAKE','CLOSE_ARM') else FLAT)
        cmd = r.step(now,0,0,self.frame,done,imu=imu)
        self.commands.append(cmd)
        return cmd

    def until(self, state):
        for _ in range(200):
            if self.race.state==state:
                return
            if self.race.state in ('RESET_OPEN','CARRY','UNCONFIRMED'):
                break
            self.tick()
        raise AssertionError((state, self.race.trace, self.race.last_gate_error))


class GateLoopTests(unittest.TestCase):
    def success(self, run):
        run.until('CARRY')
        self.assertEqual(run.race.trace[1:], ['TAKE','CLOSE_ARM','CLOSE','CONFIRM',
                                             'PULL_BACK','RECHECK','UP','CARRY'])
        self.assertIn(('servo','gate',FLAT), run.commands)
        self.assertIn(('drive',-20,-20), run.commands)
        self.assertAlmostEqual(run.race.tilt.degrees,.3,places=4)

    def test_single_follow(self):
        run = Run()
        near = run.before
        run.before = dict(run.scene(419),pose=[OPEN,DOWN],entry_clear=True,pocket='entering',
                          targets=[(.1,0,.2)],cargo_xy=(.1,0))
        self.assertEqual(run.tick(),('drive',20,20))
        self.assertEqual(run.race.state,'TAKE')
        run.before = near
        self.assertEqual(run.before['gate']['bottom_y'],448)
        self.assertEqual(run.after['gate']['green_px'],10200)
        self.success(run)

    def test_jam(self):
        for accel in (True,False):
            for axis in (0,1):
                with self.subTest(accelerometer=accel, axis=axis):
                    run = Run(accel=accel)
                    run.until('CLOSE')
                    for _ in range(23):  # still moving beyond the minimum watch interval
                        self.assertEqual(run.tick(),('servo','gate',FLAT))
                    cmd = run.tick(angle=6.,axis=axis) if accel else run.tick(axis=axis,rate=300.)
                    self.assertEqual(cmd,STOP)
                    self.assertAlmostEqual(run.race.tilt.degrees,6.)
                    self.assertEqual(run.race.state,'RESET_OPEN')
                    self.assertEqual(run.race.last_gate_error,'GATE_JAMMED')
                    self.assertNotIn('PULL_BACK',run.race.trace)
                    self.assertNotIn('CARRY',run.race.trace)
                    self.assertEqual(run.tick(),('servo','gate',OPEN))

    def test_gyro_accumulation(self):
        run = Run(accel=False)
        run.until('CLOSE')
        for _ in range(4):
            self.assertEqual(run.tick(rate=30.),('servo','gate',FLAT))
        self.assertAlmostEqual(run.race.tilt.degrees,2.4)
        self.assertEqual(run.tick(rate=30.),STOP)
        self.assertEqual(run.race.last_gate_error,'GATE_JAMMED')

    def test_slip_70(self):
        run = Run()
        run.after = run.scene(378)
        run.until('RESET_OPEN')
        self.assertEqual(run.race.trace[-2],'RECHECK')
        self.assertEqual(run.race.last_gate_error,'SLIP')
        self.assertNotIn('UP',run.race.trace)

    def test_merged_one_box(self):
        for stage in ('TAKE','RECHECK'):
            with self.subTest(stage=stage):
                run = Run()
                merged = run.scene(448,180)
                self.assertEqual(merged['gate']['green_px'],18000)
                if stage=='TAKE':
                    run.before = merged
                else:
                    run.after = merged
                run.until('RESET_OPEN')
                self.assertEqual(run.race.trace[-2],stage)
                self.assertEqual(run.race.last_gate_error,'AREA_HIGH')
                self.assertNotIn('UP',run.race.trace)

    def test_shadow_and_gate_occlusion(self):
        run = Run()
        image = np.full((480,640,3),185,np.uint8)
        image[348:408,250:350] = (30,145,30)
        image[408:448,250:350] = (13,28,12)
        box = dict(kind='green',xyxy=[250,348,350,448])
        obs = run.view.observe(image,[box])['gate']
        self.assertEqual((obs['bright_px'],obs['green_px']),(6000,10000))
        self.assertIsNone(obs['error'])
        self.assertFalse(obs['dark_object'])
        self.assertEqual(obs['foot_y'],448)
        image[348:408,250:350] = (13,28,12)
        self.assertTrue(run.view.observe(image,[box])['gate']['error'])

    def test_rear_outside_pocket_even_when_detector_misses(self):
        run = Run()
        image = np.full((480,640,3),185,np.uint8)
        image[218:445,260:320] = (30,145,30)
        box = dict(kind='green',xyxy=[260,270,320,445])
        for boxes in ([],[box]):
            run.before = run.view.observe(image,boxes)
            self.assertEqual(run.before['gate']['green_px'],10500)
            self.assertEqual(run.before['gate']['error'],'REAR_GREEN')
        run.until('RESET_OPEN')
        self.assertNotIn('CLOSE',run.race.trace)

    def test_raw_slip_veto_with_stationary_mask(self):
        run = Run()
        run.after['gate']['bottom_y'] = 378
        run.until('RESET_OPEN')
        self.assertEqual(run.race.last_gate_error,'SLIP')

    def test_black_at_bottom_is_not_padding(self):
        run = Run()
        image = np.full((480,640,3),185,np.uint8)
        image[348:448,250:350] = (30,145,30)
        image[460:,380:410] = 0
        run.before = run.view.observe(image,[dict(kind='green',xyxy=[250,348,350,448])])
        run.until('RESET_OPEN')
        self.assertEqual(run.race.last_gate_error,'DARK OBJECT')

    def test_full_image_backlash(self):
        for dx in (-15,0,15):
            for dy in (-15,0,15):
                if dx or dy:
                    with self.subTest(dx=dx,dy=dy):
                        self.success(Run((dx,dy)))

    def test_foreign_without_yolo(self):
        for color in ((0,100,245),(240,185,50)):
            run = Run()
            run.after = run.scene(440,extra=color)
            run.until('RESET_OPEN')
            self.assertEqual(run.race.last_gate_error,'FOREIGN')

    def test_sweep_at_guard(self):
        for kind in ('orange','black','danger','blue','green'):
            with self.subTest(kind=kind):
                run = Run()
                run.before = run.scene(448,neighbor=kind)
                run.until('RESET_OPEN')
                self.assertEqual(run.race.last_gate_error,'TWO_GREENS' if kind=='green' else 'FOREIGN')
                self.assertNotIn('CLOSE',run.race.trace)

    def test_reverse_timing_and_recheck_tilt(self):
        run = Run()
        run.until('RECHECK')
        duration = run.commands.count(('drive',-20,-20))/50
        self.assertGreaterEqual(duration,.55)
        self.assertLess(duration,.57)
        self.assertEqual(run.tick(angle=6.), STOP)
        self.assertEqual(run.race.state,'RESET_OPEN')
        self.assertEqual(run.race.last_gate_error,'GATE_JAMMED')

    def test_uncalibrated_default(self):
        cfg = fixture()
        self.assertFalse(Race(cfg,'red',0.,0.).gate_loop)
        cfg['gate']['enabled']=True
        with self.assertRaisesRegex(ValueError,'single_green_area'):
            Race(cfg,'red',0.,0.)
        del cfg['gate']
        self.assertFalse(Race(cfg,'red',0.,0.).gate_loop)

    def test_no_repeated_frames(self):
        run = Run()
        run.tick()
        for _ in range(10):
            self.assertEqual(run.tick(freeze=True),STOP)
        self.assertEqual(run.race.state,'TAKE')
        run.until('RECHECK')
        for _ in range(13):
            self.assertEqual(run.tick(freeze=True),STOP)
        self.assertEqual(run.race.state,'RESET_OPEN')
        self.assertEqual(run.race.last_gate_error,'STALE_VIEW')
        self.assertNotIn('UP',run.race.trace)

    def test_baseline_and_imu_loss(self):
        run = Run()
        run.until('CLOSE_ARM')
        for _ in range(9):
            self.assertEqual(run.tick(),STOP)
        self.assertEqual(run.race.state,'CLOSE_ARM')
        run.until('CLOSE')
        self.assertEqual(run.race.step(run.n/50+.02,0,0,run.frame,lambda *_:False),STOP)
        self.assertEqual(run.race.state,'RESET_OPEN')


if __name__ == '__main__':
    unittest.main()
