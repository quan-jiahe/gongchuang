"""Exercise the complete perception -> F407-command path without hardware."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'src/b3_robot'),str(Path(__file__).parent)]
from test_race_driver import Board, pulse
from test_fork_preview import scene, box, DEPTH, SIDE, OUTSIDE
from pick_camera import Observer
from b3_robot.pick_trial import Trial, DEFAULTS, PARAMS
from b3_robot.race_driver import Driver
from b3_robot.race import STOP, turn, drive

FRONT = [box(276,211,330,268),box(279,164,328,211)]
PAIR = [box(251,210,305,268),box(305,210,359,268)]
FORK_R = [box(315,280,465,448),box(328,172,444,274)]
CONTACT = [box(198,132,290,249),box(290,132,381,249)]
APART = [box(116,176,226,279),box(358,176,468,279)]
SINGLE = [box(218,300,383,470)]


class Separate(unittest.TestCase):
    def setUp(self):
        self.q = Trial(0,0,DEFAULTS)
        self.obs = Observer()

    def feed(self, t, boxes, yaw=0):
        mode = self.q.mode
        f = self.obs.observe(mode,scene(boxes,mode=='WEDGE'),boxes,t,t)
        return self.q.step(t,yaw,f,{},lambda *_:False)

    def stable(self, state, boxes):
        self.q.enter(state,0)
        for i in range(3):
            cmd = self.feed(.2+i*.04,boxes)
        return cmd

    def test_far_pair_routes(self):
        for pair,goal in [(FRONT,'OPEN'),(PAIR,'V_DOWN')]:
            self.q = Trial(0,0,DEFAULTS)
            self.obs = Observer()
            self.stable('FIND',pair)
            self.assertEqual(self.q.state,goal)

    def test_legacy_settings(self):
        old = {k:v for k,v in DEFAULTS.items() if k not in PARAMS}
        old['turn_pwm'] = 29
        q = Trial(0,0,old)
        self.assertEqual(q.cfg['turn_pwm'],29)
        self.assertIn('fork_s',q.cfg)

    def test_merged_box_can_only_request_inspection(self):
        self.stable('FIND',[box(276,158,330,268)])
        self.assertEqual(self.q.state,'OPEN')
        self.assertEqual(self.q.split.steps,0)

    def test_other_obstacle_blocks_seam(self):
        blocks=CONTACT+[box(370,190,399,255,'danger')]
        self.assertEqual(self.stable('WEDGE',blocks),STOP)
        self.assertEqual(self.q.split.steps,0)

    def test_fork_right_and_yaw_cutoff(self):
        self.assertEqual(self.stable('TAKE',FORK_R),turn(26))
        self.assertEqual(self.q.note,'FORK_RIGHT')
        self.assertEqual(self.feed(.30,FORK_R,8.),STOP)
        self.assertEqual(self.q.mode,'RELOOK')

    def test_layout_must_persist(self):
        self.q.enter('TAKE',0)
        for i in range(12):
            self.assertEqual(self.feed(.2+i*.04,DEPTH if i%2 else FORK_R),STOP)
        self.assertEqual(self.q.split.steps,0)

    def test_obstacle_cancels_stroke(self):
        self.assertEqual(self.stable('TAKE',DEPTH),turn(-26))
        self.assertEqual(self.feed(.30,DEPTH+[box(276,314,336,370,'black')]),STOP)
        self.assertNotEqual(self.q.state,'CLOSE')

    def test_wedge_align_first(self):
        self.assertEqual(self.stable('WEDGE',[box(241,132,333,223),box(333,132,425,223)]),turn(-26))
        self.assertEqual(self.q.note,'V_ALIGN')

    def test_wrong_pose_or_stale_cannot_push(self):
        self.q.enter('WEDGE',0)
        for i in range(12):
            t=.2+i*.04
            f=self.obs.observe('WEDGE',scene(OUTSIDE),OUTSIDE,t,t)
            self.assertEqual(self.q.step(t,0,f,{},None),STOP)
        self.assertEqual(self.q.split.steps,0)

    def test_open_wedge_requires_clearance(self):
        self.stable('TAKE',OUTSIDE)
        self.assertEqual(self.q.state,'V_LOWER')
        self.assertEqual(self.feed(.31,OUTSIDE),('servo','gate',120))

    def test_inside_side_pair_never_drops_gate_or_repeats_reverse(self):
        self.q.travel=.8
        self.q.enter('TAKE',0)
        cmds = [self.feed(.04*i,SIDE) for i in range(90)]
        self.assertNotIn(('servo','gate',120),cmds)
        self.assertIn(drive(-22),cmds)
        self.assertEqual(self.q.pulses,1)

    def test_progress_limit_not_blind_pushing(self):
        self.q.enter('WEDGE',0)
        for i in range(110):
            self.feed(.04*i,CONTACT)
            if self.q.state=='V_OPEN':
                break
        self.assertEqual(self.q.state,'V_OPEN')
        self.assertEqual(self.q.split.steps,DEFAULTS['split_steps'])

    def test_post_split_reacquire(self):
        self.q.split.relook=True
        self.q.enter('TAKE',0)
        self.assertEqual(self.stable('TAKE',APART),turn(-26))
        self.assertIsNotNone(self.q.target)
        self.assertNotEqual(self.q.state,'CLOSE')

    def exercise(self, fork):
        b=Board()
        cal=dict(driver_verified=True,servo=dict(gate='gate',gimbal='gimbal'),
                 encoder={s:dict(forward_ph_sign=1) for s in ('left','right')})
        d=Driver(b,b,cal,pulse,clock=lambda:b.t)
        for _ in range(260):
            b.t+=.02
            d.sample()
        d.arm()
        q=Trial(b.t,0,DEFAULTS)
        steps=[]
        views=set()
        for i in range(1500):
            b.t+=.02
            _,yaw,_=d.sample()
            if i%2==0:
                mode=q.mode
                views.add(mode)
                if mode=='FAR':
                    boxes=FRONT if fork else PAIR
                elif mode=='NEAR':
                    boxes=DEPTH
                elif mode=='WEDGE':
                    boxes=APART if steps else CONTACT
                elif mode=='RELOOK' and len(steps)==1:
                    boxes=APART
                elif mode=='RELOOK' and len(steps)==2:
                    boxes=[box(247,219,357,334)]
                else:
                    boxes=SINGLE
                image=scene(boxes,mode in ('WEDGE','CHECK'))
                f=self.obs.observe(mode,image,boxes,b.t,b.t)
            imu=dict(gyro_xyz=(0,0,0),gyro_stamp=b.t,accel_xyz=(0,0,1),accel_stamp=b.t)
            cmd=q.step(b.t,yaw,f,imu,d.servo_done)
            if cmd[0]=='drive' and not any(d.pwm):
                steps.append(q.note)
                self.assertFalse(cmd[1]<0 and cmd[2]<0)
            d.apply(cmd)
            if q.result:
                break
        d.stop()
        self.assertEqual(q.result,'CLOSED_SINGLE',(steps,views,q.state,q.note))
        self.assertEqual(steps,['FORK_LEFT' if fork else 'V_PUSH','ALIGN','FOLLOW_GREEN'])
        self.assertEqual(q.retries,0)
        self.assertEqual(b.refs,[pulse('gate',120),pulse('gimbal',0)])

    def test_whole_fork_pick(self):
        self.exercise(True)

    def test_whole_wedge_pick(self):
        self.exercise(False)


if __name__=='__main__':
    unittest.main()

