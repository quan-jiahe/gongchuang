"""No real camera, serial port or wheel output."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).parent))
from test_race_driver import Board, pulse
from test_fork_preview import scene, box, DEPTH
from pick_test import export
from pick_camera import Observer
from b3_robot.pick_trial import Trial, DEFAULTS, validate
from b3_robot.race_driver import Driver
from b3_robot.race import STOP, drive, turn
from b3_robot.recording import RunLog, RecordedBoard

SINGLE = box(218,300,383,470)
NEAR = dict(mode='NEAR',pose='open',cx=305,dx=5,bottom=470,pocket='SINGLE',ready=True)
FAR = dict(mode='FAR',cx=305,dx=0,bottom=240,scan_clear=True)


class Pickup(unittest.TestCase):
    def setUp(self):
        self.q = Trial(0,0,DEFAULTS)
        self.q.enter('FIND',0)

    def step(self,t,packet,yaw=0):
        imu = dict(gyro_stamp=t,gyro_xyz=[0,0,0])
        return self.q.step(t,yaw,dict(packet,stamp=t),imu,lambda *_:False)

    def stable(self,t,packet):
        for i in range(3):
            cmd = self.step(t+.04*i,packet)
        return cmd

    def test_reacquire_after_dropout_and_old_frame(self):
        self.assertEqual(self.stable(.2,FAR),drive(24))
        self.assertEqual(self.step(.30,dict(mode='FAR')),STOP)
        self.assertEqual(self.q.step(.6,0,dict(FAR,stamp=.30),{},None),STOP)
        self.assertEqual(self.stable(.8,FAR),drive(24))
        self.assertIsNone(self.q.result)

    def test_turn_sign_and_scan(self):
        self.assertEqual(self.stable(.2,dict(FAR,cx=380,dx=75)),turn(-26))
        self.assertEqual(self.step(.33,dict(FAR,veto='OBSTACLE_danger')),STOP)
        for i in range(10):
            cmd = self.step(.7+i*.04,dict(mode='FAR',scan_clear=True),65)
            if cmd!=STOP:
                break
        self.assertEqual(cmd,turn(-26))
        self.assertEqual(self.step(1.15,FAR),STOP)
        self.assertEqual(self.stable(1.4,FAR),drive(24))

    def test_blocked_does_not_close_then_recovers(self):
        self.q.enter('TAKE',0)
        for i in range(25):
            self.assertEqual(self.step(i*.04,dict(NEAR,veto='REAR_GREEN')),STOP)
        self.stable(1.2,NEAR)
        self.assertEqual(self.q.state,'ARM')
        self.step(1.32,dict(NEAR,ready=False))
        self.assertEqual(self.q.state,'TAKE')
        self.assertIsNone(self.q.result)

    def test_advance_adapts_if_stuck(self):
        for i in range(3):
            t = .2+i*.5
            cmd = self.stable(t,FAR)
            self.step(t+.3,FAR)
        self.assertEqual(cmd,drive(26))

    def test_sweep_boundary_and_latch(self):
        o = Observer()
        boxes = [box(242,175,358,295)]
        image = scene(boxes)
        v = o.observe('NEAR',image,boxes,1,1)
        self.assertEqual(v.get('reason'),'BEFORE_GUARD',v)
        self.assertFalse(v.get('veto'))
        image[372:401,220:250]=(25,190,40)
        self.assertTrue(o.observe('NEAR',image,boxes,1.04,1.04).get('veto'))
        for i in range(2):
            v = o.observe('NEAR',scene(DEPTH),DEPTH,1.08+i*.04,1.08+i*.04)
            self.assertTrue(v['veto'])
        v = o.observe('NEAR',scene([SINGLE]),[SINGLE],1.16,1.16)
        self.assertTrue(v['locked'])
        for i in range(14):
            t = 1.2+.04*i
            v = o.observe('NEAR',scene(),[],t,t)
        self.assertFalse(v['locked'])

    def test_danger_and_single_frame_pair(self):
        o = Observer()
        danger = [box(250,140,316,220,'danger')]
        self.assertEqual(o.observe('FAR',scene(),danger,0,0)['veto'],'OBSTACLE_danger')
        o.observe('NEAR',scene(DEPTH),DEPTH,.05,.05)
        for i in range(12):
            t = .1+i*.04
            v = o.observe('NEAR',scene([SINGLE]),[SINGLE],t,t)
        self.assertTrue(v['ready'],v)
        self.assertFalse(v.get('veto'))

    def test_nested_top_face_at_140117_closes_once(self):
        main = dict(box(168,360,365,474),confidence=.83)
        for x in (170,271):
            dup = dict(box(x,372,x+92,473),confidence=.32)
            image = scene([main])
            o = Observer()
            self.q = Trial(0,0,DEFAULTS)
            self.q.enter('TAKE',0)
            for i in range(30):
                t = .04*i
                boxes = [main,dup] if i%2 else [dup,main]
                f = o.observe('NEAR',image,boxes,t,t)
                self.assertEqual(f['duplicate_green'],i%2)
                self.assertEqual(len(boxes),2)
                self.assertEqual(f['pocket'],'SINGLE')
                self.assertFalse(f['locked'])
                cmd = self.step(t,f)
                if cmd!=STOP:
                    break
            self.assertEqual(cmd,('servo','gate',120))
            check = o.observe('CHECK',scene([main],True),boxes,t+.04,t+.04)
            self.assertTrue(check['inside'],check)

    def test_nested_box_cannot_hide_seam_or_foreign(self):
        main = dict(box(168,360,365,474),confidence=.83)
        dup = dict(box(170,372,262,473),confidence=.32)
        for kind in ('gap','tone','peer','rear','black','separate','third'):
            image = scene([main])
            boxes = [main,dup]
            if kind=='gap':
                image[360:474,260:265] = 190
            elif kind=='tone':
                image[360:474,262:365] = (30,95,35)
            elif kind=='peer':
                boxes[1] = dict(dup,confidence=.80)
            elif kind=='rear':
                boxes[1] = dict(box(182,269,294,361),confidence=.32)
            elif kind=='black':
                boxes.append(box(370,355,425,436,'black'))
            elif kind=='separate':
                boxes[1] = dict(box(370,367,460,474),confidence=.32)
            else:
                boxes.append(box(273,370,365,474))
            o = Observer()
            for i in range(12):
                f = o.observe('NEAR',image,boxes,i*.04,i*.04)
                self.assertNotIn('duplicate_green',f,kind)
                self.assertFalse(f['ready'],kind)
                self.assertTrue(f.get('veto'),kind)

    def test_opening_pile_exposed_left(self):
        greens = [box(172,214,235,264),box(436,194,495,237),
                  box(286,227,349,285),box(29,266,138,358)]
        image = scene(greens)
        boxes = greens+[box(347,254,394,300,'black'),box(256,189,322,226,'orange')]
        o = Observer()
        for t in (.20,.24,.28):
            f = o.observe('FAR',image,boxes,t,t)
            self.assertTrue(f.get('inspect'),f)
            self.assertFalse(f['scan_clear'])
            cmd = self.step(t,f)
        self.assertEqual(cmd,turn(26))
        for obstacle in (box(180,310,240,366,'black'),box(350,120,390,160,'danger')):
            f = o.observe('FAR',image,boxes+[obstacle],.32,.32)
            self.assertTrue(f.get('veto'),f)
            self.assertEqual(self.step(.32,f),STOP)

    def test_partly_hidden_rear_green_in_pile(self):
        greens = [box(61,204,118,245),box(255,264,330,356),
                  box(560,176,604,209),box(277,225,330,265)]
        boxes = greens+[box(581,166,640,194,'orange')]
        o = Observer()
        for t in (.20,.24,.28):
            f = o.observe('FAR',scene(greens),boxes,t,t)
            self.assertEqual(f.get('layout'),'FORK',f)
            self.assertEqual(self.step(t,f),STOP)
        self.assertEqual(self.q.state,'OPEN')

    def test_late_target_continuous_approach(self):
        self.q.enter('OPEN',53.24)
        self.q.enter('TAKE',57.66)
        for i in range(65):
            f = dict(NEAR,cx=317,dx=17,bottom=161+int(i*.44),pocket='EMPTY',ready=False)
            cmd = self.step(57.86+i*.04,f)
            if i>=2:
                self.assertEqual(cmd,drive(24))
                self.assertEqual(self.q.note,'FOLLOW_GREEN')
        self.assertIsNone(self.q.result)
        self.assertEqual(self.step(60.46,dict(f,veto='OBSTACLE_black')),STOP)
        self.q.enter('OPEN',70)
        self.assertAlmostEqual(self.q.deadline,78.24)
        self.assertEqual(self.step(78.25,f),STOP)
        self.assertEqual(self.q.result,'TIME_LIMIT')

    def test_follow_stops_for_progress_and_close_checks(self):
        early = dict(NEAR,bottom=300,pocket='ENTERING',ready=False)
        for change in (dict(bottom=350),dict(dx=60),dict(foot_y=410),dict(pocket='SINGLE')):
            self.q.enter('TAKE',0)
            self.q.last = -1
            self.assertEqual(self.stable(.20,early),drive(22))
            self.assertEqual(self.step(.33,dict(early,**change)),STOP)
        self.q.enter('TAKE',.40)
        self.assertEqual(self.stable(.6,early),drive(22))
        for i in range(1,15):
            cmd = self.step(.68+i*.04,early)
        self.assertEqual(cmd,STOP)
        self.assertEqual(self.q.note,'CHECK_PROGRESS')

    def test_legacy_settings_and_fixed_limit(self):
        old = DEFAULTS.copy()
        del old['pickup_reserve_s']
        self.assertEqual(validate(old),DEFAULTS)
        q = Trial(0,0,dict(old,pickup_reserve_s=0))
        q.enter('OPEN',55)
        self.assertEqual(q.deadline,60)

    def test_parameter_limits(self):
        for v in (35,False,0,23.5):
            with self.assertRaises(ValueError):
                validate(dict(DEFAULTS,forward_pwm=v))

    def test_black_behind_sweep_vs_inside(self):
        o = Observer()
        far = box(387,186,460,251,'black')
        for i in range(12):
            v = o.observe('NEAR',scene([SINGLE]),[SINGLE,far],i*.04,i*.04)
        self.assertTrue(v['ready'])
        self.assertFalse(v.get('veto'))
        hazard = box(387,260,460,341,'black')
        v = o.observe('NEAR',scene([SINGLE]),[SINGLE,hazard],.5,.5)
        self.assertEqual(v['veto'],'FOREIGN')

    def test_drop_before_close_vs_occlusion_during_close(self):
        self.q.enter('TAKE',0)
        for i in range(30):
            t = .2+i*.04
            self.step(t,NEAR)
            if self.q.state=='CLOSE':
                break
        self.assertEqual(self.q.state,'CLOSE')
        self.assertEqual(self.step(t+.02,NEAR),('servo','gate',120))
        self.assertEqual(self.step(t+.04,dict(NEAR,ready=False,veto='GATE MOVING')),
                         ('servo','gate',120))

    def test_empty_near_returns_to_search(self):
        self.q.enter('TAKE',0)
        for i in range(29):
            self.step(i*.04,dict(mode='NEAR',pose='open',pocket='EMPTY',frames=i,
                                veto='NO_ISOLATED_GREEN',clear_to_reset=True))
        self.assertEqual(self.q.state,'FLAT')

    def test_zip_and_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = RunLog('pick',base=tmp)
            board = RecordedBoard(Board(),log)
            board.tick(log.start,log.start,None,STOP,'FIND','',{},0,dict(dx=7))
            log.close('QUIT')
            path = export(log.path,Path(tmp))
            with zipfile.ZipFile(path) as archive:
                self.assertIsNone(archive.testzip())
                self.assertEqual(json.loads(archive.read('end.json'))['reason'],'QUIT')
                rows = list(csv.DictReader(archive.read('tuning.csv').decode('utf-8-sig').splitlines()))
                self.assertEqual((rows[0]['state'],rows[0]['dx']),('FIND','7'))
                self.assertIn('replay.html',archive.namelist())

    def simulate(self, fault=''):
        b = Board()
        cal = dict(driver_verified=True,servo=dict(gate='gate',gimbal='gimbal'),
                   encoder={s:dict(forward_ph_sign=1) for s in ('left','right')})
        d = Driver(b,b,cal,pulse,clock=lambda:b.t)
        for i in range(260):
            b.t += .02
            d.sample()
        d.arm()
        q = Trial(b.t,0,DEFAULTS)
        history = []
        for i in range(1800):
            b.t += .02
            if fault=='SW1' and d.pwm!=(0,0):
                b.key=True
                with self.assertRaises(RuntimeError):
                    d.sample()
                self.assertFalse(d.armed)
                return
            _,yaw,_ = d.sample()
            if not history or history[-1]!=q.state:
                history.append(q.state)
            hit = fault=='jam' and q.state=='CLOSE' and b.t-q.since>.25 and not q.retries
            imu = dict(gyro_xyz=(0,0,0),gyro_stamp=b.t,
                       accel_xyz=(.105,0,.995) if hit else (0,0,1),accel_stamp=b.t)
            if i%2==0:
                if q.mode=='FAR':
                    f = dict(FAR,bottom=270 if q.pulses else 240)
                elif q.mode=='NEAR':
                    f = dict(NEAR)
                    if q.pulses==1:
                        f.update(pocket='ENTERING',bottom=350,ready=False)
                elif q.mode=='CHECK':
                    f = dict(mode='CHECK',cx=307,bottom=462,inside=True)
                    if fault=='empty' and not q.retries:
                        f.update(inside=False,error='EMPTY')
                else:
                    f = dict(mode='WAIT')
                f['stamp']=b.t
            cmd = q.step(b.t,yaw,f,imu,d.servo_done)
            d.apply(cmd)
            if q.result:
                break
        d.stop()
        self.assertNotEqual(fault,'SW1')
        self.assertEqual(q.result,'CLOSED_SINGLE',(history,q.note))
        self.assertEqual(b.pwm,(0,0))
        self.assertEqual(b.refs,[pulse('gate',120),pulse('gimbal',0)])
        self.assertEqual(history[:8],['COUNTDOWN','FLAT','LOOK','FIND','OPEN','DOWN','TAKE','ARM'])
        self.assertEqual(history.count('RESET_OPEN'),int(bool(fault)))
        if fault:
            self.assertIn('BACK',history)
            self.assertEqual(history.count('CLOSE'),2)

    def test_visual_follow_uses_one_nav_session_without_encoder(self):
        b = Board()
        cal = dict(driver_verified=True,servo=dict(gate='gate',gimbal='gimbal'),
                   encoder={s:dict(forward_ph_sign=1) for s in ('left','right')})
        d = Driver(b,b,cal,pulse,clock=lambda:b.t)
        for _ in range(260):
            b.t += .02
            d.sample()
        d.arm()
        self.q.enter('TAKE',b.t)
        outputs = []
        for i in range(145):
            b.t += .02
            _,yaw,_ = d.sample()
            if i%2==0:
                dx = 22 if i<50 else -23 if i<90 else 0
                f = dict(NEAR,stamp=b.t,cx=300+dx,dx=dx,bottom=161+i,
                         pocket='EMPTY',ready=False)
            cmd = self.q.step(b.t,yaw,f,{},d.servo_done)
            d.apply(cmd)
            if i>20:
                outputs.append(b.pwm)
        self.assertEqual(len(b.starts),1)
        self.assertTrue(all(min(pwm)>0 for pwm in outputs))
        for expected in ((26,22),(22,26),(22,22)):
            self.assertIn(expected,outputs)
        b.t += .02
        d.sample()
        d.apply(self.step(b.t,dict(f,bottom=350)))
        self.assertEqual(b.pwm,(0,0))
        d.stop()

    def test_driver_whole_pick(self):
        self.simulate()

    def test_sw1(self):
        self.simulate('SW1')

    def test_jam_then_retry(self):
        self.simulate('jam')

    def test_empty_then_retry(self):
        self.simulate('empty')


if __name__=='__main__':
    unittest.main()

