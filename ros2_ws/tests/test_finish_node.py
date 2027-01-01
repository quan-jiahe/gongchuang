"""Run the ROS entry loop on a fake executor, a delayed camera and simulated F407."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

from check_finish import settings, fixture, Match, clear, STOP
from test_race_driver import Board,pulse
from b3_robot import race_node as node
from b3_robot.race_driver import Driver


class Bench(Board):
    def frame(self,op,*args):
        if op!=0x1d:
            return super().frame(op)
        key=4 if 5.8<self.t<6.0 else 8 if 6.3<self.t<6.5 or 6.7<self.t<6.9 else 0
        return 0xb305,key,args[1],args[3]


class VirtualNode:
    def __init__(self,match):
        self.board=Bench()
        self.scene=Match()
        self.packets=[]
        self.machine=None
        self.match=match
        self.next_frame=0.
        self.stopped=False

    def create_subscription(self,typ,topic,callback,depth):
        assert topic=='/b3/detections'
        self.callback=callback

    def create_publisher(self,typ,topic,depth):
        assert topic=='/b3/race_state'
        return Obj(publish=lambda data:self.packets.append(json.loads(data.data)))

    def create_service(self,typ,topic,callback):
        assert topic=='/b3/stop'
        self.cancel=callback

    def attach(self,board,*args):
        self.driver.board=board
        return self.driver

    def create_machine(self,*args):
        from b3_robot.continuous import Continuous
        assert not self.machine
        self.machine=Continuous(*args)
        return self.machine

    def spin_once(self,timeout_sec):
        t=self.board.t
        if t>=self.next_frame:
            self.next_frame=t+.095
            frame=self.scene.sample(self.machine,t-.045) if self.machine else dict(
                pose=[120,90],pile=dict(hit=False),calibrated=True,pocket='empty',safety=clear())
            # The first packets are from the old profile. They cannot arm a run.
            frame.update(profile='match' if self.match and t>5.1 else 'old')
            self.callback(Obj(data=json.dumps(dict(stamp=t-.045,race=frame))))
        if self.machine and len(self.machine.history)>=2:
            self.stopped=self.cancel(None,Obj()).success

    def sleep(self,dt):
        if self.machine:
            for role,angle in self.driver._completed.items():
                self.scene.pose[role]=angle
            cmd=('drive',*self.driver.pwm) if any(self.driver.pwm) else STOP
            self.board.gz=self.scene.apply(self.machine.state,cmd)
        self.board.t+=dt

    def run(self,spin=False,rush=False):
        executor=Obj(add_node=lambda n:None,spin_once=self.spin_once,shutdown=lambda:None)
        ros=Obj(init=lambda **kw:None,create_node=lambda name:self,
                ok=lambda:self.board.t<(65 if self.match else 8),shutdown=lambda:None)
        fake_modules={
            'rclpy':ros,'rclpy.executors':Obj(SingleThreadedExecutor=lambda:executor),
            'std_msgs.msg':Obj(String=Obj),'std_srvs.srv':Obj(Trigger=object),
            'b3_robot.perception':Obj(Perception=lambda:Obj(sock=Obj(close=lambda:None),
                                                          destroy_node=lambda:None))}
        clock=Obj(monotonic=lambda:self.board.t,sleep=self.sleep,time_ns=lambda:42)
        cal=dict(driver_verified=True,servo=dict(gate='gate',gimbal='gimbal'),
                 encoder={s:dict(forward_ph_sign=1) for s in ('left','right')})
        self.driver=Driver(self.board,self.board,cal,pulse,clock.monotonic)
        with patch.dict(sys.modules,fake_modules),patch.multiple(node,time=clock,
                Driver=self.attach,Continuous=self.create_machine,
                full_fingerprint=lambda cfg:'match'),contextlib.redirect_stdout(io.StringIO()):
            if rush:
                node.run(self.board,self.board,cal,pulse,node.trial_profile('rush','2'),'rush')
            elif spin:
                node.run(self.board,self.board,cal,pulse,node.trial_profile('spin','30'),'spin')
            else:
                node.run(self.board,self.board,cal,pulse,fixture(),None,settings())

    def destroy_node(self):
        pass


class Entry(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir,Path.cwd())
        os.chdir(tmp.name)

    def test_rejected_profile_no_drive(self):
        bench=VirtualNode(False)
        bench.run()
        self.assertIsNone(bench.machine)
        self.assertFalse(bench.board.starts)
        self.assertEqual(bench.packets[-1]['state'],'WAIT_CAMERA')

    def test_spin_shock_ends_run(self):
        bench=VirtualNode(True)
        gyro=bench.board.gyro
        def hit():
            xyz,age=gyro()
            if bench.machine and bench.machine.state=='SPIN' and any(bench.board.pwm):
                xyz[0]=85.
            return xyz,age
        bench.board.gyro=hit
        bench.run()
        self.assertEqual(bench.machine.trace[-2:],['SPIN','SPIN_SHOCK'])
        self.assertEqual(bench.board.pwm,(0,0))
        self.assertFalse(bench.driver.armed)
        self.assertEqual(bench.packets[-1]['spin_shock']['cause'],'xy_shock')
        self.assertEqual(bench.packets[-1]['finish_reason'],'spin_shock')
        with Path('finish-42.csv').open(encoding='utf8',newline='') as file:
            last=list(csv.DictReader(file))[-1]
        self.assertEqual((last['state'],last['left_pwm'],last['right_pwm']),('SPIN_SHOCK','0','0'))

    def test_visual_rush_trial(self):
        bench=VirtualNode(True)
        def camera(timeout_sec):
            t=bench.board.t
            if t>=bench.next_frame:
                bench.next_frame=t+.05
                bench.callback(Obj(data=json.dumps(dict(stamp=t-.03,pile=dict(hit=t>=7.3)))))
        bench.spin_once=camera
        bench.run(rush=True)
        self.assertEqual(bench.packets[-1]['state'],'TRIAL_END')
        self.assertEqual(bench.packets[-1]['pile_hits'],3)
        self.assertEqual(bench.board.pwm,(0,0))
        self.assertTrue(7.4<=bench.board.t<7.6)
        self.assertEqual(len(bench.board.starts),1)

    def simulate_spin(self,hit):
        bench=VirtualNode(True)
        bench.spin_once=lambda timeout_sec:None
        def move(dt):
            board=bench.board
            board.t+=dt
            board.gz=160 if any(board.pwm) and not (hit and board.t>7.1) else 0
        bench.sleep=move
        bench.run(spin=True)
        self.assertEqual(bench.board.pwm,(0,0))
        self.assertEqual(len(bench.board.starts),1)
        return bench.packets[-1]

    def test_spin_trial_hit(self):
        last=self.simulate_spin(True)
        self.assertEqual(last['state'],'SPIN_SHOCK')
        self.assertEqual(last['spin_shock']['cause'],'yaw_drop')
        self.assertLess(last['yaw'],360)

    def test_spin_trial_clean(self):
        last=self.simulate_spin(False)
        self.assertEqual(last['state'],'TRIAL_END')
        self.assertGreaterEqual(last['yaw'],360)

    def test_spin_gyro(self):
        sensor=node.SpinShock()
        def step(t,z,pwm=(-30,30)):
            return sensor.sample(t,(0,0,z),pwm)
        self.assertIsNone(step(0,0))
        self.assertIsNone(step(.02,165))
        self.assertIsNone(step(.02,0))
        self.assertIsNone(step(.04,175))
        self.assertEqual(step(.06,55)['cause'],'yaw_drop')
        self.assertIsNone(step(.08,0,(0,0)))
        self.assertIsNone(step(.10,60))
        self.assertEqual(step(.12,5)['cause'],'yaw_bounce')
        self.assertIsNone(step(.24,190))
        self.assertIsNone(step(.26,0,(0,0)))

    def test_two_trips_and_stop(self):
        bench=VirtualNode(True)
        bench.run()
        self.assertTrue(bench.stopped,bench.machine.trace if bench.machine else bench.packets[-1])
        self.assertEqual(bench.machine.team,'blue')
        self.assertEqual(bench.packets[-1]['trips'],2)
        self.assertEqual(bench.board.pwm,(0,0))
        with Path('finish-42.csv').open(encoding='utf8',newline='') as file:
            log=list(csv.DictReader(file))
        self.assertEqual(json.loads(log[-1]['match'])['trips'],2)
        self.assertEqual(len([row for row in log if row.get(None)]),0)


if __name__=='__main__':
    unittest.main()
