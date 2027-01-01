import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import mujoco as mj
from b3.env import Rescue
from b3.rules import Judge,zone,violation
from b3.field import strips,layout,goal,start
from b3.cad import group
from b3 import v03

class JudgeTests(unittest.TestCase):
    def test_grid(self):
        items=layout()
        self.assertEqual(len(list(strips())),24)
        self.assertEqual([sum(i.kind==k for i in items) for k in ['green','orange','danger','black']],[8,4,4,4])
        self.assertEqual(len({(i.x,i.y) for i in items}),20)
        self.assertEqual(goal('red','orange'),(.155,1.32))
        self.assertEqual(goal('blue','green'),(.155,-1.32))
    def test_violation(self):
        self.assertEqual(violation(['green','green'],True),'first_trip')
        self.assertEqual(violation(['black'],True),'first_trip')
        self.assertEqual(violation(['green']*4,False),'overload')
        self.assertEqual(violation(['orange','green'],False),'mixed_casualty')
        self.assertIsNone(violation(['orange'],False))
        self.assertIsNone(violation(['black','green','green'],False))
    def test_delivery(self):
        j=Judge('red');b=(-.22,1.21,-.18,1.25)
        for _ in range(3):j.check({0:('green',b,True)},(0,0,0,0),set(),.05)
        self.assertTrue(j.first);j.check({0:('green',b,False)},(0,0,0,0),set(),.05)
        self.assertEqual(j.score,0)
        for _ in range(4):j.check({0:('green',b,True)},(0,0,0,0),set(),.05)
        self.assertEqual(j.score,5);self.assertFalse(j.first)
        self.assertEqual(j.reason,'cleared')
    def test_danger(self):
        j=Judge('blue')
        j.check({0:('danger',(.07,1.128,.11,1.168),False)},(0,0,0,0),set(),.05)
        self.assertEqual(j.reason,'danger_zone')
    def test_enemy_and_wrong(self):
        j=Judge('red');j.first=False;j.score=20
        for _ in range(3):j.check({0:('orange',(0,0,.04,.08),True)},(.03,-1.2,.08,-1.12),set(),.05)
        self.assertEqual(j.score,15)
        r=j.check({0:('orange',(-.13,1.15,-.09,1.23),False)},(0,0,0,0),set(),.05)
        self.assertEqual(j.score,5);self.assertEqual(r,[0])
    def test_cad(self):
        self.assertEqual(group('70mm.stp-1',-400),'frontL')
        self.assertEqual(group('User Library-lunzi-1',-160),'rearR')
        self.assertEqual(group('抓取框-1',0),'gate')

class PhysicsTests(unittest.TestCase):
    @unittest.skipIf(v03.ACTIVE, "legacy teacher delivery fixture is not valid for the deployed V07R20 model")
    def test_legacy_teacher_delivery(self):
        for team in ['red','blue']:
            e=Rescue('solo',team=team)
            o,i=e.reset(seed=123);self.assertTrue(e.observation_space.contains(o))
            self.assertAlmostEqual(e.m.body_subtreemass[e.car],1.295,places=4)
            for k in range(140):
                o,r,t,tr,i=e.step(e.driver())
                if t or tr:break
            self.assertEqual(i['score'],5,i);self.assertEqual(i['reason'],'cleared')
            e.reset(seed=123)
            self.assertEqual(e.judge.score,0)
            self.assertEqual(e.m.body_gravcomp[e.bids[0]],0)
            e.close()
    @unittest.skipUnless(v03.ACTIVE, "V07R20-specific validation")
    def test_current_vehicle_mass_and_motion(self):
        for team in ("red","blue"):
            e=Rescue("solo",team=team)
            try:
                o,_=e.reset(seed=123)
                self.assertTrue(e.observation_space.contains(o))
                # W05 base 1.25 kg + CAD-estimated V07R20 gate mass.
                self.assertAlmostEqual(e.m.body_subtreemass[e.car],1.25+0.03145591738173493,places=5)
                start=e.d.xpos[e.car,:2].copy()
                for _ in range(16):
                    e.step([.55,.55,1.])
                self.assertGreater(np.linalg.norm(e.d.xpos[e.car,:2]-start),.01)
                self.assertTrue(np.isfinite(e.d.qpos).all())
                e.reset(seed=123)
                self.assertEqual(e.judge.score,0)
                self.assertEqual(e.m.body_gravcomp[e.bids[0]],0)
            finally:e.close()

    def test_match(self):
        e=Rescue('match',spawn=1,team='red')
        o,i=e.reset(seed=1)
        self.assertEqual(e.m.nu,6)
        for _ in range(42):
            o,r,t,tr,i=e.step([.73,.73,.97])
        self.assertGreater(i['bump_steps'],0)
        self.assertTrue(np.isfinite(e.d.qpos).all());e.close()
    def test_timeout(self):
        e=Rescue('solo')
        e.reset(seed=23)
        for _ in range(305):
            o,r,t,tr,i=e.step([0,0,.95])
            if t or tr:break
        self.assertEqual(i['reason'],'stationary')
    def test_trunc(self):
        e=Rescue('solo',max_seconds=.1)
        e.reset(seed=12);e.step([0,0,0])
        self.assertTrue(e.step([0,0,0])[3])

if __name__=='__main__':unittest.main()

