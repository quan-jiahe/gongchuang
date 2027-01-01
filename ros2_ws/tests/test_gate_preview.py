"""Synthetic 640x480 fixtures derived from the user's near-view screenshot."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gate_preview import GatePreview,measure

GREEN=(53,111,5)
FACE=(27,46,5)
DARK=(35,23,22)


def scene():
    a=np.full((480,640,3),185,np.uint8)
    cv2.polylines(a,[np.array([(0,117),(211,20),(639,166)])],False,DARK,54)
    for pts in [[(0,445),(23,339),(104,322),(119,354),(65,479),(0,479)],
                [(500,325),(630,355),(639,479),(551,479),(485,351)]]:
        cv2.fillConvexPoly(a,np.array(pts),DARK)
    # The distant row is irrelevant to closure.
    cv2.rectangle(a,(194,96),(249,149),GREEN,-1)
    cv2.rectangle(a,(316,105),(363,152),(0,80,208),-1)
    return a


def single(dx=0,dy=0):
    a=scene()
    for pts,c in [([(173,395),(343,405),(327,492),(202,492)],FACE),
                  ([(222,274),(341,277),(343,405),(173,395)],GREEN)]:
        cv2.fillConvexPoly(a,np.array(pts)+[dx,dy],c)
    return a


def box(rect,kind='green'):
    return dict(kind=kind,confidence=.85,xyxy=rect)


def burst(p,a,start=0,boxes=(),n=12):
    for k in range(n):
        t=start+k*.05
        obs=p.update(a,boxes,t,t+.04)
    return obs


class GateTest(unittest.TestCase):
    def test_near_orange_is_not_a_second_green(self):
        a=scene()
        cv2.fillConvexPoly(a,np.array([(245,301),(376,301),(445,479),(225,479)]),GREEN)
        a[180:300,260:359]=(0,83,230)
        for boxes in [[],[box((245,164,372,300),'orange')]]:
            o=burst(GatePreview(),a,boxes=boxes)
            self.assertEqual((o['pocket'],o['reason']),('BLOCKED','ORANGE'))
            self.assertFalse(o['ready'] or o['locked'])
        a[:300]=scene()[:300]
        o=burst(GatePreview(),a)
        self.assertEqual(o['reason'],'WIDE NEAR')
        self.assertFalse(o['ready'] or o['locked'])

    def test_current_and_past_risk(self):
        a=scene()
        a[216:325,242:360]=GREEN
        a[310:,224:438]=GREEN
        p=GatePreview()
        o=burst(p,a,boxes=[box((242,216,360,325))])
        self.assertEqual(o['reason'],'LONG GREEN')
        o=burst(p,single(),1.,[box((245,164,372,300),'orange')])
        self.assertEqual((o['reason'],o['lock_reason']),('ORANGE','LONG GREEN'))
        self.assertTrue(o['locked'])
        self.assertIsNone(burst(p,scene(),2.)['lock_reason'])

    def test_dark_front_and_separate_obstacle(self):
        a=scene()
        a[178:288,253:386]=GREEN
        a[288:370,265:374]=(10,24,9)
        o=burst(GatePreview(),a)
        self.assertEqual(o['pocket'],'ENTERING')
        self.assertFalse(o['ready'] or o['locked'])
        a[312:382,154:218]=DARK
        self.assertEqual(measure(a,[])['pocket'],'BLOCKED')

    def test_open_outer_full_and_down(self):
        # The farthest confirmed entry has a dark vertical face. Reserve
        # READY for a deeper position even when this frame is stable.
        a=scene()
        a[246:356,250:390]=GREEN
        a[356:430,250:390]=(10,22,6)
        o=burst(GatePreview(),a)
        self.assertEqual(o['pocket'],'LIMIT')
        self.assertFalse(o['ready'])
        a=scene()
        cv2.fillConvexPoly(a,np.array([(248,340),(400,340),(438,479),(221,479)]),GREEN)
        p=GatePreview()
        o=burst(p,a)
        self.assertTrue(o['ready'],o)
        self.assertEqual(o['reason'],'FULL')
        a[:180]=175
        cv2.polylines(a,[np.array([(0,342),(292,260),(639,340)])],False,DARK,40)
        o=burst(p,a,.6)
        self.assertEqual(o['pocket'],'DOWN')
        self.assertFalse(o['ready'])

    def test_double_at_new_full_depth(self):
        for y in (186,244,290):
            a=scene()
            a[y:340,248:397]=GREEN
            a[340:,216:432]=GREEN
            p=GatePreview()
            o=burst(p,a,boxes=[box((216,y,432,480))])
            self.assertTrue(o['locked'],o)
            a[:340]=scene()[:340]
            self.assertFalse(burst(p,a,1.)['ready'])

    def test_approach(self):
        p=GatePreview()
        for k in range(10):
            t=k*.05
            a=single(40,-90+k*10)
            obs=p.update(a,[],t,t+.035)
            self.assertFalse(obs['ready'] or obs['locked'],obs)
        self.assertTrue(burst(p,single(40),.5)['ready'])

    def test_reference(self):
        for boxes in [[],[box((181,269,345,469))],[box((185,431,345,479))]]:
            p=GatePreview()
            self.assertFalse(burst(p,single(),boxes=boxes,n=4)['ready'])
            o=burst(p,single(),.2,boxes)
            self.assertEqual(o['pocket'],'SINGLE')
            self.assertTrue(o['ready'],o)
        self.assertTrue(burst(GatePreview(),single(46))['ready'])

    def test_pose_and_position(self):
        for image in [scene(),single(dy=-44),single(dy=30),single(110),
                      single()[:240],np.zeros_like(scene())]:
            self.assertFalse(burst(GatePreview(),image)['ready'])
        self.assertEqual(measure(scene(),[])['pocket'],'EMPTY')
        self.assertEqual(measure(single(dy=-50),[])['pocket'],'ENTERING')
        a=single()
        a[:170]=177
        self.assertEqual(measure(a,[])['reason'],'CHECK POSE')

    def test_touching_and_hidden(self):
        for gap in (-8,0,10,26):
            a=single()
            cv2.rectangle(a,(218,185),(337,274-gap),GREEN,-1)
            for boxes in [[],[box((170,184,344,479))],
                          [box((173,274,343,479)),box((218,185,337,274))]]:
                p=GatePreview()
                o=burst(p,a,boxes=boxes)
                self.assertEqual(o['pocket'],'MULTIPLE',o)
                self.assertTrue(o['locked'])
                # Even a long delay and then apparently perfect singles can't clear it.
                self.assertFalse(burst(p,single(),3.)['ready'])
                self.assertTrue(burst(p,scene(),3.6,n=4)['locked'])
                self.assertFalse(burst(p,single(),3.8)['ready'])
                self.assertFalse(burst(p,scene(),4.5)['locked'])
                self.assertTrue(burst(p,single(),5.1)['ready'])

    def test_seam_width_and_box(self):
        a=single()
        a[331:336,211:341]=FACE
        self.assertEqual(measure(a,[])['reason'],'INNER SEAM')
        a=single()
        a[275:400,337:449]=GREEN
        self.assertEqual(measure(a,[])['reason'],'TOO WIDE')
        for boxes in [[box((180,270,348,480)),box((218,179,338,278))],
                      [box((180,180,348,480))],[box((220,185,340,255))]]:
            self.assertTrue(burst(GatePreview(),single(),boxes=boxes)['locked'])

    def test_rear_remains_a_veto_with_other_obstacles(self):
        a=single()
        a[185:262,220:315]=GREEN
        p=GatePreview()
        self.assertTrue(burst(p,a,boxes=[box((340,190,430,249),'orange')])['locked'])
        self.assertFalse(burst(p,single(),.6)['ready'])

    def test_no_clear_on_blank_or_covered_frame(self):
        a=single()
        a[175:281,222:337]=GREEN
        p=GatePreview()
        self.assertTrue(burst(p,a)['locked'])
        self.assertTrue(burst(p,np.zeros_like(a),.6)['locked'])
        self.assertTrue(burst(p,single(),1.2)['locked'])

    def test_foreign_and_lost(self):
        for kind,color in [('orange',(0,90,235)),('black',DARK),('danger',(247,197,95))]:
            a=single()
            self.assertFalse(burst(GatePreview(),a,boxes=[box((231,180,291,279),kind)])['ready'])
            a[205:270,211:303]=color
            self.assertEqual(measure(a,[])['pocket'],'BLOCKED')
        a=single()
        a[390:430,390:440]=DARK
        self.assertEqual(measure(a,[])['pocket'],'BLOCKED')
        a=scene()
        self.assertNotEqual(measure(a,[box((228,278,366,477))])['pocket'],'EMPTY')

    def test_freshness_and_motion(self):
        p=GatePreview()
        self.assertTrue(burst(p,single())['ready'])
        for t,now in [(.55,.56),(.6,1.),(.6,.5),(1.2,1.21)]:
            self.assertFalse(p.update(single(),[],t,now)['ready'])
        for k in range(20):
            t=1.3+k*.05
            self.assertFalse(p.update(single(k%2*20),[],t,t+.05)['ready'])

    def test_adapter_local_only(self):
        import vision
        det=SimpleNamespace(paint=Mock())
        old=det.paint
        def run():
            a=single()
            raw=a.copy()
            det.paint(a,[],24,32)
            self.assertTrue(np.any(raw!=a))
        det.main=run
        with patch.dict(sys.modules,{'b3_480_window':det}),patch.dict(os.environ,
             B3_PILE_H2='gate'),patch.object(vision,'socket') as network,patch.object(
             vision,'CameraLog') as log:
            vision.main()
            network.socket.assert_not_called()
            log.assert_not_called()
            self.assertIs(det.paint,old)


if __name__=='__main__':
    unittest.main()
