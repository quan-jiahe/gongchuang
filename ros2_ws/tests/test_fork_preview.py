"""Read-only H2 0 degree fork and V guidance, with no camera or motion interface."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gate_map import builtin, paint_guidance, teach
from gate_preview import GatePreview, run

PAIR=ROOT/'records/gate-pixels/215244/06.png'
GREEN=(32,145,37)


def box(x,y,r,b,kind='green'):
    return dict(kind=kind,xyxy=[x,y,r,b],confidence=.89)


def scene(boxes=(),down=False):
    image=np.full((480,640,3),190,np.uint8)
    image[320:,:112]=image[320:,500:]=20
    bar=[(0,336),(290,266),(639,340)] if down else [(0,100),(225,10),(639,140)]
    cv2.polylines(image,[np.int32(bar)],False,(18,)*3,38)
    for hit in boxes:
        x,y,r,b=hit['xyxy']
        image[y:b,x:r]=GREEN
    return image


DEPTH=[box(134,280,284,448),box(154,172,270,274)]
SIDE=[box(166,282,305,440),box(305,282,444,440)]
OUTSIDE=[box(204,118,298,216),box(302,118,396,216)]


class TestForkPreview(unittest.TestCase):
    def setUp(self):
        self.pocket=builtin()

    def no_direction(self,obs):
        plan=obs.get('guidance') or {}
        self.assertIn(plan.get('mode'),(None,'HOLD'),obs)
        for field in ('fork','direction','aim'):
            self.assertNotIn(field,plan)

    def check_plan(self,image,boxes,mode,direction):
        before=image.copy()
        obs=GatePreview(self.pocket.observe).update(image,boxes,1.,1.03)
        self.assertFalse(obs['ready'])
        if obs['pocket']=='MULTIPLE':
            self.assertTrue(obs['locked'])
        plan=obs.get('guidance') or {}
        self.assertEqual((plan.get('mode'),plan.get('direction')),(mode,direction),obs)
        x,y=plan['aim']
        self.assertTrue(0<=x<640 and 0<=y<480)
        view=image.copy()
        paint_guidance(view,plan)
        self.assertTrue(np.any(view[y-12:y+13,x-12:x+13]!=before[y-12:y+13,x-12:x+13]))
        np.testing.assert_array_equal(image,before)
        json.dumps(obs,allow_nan=False)
        return plan

    @unittest.skipUnless(PAIR.is_file(),'raw trigger is not shipped to the Pi')
    def test_real_depth_pair_without_boxes_and_mirror(self):
        image=cv2.imdecode(np.frombuffer(PAIR.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        left=self.check_plan(image,[],'FORK','right')
        right=self.check_plan(cv2.flip(image,1),[],'FORK','left')
        self.assertEqual((left['fork'],right['fork']),('left','right'))
        x,y=left['aim']
        self.assertTrue(120<=x<=185 and 290<=y<=415,left)
        self.assertAlmostEqual(right['aim'][0],639-x,delta=12)
        self.assertAlmostEqual(right['aim'][1],y,delta=12)

    @unittest.skipUnless(PAIR.is_file(),'raw trigger is not shipped to the Pi')
    def test_tip_shift(self):
        image=cv2.imdecode(np.frombuffer(PAIR.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        original=self.pocket.observe(image,[])['guidance']
        for dx in (-15,0,15):
            for dy in (-15,0,15):
                moved=cv2.warpAffine(image,np.float32([[1,0,dx],[0,1,dy]]),(640,480),
                                     borderMode=cv2.BORDER_REPLICATE)
                plan=self.check_plan(moved,[],'FORK','right')
                self.assertEqual(plan['fork'],'left')
                for field in ('tip','aim'):
                    for i,shift in enumerate((dx,dy)):
                        self.assertAlmostEqual(plan[field][i],original[field][i]+shift,delta=10)

    def test_capture_keeps_raw_and_stores_guidance(self):
        image=scene(DEPTH)
        session=dict(takes=[],pre_s=1.5,post_s=2.)
        def read(cam,det,seq):
            return dict(image=image.copy(),boxes=DEPTH,read_ns=seq*100000000),None,None
        with tempfile.TemporaryDirectory() as tmp, patch('gate_map.read_frame',read), patch(
                'gate_map.time',SimpleNamespace(monotonic=lambda:.21)), patch.object(
                cv2,'namedWindow'),patch.object(cv2,'imshow') as display,patch.object(
                cv2,'setMouseCallback'),patch('gate_map.window_key',side_effect=[('\r',False),('q',True)]):
            root=Path(tmp)
            teach(SimpleNamespace(get=lambda key:0),None,root,session)
            directory=root/session['takes'][0]['name']
            frame=json.loads((directory/'take.json').read_text(encoding='utf8'))['frames'][0]
            plan=frame['gate']['guidance']
            self.assertEqual((plan['fork'],plan['direction']),('left','right'))
            raw=cv2.imdecode(np.frombuffer((directory/frame['file']).read_bytes(),np.uint8),1)
            np.testing.assert_array_equal(raw,image)
            x,y=plan['aim']
            self.assertFalse(np.array_equal(display.call_args_list[0].args[1][y,x],raw[y,x]))

    def test_live_detector_adapter(self):
        det=SimpleNamespace(paint=lambda *args:None)
        image=scene(DEPTH)
        det.main=lambda:det.paint(image,[],25,35)
        with patch('fork_preview.paint_guidance',wraps=paint_guidance) as overlay:
            run(det)
            self.assertEqual(overlay.call_args.args[1]['fork'],'left')

    def test_near_cube_contact_and_stale_frame(self):
        image=scene(DEPTH)
        plan=self.check_plan(image,DEPTH[::-1],'FORK','right')
        x,y=plan['aim']
        self.assertEqual(plan['fork'],'left')
        self.assertTrue(130<=x<=174 and 280<y<448,plan)
        preview=GatePreview(self.pocket.observe)
        self.assertTrue(preview.update(image,DEPTH,1.,1.03)['locked'])
        expired=preview.update(image,DEPTH,1.,1.36)
        self.assertEqual(expired['reason'],'STALE')
        self.no_direction(expired)
        empty=preview.update(scene(),[],1.4,1.42)
        self.assertTrue(empty['locked'])
        self.no_direction(empty)

    def test_side_pair_boxes_and_visible_seam(self):
        image=scene(SIDE)
        merged=[box(166,282,444,440)]
        for evidence in (SIDE[::-1],merged):
            with self.subTest(boxes=len(evidence)):
                if evidence==merged:
                    image[282:440,301:309]=(12,42,14)
                plan=self.check_plan(image,evidence,'V','outward')
                self.assertTrue(plan['reposition'])
                x,y=plan['aim']
                self.assertAlmostEqual(x,305,delta=10)
                self.assertTrue(400<=y<=447,plan)

    def test_lowered_gate_empty_only(self):
        image=scene(OUTSIDE,down=True)
        plan=self.check_plan(image,OUTSIDE,'V','outward')
        self.assertFalse(plan['reposition'])
        self.assertAlmostEqual(plan['aim'][0],300,delta=10)
        self.assertAlmostEqual(plan['aim'][1],216,delta=10)
        image[344:458,220:360]=GREEN
        self.no_direction(self.pocket.observe(image,OUTSIDE))

    def test_seam_vetoes_ready_even_with_single_area_and_one_box(self):
        merged=[box(192,288,410,434)]
        image=scene(merged)
        image[288:434,297:305]=(12,42,14)
        preview=GatePreview(self.pocket.observe)
        for j in range(12):
            obs=preview.update(image,merged,1+j*.05,1.03+j*.05)
            self.assertIsNone(obs['error'])  # ordinary count and single area passed
            self.assertEqual(obs['guidance']['mode'],'V')
            self.assertEqual(obs['pocket'],'MULTIPLE')
            self.assertTrue(obs['locked'])
            self.assertFalse(obs['ready'])

    def test_v_path_and_offset(self):
        image=scene(OUTSIDE)
        plan=self.check_plan(image,OUTSIDE,'V','outward')
        self.assertEqual(plan['dx'],plan['aim'][0]-plan['tip'][0])
        self.assertGreater(plan['dx'],0)
        self.assertEqual(plan['align'],'right')
        blocked=OUTSIDE+[box(282,218,326,246,'black')]
        self.no_direction(self.pocket.observe(image,blocked))
        image[218:246,282:326]=15
        self.no_direction(self.pocket.observe(image,OUTSIDE))

    def test_no_seam_or_duplicate_detection(self):
        single=[box(225,280,375,440)]
        merged=[box(166,282,444,440)]
        for boxes in ([],single,single*2,merged):
            with self.subTest(boxes=boxes):
                self.no_direction(self.pocket.observe(scene(boxes),boxes))
        self.no_direction(self.pocket.observe(scene(DEPTH,down=True),DEPTH))

    def test_no_clear_fork_advantage(self):
        middle=[box(226,280,376,448),box(246,172,362,274)]
        obs=self.pocket.observe(scene(middle),middle)
        self.assertEqual(obs['pocket'],'MULTIPLE')
        self.no_direction(obs)

    def test_v_under_bar_strip_is_not_a_load(self):
        pair=[box(188,182,390,244)]
        image=scene(pair,down=True)
        image[182:244,289:390]=(28,132,35)
        image[295:305,266:319]=GREEN
        plan=self.check_plan(image,pair,'V','outward')
        self.assertLessEqual(abs(plan['dx']),12)
        self.assertIsNone(plan['align'])
        image[330:450,212:376]=GREEN
        self.no_direction(self.pocket.observe(image,pair))

    def test_apart_stops_cues(self):
        pair=[box(115,182,236,255),box(354,182,469,255)]
        image=scene(pair,down=True)
        obs=self.pocket.observe(image,pair)
        plan=obs['guidance']
        self.assertEqual(plan['mode'],'APART')
        self.assertNotIn('direction',plan)
        self.assertNotIn('aim',plan)
        self.assertGreater(plan['gap_px'],90)
        blocked=self.pocket.observe(image,pair+[box(260,195,302,251,'black')])
        self.assertIsNone(blocked.get('guidance'))

    def test_long_green_needs_rear_evidence(self):
        from fork_preview import guidance
        from gate_map import masks
        image=scene()
        cv2.fillConvexPoly(image,np.int32([(154,204),(252,204),(263,465),(69,465)]),GREEN)
        self.assertIsNone(guidance(*masks(image),[]))
        plan=self.check_plan(image,[],'FORK','right')
        self.assertTrue(plan['outline'])
        self.assertIsNone(plan['seam_y'])

    def test_foreign_object_in_the_way(self):
        for kind in ('black','orange','danger'):
            with self.subTest(kind=kind):
                boxes=DEPTH+[box(304,326,400,427,kind)]
                self.no_direction(self.pocket.observe(scene(DEPTH),boxes))
        third=DEPTH+[box(297,312,400,420)]
        self.no_direction(self.pocket.observe(scene(third),third))

    def test_unlabelled_dark_obstacle(self):
        image=scene(DEPTH)
        image[330:370,300:340]=18
        self.no_direction(self.pocket.observe(image,DEPTH))
        # V separation needs a clear exit on both sides.
        for x in (134,446):
            image=scene(SIDE)
            image[318:378,x:x+30]=18
            self.no_direction(self.pocket.observe(image,SIDE))


if __name__=='__main__':
    unittest.main()
