"""No devices. Exercise uncalibrated fallbacks and synthetic OpenCV observations."""
from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'b3_robot'))
sys.path.insert(0, str(ROOT))
from b3_robot.green_check import analyze, blank_config


def box(x=90, r=130, kind='green', confidence=.85):
    return dict(xyxy=[x,200,r,240],kind=kind,confidence=confidence)


class EmptyConfig(unittest.TestCase):
    def test_no_fake_defaults_no_opencv_required(self):
        self.assertTrue(all(v is None for v in blank_config().values()))
        for profile in (None, {}, blank_config(), {'hsv_low': [255]}):
            result = analyze(None, [box(), box(kind='black')], profile)
            self.assertEqual(result[0]['state'],'unknown')
            self.assertIsNone(result[1])
        self.assertEqual(analyze(None, [], None), [])


@unittest.skipUnless(importlib.util.find_spec('cv2') and importlib.util.find_spec('numpy'),
                     'Camera processing requires Pi detector venv or Windows .venv-yolo')
class Vision(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.img = np.zeros((480,640,3),np.uint8)
        self.img[200:240,90:130,1] = 255
        self.c = dict(hsv_low=[55,125,100],hsv_high=[65,255,255],open_px=1,min_pixels=15,
                      pad_px=20,min_confidence=.5,area_ratio=[.7,1.3],aspect=[1,1.35],
                      min_fill=.8,canny=[20,80],max_seam=.02,reference_radius_px=60,
                      references=[dict(u=110,v=240,h1=120,h2=90,area_px=1600)])

    def observe(self,boxes=None,h1=120,h2=90):
        result = analyze(self.img, boxes or [box()], self.c, h1, h2)
        json.dumps(result, allow_nan=False)
        return result[0]

    def test_single_and_input_unchanged(self):
        old = self.img.copy()
        o = self.observe()
        self.assertEqual((o['state'],o['ratio'],o['area_px']),('single',1.,1600))
        self.assertTrue((self.img == old).all())

    def test_zero_angle_uses_only_zero_reference(self):
        self.c['references'][0]['h2'] = 0
        self.assertEqual(self.observe(h2=0)['state'],'single')
        self.assertEqual(self.observe(h2=10)['reason'],'no_reference')

    def test_partial_calibration_cannot_emit_single(self):
        for name in list(self.c):
            saved = self.c[name]
            self.c[name] = None
            self.assertEqual(self.observe()['state'],'unknown', name)
            self.c[name] = saved
        for h1,h2 in [(210,90),(120,10),(None,None)]:
            self.assertEqual(self.observe(h1=h1,h2=h2)['reason'],'no_reference')
        self.c['references'][0]['u'] = 400
        self.assertEqual(self.observe()['state'],'unknown')

    def test_two_touching_when_yolo_covers_only_one(self):
        self.img[200:240,130:170,1] = 255
        self.assertEqual(self.observe()['reason'],'excess_area')
        self.assertEqual(self.observe([box(90,170)])['state'],'suspect')
        both = analyze(self.img, [box(),box(130,170)], self.c,120,90)
        self.assertTrue(all(o['reason']=='shared_component' for o in both))
        self.assertEqual(self.observe([box(),box(130,170)],h1=None)['state'],'unknown')

    def test_mixed_and_low_confidence(self):
        self.assertEqual(self.observe([box(),box(118,160,'black')])['reason'],'other_color')
        self.assertEqual(self.observe([box(confidence=.1)])['reason'],'low_confidence')
        self.assertEqual(self.observe([box(0)])['reason'],'truncated')
        self.assertEqual(self.observe([box(-1)])['state'],'unknown')

    def test_missing_fragments_neighbors_and_opening(self):
        self.img[200:240,140:180,1] = 255
        o = self.observe()
        self.assertEqual(o['neighbors'],[[140,200,180,240]])
        self.assertEqual(o['area_px'],1600)
        self.assertEqual(self.observe([box(90,180)])['reason'],'fragmented')
        self.img[214,130:140,1] = 255
        self.c['open_px'] = 3
        self.assertEqual(self.observe()['reason'],'split_after_open')
        self.img[:] = 0
        self.assertEqual(self.observe()['reason'],'no_green')

    def test_edges_shape_and_shadow(self):
        self.img[200:240,110:130,1] = 110
        self.assertEqual(self.observe()['reason'],'seam')
        self.img[:]=0
        self.img[200:220,90:170,1] = 255
        self.assertEqual(self.observe()['reason'],'shape')
        self.img[200:220,110:170,1] = 0
        self.assertEqual(self.observe()['reason'],'too_small')

    def test_optional_watershed_does_not_authorize(self):
        self.img[200:240,140:180,1] = 255
        self.img[214:217,130:140,1] = 255
        self.c['watershed_peak_ratio'] = .65
        o = self.observe()
        self.assertEqual(o['state'],'suspect')
        self.assertEqual(len(o['split_area_px']),2)

    def test_offline_reference_from_csv(self):
        import cv2
        from green_demo import fit, sample
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            path = d/'singles.csv'
            (d/'single.png').write_bytes(cv2.imencode('.png',self.img)[1].tobytes())
            path.write_text('image,h1,h2,slot,x1,y1,x2,y2\nsingle.png,120,90,A,90,200,130,240\n',
                            encoding='utf-8-sig')
            self.assertEqual(sample(self.img,[95,205,120,220])['p50'], [60,255,255])
            self.c['references'] = None
            self.c = fit(path,self.c)
            self.assertEqual(self.observe()['state'],'single')
            self.assertEqual(self.c['references'][0]['area_range'], [1600,1600])


if __name__=='__main__':
    unittest.main()
