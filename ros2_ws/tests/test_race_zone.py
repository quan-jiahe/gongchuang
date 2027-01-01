"""Offline color-board fixtures. Pixel dimensions are test data only."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'/'b3_robot'))
from b3_robot.race_zone import locate_zones
from b3_robot.race import blank_profile


def box(rect, kind='green', state='single', pocket=False):
    return dict(kind=kind, confidence=.8, xyxy=rect,
                adhesion={'state':state}, in_pocket=pocket)


class ZoneWithoutCalibration(unittest.TestCase):
    def test_unknown(self):
        self.assertEqual(locate_zones(None, [], blank_profile()['zone']),{})


@unittest.skipUnless(importlib.util.find_spec('cv2') and importlib.util.find_spec('numpy'),
                     'Use detector venv for image tests')
class ZoneTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(red=[[[0,100,70],[7,255,255]],[[172,100,70],[179,255,255]]],
                        blue=[[[100,100,70],[120,255,255]]],
                        purple=[[[134,100,50],[155,255,255]]],
                        black=[[[0,0,0],[179,255,40]]],min_area=800,
                        divider_fraction=.75,lip_fraction=.65,level_px=4,
                        release_y=300,align_px=10,inset_px=5)

    def photo(self,hue=0,shift=0,divider=True,lip=True):
        import cv2
        import numpy as np
        img = np.full((480,640,3),(0,0,180),dtype=np.uint8)
        img[160:260,170:310]=(hue,240,210)
        img[160+shift:260+shift,322:462]=(hue,240,210)
        if divider:
            img[160:260,310:322]=(0,0,20)
        if lip:
            img[260:278,170:310]=(145,230,200)
            img[260+shift:278+shift,322:462]=(145,230,200)
        return cv2.cvtColor(img,cv2.COLOR_HSV2BGR)

    def read(self,*boxes,**kwargs):
        result = locate_zones(self.photo(**kwargs),list(boxes),self.cfg)
        json.dumps(result,allow_nan=False)
        return result

    def test_both_teams_left_material(self):
        for hue,team in ((0,'red'),(177,'red'),(113,'blue')):
            zones = self.read(hue=hue)
            self.assertEqual(list(zones),[team])
            self.assertEqual(zones[team],dict(dx=-80,lip_y=260,level=True,
                                              blocked=False,inside=0,delivered=False))

    def test_incomplete_evidence(self):
        self.assertEqual(self.read(divider=False),{})
        self.assertEqual(self.read(lip=False),{})
        self.assertFalse(self.read(shift=15)['red']['level'])
        self.cfg['black']=None
        self.assertEqual(self.read(),{})

    def test_entire_item_after_withdrawal(self):
        one = box([201,182,241,222])
        self.assertTrue(self.read(one)['red']['delivered'])
        self.assertFalse(self.read(one,shift=15)['red']['delivered'])
        for other in (box([280,182,320,222]),box([201,216,241,256]),
                      box([205,245,245,285]),box([360,180,400,220])):
            z = self.read(other)['red']
            self.assertEqual(z['inside'],0)
            self.assertFalse(z['delivered'])
        two = self.read(one,box([250,182,290,222]))['red']
        self.assertEqual(two['inside'],2)
        self.assertFalse(two['delivered'])
        one['adhesion']['bounds']=[201,182,241,261]
        self.assertFalse(self.read(one)['red']['delivered'])
        del one['adhesion']['bounds']
        one['adhesion']['state']='suspect'
        self.assertFalse(self.read(one)['red']['delivered'])

    def test_pocket_crossing_and_side_obstacles(self):
        carried = box([298,390,340,435],pocket=True)
        self.assertFalse(self.read(carried)['red']['blocked'])
        self.assertFalse(self.read(box([218,233,258,275]))['red']['blocked'])
        for kind in ('black','orange','danger','green'):
            self.assertTrue(self.read(carried,box([243,295,284,330],kind))['red']['blocked'])
        self.assertFalse(self.read(carried,box([490,295,530,330],'danger'))['red']['blocked'])


if __name__=='__main__':
    unittest.main()
