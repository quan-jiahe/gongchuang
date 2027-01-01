import json
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from black_cv import BlackCV,paint_candidates
from black_search import BlackSearch as BlackSearchV2, aligned_bar


class BlackSearch(unittest.TestCase):
    model=BlackCV

    def setUp(self):
        self.detector=self.model()
        self.image=np.full((480,640,3),170,np.uint8)
        self.box=dict(kind='black',confidence=.23,xyxy=[284,225,317,264])

    def triangle(self,color=(10,10,10)):
        cv2.fillConvexPoly(self.image,np.array([[300,225],[284,263],[316,263]],np.int32),color)

    def test_independent_and_deduplicated(self):
        self.triangle()
        raw=self.image.copy()
        extra=self.detector.detect(self.image,[])
        self.assertEqual([q['source'] for q in extra],['opencv'])
        self.assertTrue(np.array_equal(self.image,raw))
        self.assertEqual(self.detector.detect(self.image,[dict(self.box,confidence=.55)]),[])
        self.assertEqual(self.detector.detect(self.image,[dict(self.box,kind='danger')]),[])
        other=self.detector.detect(self.image,[],[self.box,self.box])
        self.assertEqual([q['source'] for q in other],['yolo+opencv'])
        self.assertNotIn('confidence',other[0])
        json.dumps(other,allow_nan=False)
        paint_candidates(self.image,extra)
        self.assertFalse(np.array_equal(self.image,raw))

    def test_only_weak_black_and_reject_saturated_face(self):
        weak=[self.box,dict(self.box,kind='orange'),dict(self.box,confidence=.19)]
        self.assertEqual([q['source'] for q in self.detector.detect(self.image,[],weak)],['yolo-low'])
        self.assertEqual(self.detector.detect(self.image[:400],[],weak),[])
        self.triangle((47,88,30))
        self.assertEqual(self.detector.detect(self.image,[],weak),[])

    def test_empty_rim_bar_and_square(self):
        self.assertEqual(self.detector.detect(self.image,[]),[])
        self.image[175:321,310:324]=0
        self.image[235:267,184:216]=5
        cv2.polylines(self.image,[np.array([[5,463],[290,386],[625,460]])],False,(15,15,15),24)
        self.assertEqual(self.detector.detect(self.image,[]),[])


class BlackV2Tests(BlackSearch):
    model=BlackSearchV2

    def test_divider_and_triangle(self):
        self.triangle()
        self.assertFalse(aligned_bar(self.image,self.box['xyxy']))
        self.image[125:381,295:310]=10
        self.assertTrue(aligned_bar(self.image,self.box['xyxy']))


if __name__=='__main__':
    unittest.main()
