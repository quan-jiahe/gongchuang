import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import vision
from range_trial import classify, parse
from range_order import estimate


def detection(x,b,kind='green'):
    return dict(xyxy=[x,b-28,x+25,b],kind=kind,confidence=.9)


class RangeTrial(unittest.TestCase):
    def test_scoring(self):
        left,right=detection(220,300),detection(400,220)
        def score(boxes,which='left'):
            order=estimate(boxes,640,480,None,2,2.03)
            return classify(order,boxes,which,('green','green'))
        self.assertEqual(score([right,left]),'correct')
        self.assertEqual(score([right,left],'right'),'reversed')
        self.assertEqual(score([right,left],'same'),'split')
        self.assertEqual(score([right,detection(220,222)],'same'),'tied')
        self.assertEqual(score([detection(150,220),left]),'ambiguous')
        self.assertEqual(score([right]),'missing')
        self.assertEqual(score([right,left,right]),'extra')
        self.assertEqual(score([right,detection(0,222)]),'skipped')
        self.assertEqual(score([right,detection(220,222,'black')]),'class_mismatch')
        self.assertEqual(parse(['left','50','black','orange']).kinds,('black','orange'))

    def test_timed_preview_and_archive(self):
        trial=parse(['left'])
        clock=Obj(now=0.)
        green=Obj(value='green')
        left=Obj(x1=180,y1=265,x2=210,y2=300,block=green,confidence=.9)
        right=Obj(x1=420,y1=205,x2=450,y2=230,block=green,confidence=.9)
        def paint(im,*args):
            im[:]=0
        detector=Obj(cv2=cv2,paint=paint)
        def run():
            for i in range(301):
                clock.now=i/25
                frame=np.full((480,640,3),128,np.uint8)
                detector.paint(frame,[right,left] if i%5 else [right],25.,40.)
        detector.main=run
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(Path,'home',return_value=Path(tmp)),
              patch.dict(sys.modules,{'b3_480_window':detector}),
              patch.dict(os.environ,B3_INTRINSICS=''),
              patch.object(vision,'time',Obj(monotonic=lambda:clock.now)),
              patch.object(vision,'CameraLog') as log,
              patch.object(vision,'socket') as sock):
            with self.assertRaises(KeyboardInterrupt):
                vision.main(trial=trial)
            sock.socket.assert_not_called()
            log.assert_not_called()
            self.assertIs(detector.paint,paint)
            with zipfile.ZipFile(next(Path(tmp).glob('B3-range-*.zip'))) as z:
                summary=json.loads(z.read('summary.json'))
                self.assertEqual(summary['counts'],dict(correct=200,missing=50))
                self.assertEqual(summary['all_frame_hit_fraction'],.8)
                self.assertEqual(summary['preview_fps'],25.)
                self.assertTrue(summary['complete'])
                self.assertEqual(len(z.read('frames.jsonl').splitlines()),250)
                jpgs=[p for p in z.namelist() if p.endswith('.jpg')]
                self.assertEqual(len(jpgs),2)
                self.assertEqual(cv2.imdecode(np.frombuffer(z.read(jpgs[0]),np.uint8),1).mean(),128.)

    def test_interrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            trial=parse(['same'])
            trial.add(1.,None,None)
            with zipfile.ZipFile(trial.save(Path(tmp))) as z:
                report=json.loads(z.read('summary.json'))
                self.assertIsNone(report['all_frame_hit_fraction'])
                self.assertFalse(report['complete'])


if __name__=='__main__':
    unittest.main()
