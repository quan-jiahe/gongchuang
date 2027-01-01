"""Desktop-only planner and live adapter regression tests. No camera or GPIO."""
import json,os,sys,unittest
from unittest.mock import patch,Mock
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from range_order import estimate
from pick_plan import Preview,paint_plan,label


def box(x,y,kind='green'):
    return dict(kind=kind,xyxy=[x-20,y-40,x+20,y])


class PickTest(unittest.TestCase):
    def setUp(self):
        self.image=np.zeros((480,640,3),np.uint8)
        self.image[220:260,300:340]=(10,170,10)
        self.g=box(320,260)

    def plan(self,*others,preview=None,stamp=1,age=0,hints=()):
        boxes=[self.g,*others]
        order=estimate(boxes,640,480,50,stamp,stamp+age)
        rows,best=(preview or Preview()).update(cv2,self.image,boxes,order,hints)
        paint_plan(cv2,self.image.copy(),boxes,rows,best,1)
        return rows,best

    def test_neighbors(self):
        for x,side in [(260,'L'),(380,'R')]:
            rows,best=self.plan(box(x,260,'black'))
            self.assertEqual(label(best),'PEEL-'+side)
            self.assertLess(abs(best['aim'][0]-(320+x)/2),10)
        for others,expected in [
            ([box(360,260)],'PILE'),([box(320,230)],'REAR'),
            ([box(320,210)],'REAR'),([box(320,330)],'PILE'),
            ([box(260,260),box(380,260)],'PILE'),
            ([box(440,260,'danger')],'DANGER'),([box(320,260,'danger')],'DANGER')]:
            rows,best=self.plan(*others)
            self.assertEqual(rows[0]['state'],expected)
            self.assertIsNone(best)

    def test_veto(self):
        self.assertIsNone(self.plan(age=.4)[1])
        self.assertIsNone(self.plan(hints=[box(380,260,'black')])[1])
        self.image[:]=(0,255,255)
        self.assertEqual(self.plan()[0][0]['state'],'UNKNOWN')
        self.g=box(21,260)
        self.assertIsNone(self.plan()[1])

    def test_hold_and_expire(self):
        p=Preview()
        self.plan(box(320,230),preview=p)
        self.assertIsNone(self.plan(preview=p,stamp=1.1)[1])
        self.assertEqual(label(self.plan(preview=p,stamp=1.5)[1]),'ISO')

    def test_iso_priority(self):
        self.image[220:260,80:120]=(0,180,0)
        rows,best=self.plan(box(380,260,'orange'),box(100,260))
        self.assertEqual(best['index'],2)

    def test_adapter(self):
        import vision
        detector=Mock(cv2=cv2)
        detector.paint=lambda image,*args: image
        def run():
            boxes=[SimpleNamespace(block=SimpleNamespace(value=k),confidence=.9,
                                   x1=x-20,y1=220,x2=x+20,y2=260)
                   for k,x in [('green',320),('black',380)]]
            detector.paint(self.image,boxes,23,30)
        detector.main=run
        with patch.dict(sys.modules,{'b3_480_window':detector}),patch.dict(os.environ,
                B3_RUNTIME='.',B3_PILE_H2='scan',B3_INTRINSICS=''),patch.object(
                vision,'CameraLog'),patch.object(vision,'socket') as network:
            sock=network.socket
            vision.main()
            payload=json.loads(sock.return_value.sendto.call_args.args[0])
            self.assertNotIn('pick_plan',payload)
            self.assertEqual(len(payload['boxes']),2)
            self.assertEqual(tuple(self.image[240,353]),(0,0,255))


if __name__=='__main__':
    unittest.main()

