import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch, MagicMock

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from local_map50 import LocalMap50, paint_map, draw_block
from green50_2d import rim_profile, rim_height
import vision


def scene():
    img=np.full((480,640,3),180,np.uint8)
    cv2.polylines(img,[np.array([[215,460],[283,438],[364,460]])],False,(10,10,10),20)
    return img


def box(u,kind='green',b=270):
    return dict(xyxy=[u-15,b-35,u+15,b],confidence=.85,kind=kind)


class Map50(unittest.TestCase):
    def test_four_physical_symbols(self):
        panel=np.full((24,96,3),40,np.uint8)
        for i,kind in enumerate(('green','danger','orange','black')):
            draw_block(panel,(12+24*i,12),kind)
        g,blue,orange,black=panel[12,12::24]
        self.assertGreater(g[1],max(g[0],g[2]))
        self.assertTrue(blue[0]>blue[1]>blue[2])
        self.assertTrue(orange[2]>orange[1]>orange[0])
        self.assertTrue((black==0).all())
        self.assertTrue((panel[12,66]==orange).all())
        self.assertTrue((panel[16,60]==40).all())
        self.assertTrue((panel[:,76:92]>180).any())

    def setUp(self):
        self.img=scene()
        self.mapper=LocalMap50()
        self.t=1.

    def feed(self,boxes):
        self.t+=.04
        return self.mapper.observe(self.img,boxes,self.t,self.t+.03)

    def test_current_frame_only_and_right_positive(self):
        boxes=[box(228),box(305),box(378,'danger'),box(12),box(610)]
        original=self.img.copy()
        for _ in range(2):
            self.assertEqual(self.feed(boxes)['status'],'SETTLING')
        m=self.feed(boxes)
        self.assertTrue(np.array_equal(original,self.img))
        self.assertEqual(m['unmapped'],[3,4])
        self.assertEqual(m['target_index'],1)
        self.assertLess(m['objects'][0]['right_cm'],0)
        self.assertGreater(m['objects'][2]['right_cm'],0)
        paint_map(self.img,m,boxes)
        self.assertFalse(np.array_equal(original,self.img))
        self.assertEqual(self.feed([])['objects'],[])
        self.assertIsNone(self.feed([box(305),box(320,'black')])['target_index'])
        self.assertIsNone(self.feed([box(305,'orange')])['target_index'])
        self.assertEqual(self.feed([box(305)])['target_index'],0)
        self.img[:]=180
        self.assertEqual(self.feed(boxes)['status'],'CHECK V')
        self.img=original
        self.assertEqual(self.feed(boxes)['objects'],[])

    def test_old_frames_and_jump(self):
        for _ in range(3):
            m=self.feed([box(295)])
        self.assertEqual(m['status'],'OK')
        self.img=np.roll(self.img,6,axis=0)
        self.assertEqual(self.feed([box(295)])['status'],'SETTLING')
        for _ in range(2):
            self.feed([box(295)])
        for stamp,now in [(self.t,self.t),(self.t+.1,self.t+.5)]:
            m=self.mapper.observe(self.img,[box(295)],stamp,now)
            self.assertEqual((m['status'],m['objects'],m['target_index']),('STALE',[],None))

    def test_high_tip_search_only(self):
        # Same scale and approximate V location as the 50-degree VNC preview.
        self.img=np.roll(scene(),-30,axis=0)
        self.assertIsNone(rim_height(rim_profile(self.img)))
        boxes=[box(208),box(253,b=326),box(296,'orange',240),
               box(368,'black',288),box(323,'black',351),box(454,b=52)]
        for _ in range(2):
            self.assertEqual(self.feed(boxes)['status'],'SETTLING')
        data=self.feed(boxes)
        self.assertEqual(data['status'],'APPROX')
        self.assertAlmostEqual(data['rim_y'],399,delta=2)
        self.assertEqual(data['unmapped'],[5])
        self.assertEqual([v['box_index'] for v in data['objects']],list(range(5)))
        self.assertLess(data['objects'][0]['right_cm'],0)
        self.assertGreater(data['objects'][3]['right_cm'],0)
        self.assertIsNone(self.mapper.gauge.transform(data['rim_y']))
        json.dumps(data,allow_nan=False)
        preview=self.img.copy()
        paint_map(preview,data,boxes)
        self.assertTrue(np.any(np.all(preview[30:294,464:636]==(90,225,116),axis=2)))
        for bad in (np.roll(self.img,-12,axis=0),np.full_like(self.img,180)):
            self.img=bad
            self.assertEqual(self.feed(boxes)['status'],'CHECK V')
        self.img[396:440]=0
        self.assertEqual(self.feed(boxes)['status'],'CHECK V')
        self.img=np.roll(scene(),-30,axis=0)
        self.img[:,265:307]=180
        self.assertEqual(self.feed(boxes)['status'],'CHECK V')

    def test_adapter_sends_map_only_at_50(self):
        detector=Obj(cv2=cv2,paint=lambda *args:None)
        def run():
            b=Obj(block=Obj(value='green'),x1=280,y1=230,x2=310,y2=270,confidence=.9)
            weak=Obj(block=Obj(value='black'),x1=350,y1=230,x2=380,y2=270,confidence=.24)
            for _ in range(3):
                detector.paint(scene(),[b,weak],24.,40.)
        detector.main=run
        for pose in ('50','90','20','scan'):
            connection=MagicMock()
            with (patch.dict(sys.modules,{'b3_480_window':detector}),
                  patch.dict(os.environ,B3_RUNTIME='.',B3_PILE_H2=pose),
                  patch.object(vision,'time',Obj(monotonic=iter(i*.01 for i in range(30)).__next__)),
                  patch.object(vision,'CameraLog'),patch.object(vision,'socket',Obj(
                      AF_UNIX=1,SOCK_DGRAM=2,socket=lambda *_:connection))):
                vision.main()
            packet=json.loads(connection.sendto.call_args.args[0])
            self.assertEqual([q['kind'] for q in packet['boxes']],['green'])
            self.assertEqual('pile' in packet,pose!='scan')
            self.assertEqual(packet['range_order']['search_groups'],[[0]])
            self.assertEqual(packet['range_order']['items'][0]['band'],'near' if pose=='50' else None)
            self.assertEqual('black_candidates' in packet,pose=='50')
            self.assertEqual('local_map50' in packet,pose=='50')
            if pose=='50':
                self.assertEqual(packet['black_candidates'][0]['source'],'yolo-low')
                self.assertEqual(packet['local_map50']['black_hints'][0]['candidate_index'],0)
                self.assertEqual(len(packet['local_map50']['objects']),1)
                self.assertEqual(packet['local_map50']['target_index'],0)
                self.assertEqual(packet['local_map50']['stamp'],packet['stamp'])

    def test_order_survives_missing_rim(self):
        detector=Obj(cv2=cv2,paint=lambda *args:None)
        blocks=[Obj(block=Obj(value=k),confidence=.9,x1=x,y1=b-25,x2=x+24,y2=b)
                for k,x,b in [('green',110,211),('black',200,305),('danger',350,322)]]
        detector.main=lambda:detector.paint(np.full_like(self.img,180),blocks,25.,40.)
        connection=MagicMock()
        with (patch.dict(sys.modules,{'b3_480_window':detector}),
              patch.dict(os.environ,B3_RUNTIME='.',B3_PILE_H2='50'),
              patch.object(vision,'CameraLog'),patch.object(vision,'socket',Obj(
                  AF_UNIX=1,SOCK_DGRAM=2,socket=lambda *_:connection))):
            vision.main()
        packet=json.loads(connection.sendto.call_args.args[0])
        self.assertEqual(packet['local_map50']['status'],'CHECK V')
        self.assertEqual(packet['local_map50']['objects'],[])
        self.assertEqual(packet['range_order']['search_groups'],[[1],[0]])


if __name__=='__main__':
    unittest.main()
