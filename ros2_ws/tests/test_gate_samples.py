import json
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
import gate_samples as gs


class GateSamples(unittest.TestCase):
    def test_window_exit(self):
        with patch.object(cv2,'waitKey',return_value=ord('q')),patch.object(cv2,'getWindowProperty') as get:
            self.assertTrue(gs.window_key(cv2,'test')[1])
            get.assert_not_called()
        with patch.object(cv2,'waitKey',return_value=-1),patch.object(cv2,'getWindowProperty',
                side_effect=[0,-1,cv2.error('Unexpected backend error')]):
            self.assertTrue(gs.window_key(cv2,'test')[1])
            self.assertTrue(gs.window_key(cv2,'test')[1])
            with self.assertRaises(cv2.error):
                gs.window_key(cv2,'test')

    def test_event_buffer(self):
        w=gs.Window()
        def frame(i):
            return dict(seq=i,read_ns=100_000_000*i)
        for i in range(10):
            w.push(frame(i))
        self.assertFalse(w.begin('event'))
        for i in range(10,51):
            w.push(frame(i))
        self.assertEqual(len(w.buffer),16)
        self.assertTrue(w.begin('event'))
        self.assertFalse(w.begin('event'))
        self.assertEqual(w.trigger,frame(50)['read_ns'])
        for i in range(51,71):
            self.assertEqual(w.push(frame(i)),i==70)
        self.assertEqual([f['seq'] for f in w.active],list(range(35,71)))

    def test_variable_fps(self):
        w=gs.Window(.2,.3)
        for ms in [0,50,112,183,237,293]:
            w.push(dict(read_ns=ms*1_000_000))
        self.assertTrue(w.begin('event'))
        self.assertEqual(w.active[0]['read_ns'],50_000_000)
        for ms in [340,480,550,590,637]:
            self.assertEqual(w.push(dict(read_ns=ms*1_000_000)),ms==637)

    def simulate(self,folder,keys):
        calls=[]
        def read():
            calls.append(1)
            return True,np.full((480,640,3),len(calls),np.uint8)
        def detect(image):
            seq=int(image[0,0,0])
            image[0,0]=0
            if seq%2==0:
                return []
            return [Obj(block=Obj(value='green'),confidence=.23,x1=seq,y1=10,x2=200,y2=250)]
        def paint(image,*args):
            image[:]=255
        clock=Obj(monotonic=lambda:len(calls)/10,monotonic_ns=lambda:len(calls)*100_000_000)
        session=dict(h2_target=0,pre_s=1.5,post_s=2.,burst_frames=12,takes=[])
        with patch.object(gs,'time',clock),patch.object(cv2,'setWindowTitle',create=True),patch.object(cv2,'namedWindow'),patch.object(
                cv2,'waitKey',side_effect=keys),patch.object(cv2,'getWindowProperty',return_value=1),patch.object(cv2,'imshow'):
            gs.collect(Obj(read=read,get=lambda code:0),Obj(detect=detect),
                       Obj(cv2=cv2,paint=paint),folder,session,7)
        return session

    def test_chinese_path_save_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'原图'
            folder.mkdir()
            session=self.simulate(folder,[-1]*15+[ord('m'),ord('n'),32]+[-1]*20+[ord('q')])
            self.assertEqual(len(session['takes']),1)
            summary=session['takes'][0]
            self.assertTrue(summary['complete'])
            self.assertEqual(summary['max_gap_ms'],100)
            self.assertEqual(summary['read_fps'],10)
            path=gs.package(folder,Path(tmp),session)
            self.assertEqual(gs.verify(path),36)
            with zipfile.ZipFile(path) as z:
                self.assertIsNone(z.testzip())
                prefix=summary['name']+'/'
                take=json.loads(z.read(prefix+'take.json'))
                self.assertEqual(take['manual_at_trigger'],dict(single_enclosure=False,gap_mm=0))
                self.assertEqual(take['frames'][15]['dt_ms'],0)
                for row in take['frames']:
                    raw=cv2.imdecode(np.frombuffer(z.read(prefix+row['file']),np.uint8),1)
                    self.assertTrue(np.all(raw==row['seq']))
                    if row['seq']%2:
                        self.assertEqual(row['boxes'][0]['xyxy'][0],row['seq'])
                    else:
                        self.assertEqual(row['boxes'],[])

    def test_burst_and_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            session=self.simulate(folder,[ord('s'),ord('b')]+[-1]*6+[13]+[-1]*11+
                                  [-1]*6+[13,-1,ord('q')])
            first,last=session['takes']
            self.assertEqual(first['step'],8)
            self.assertEqual(first['frames'],12)
            self.assertTrue(first['complete'])
            self.assertEqual(last['frames'],3)
            self.assertFalse(last['complete'])
            meta=json.loads((folder/first['name']/'take.json').read_text(encoding='utf8'))
            self.assertEqual(meta['manual_at_trigger'],dict(single_enclosure=None,gap_mm=None))
            self.assertEqual(gs.verify(gs.package(folder,folder,session)),15)

    def test_bad_format(self):
        with self.assertRaises(RuntimeError):
            gs.read_frame(Obj(read=lambda:(True,np.zeros((7,9,3),np.uint8))),None,1)


if __name__=='__main__':
    unittest.main()
