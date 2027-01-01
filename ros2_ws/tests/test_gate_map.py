"""Synthetic fixtures for the manually taught pocket. No camera required."""
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch
import zipfile
from contextlib import contextmanager

import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gate_map import Pocket, builtin, restore, teach, REFERENCE, status_lines
import gate_pixels
from gate_preview import GatePreview
from gate_recovery import stream
from gate_samples import main, verify

POINTS=[(135,322),(310,237),(500,322)]
DARK=(22,24,18)
GREEN=(34,142,39)


def frame(down=False,single=False):
    a=np.full((480,640,3),190,np.uint8)
    a[310:,:135]=DARK
    a[310:,501:]=DARK
    line=np.array(POINTS)-[0,14] if down else np.array([(0,95),(310,20),(639,95)])
    cv2.polylines(a,[line],False,DARK,24)
    if single:
        a[313:458,241:385]=GREEN
    return a


class TestGateMap(unittest.TestCase):
    def setUp(self):
        self.down=frame(True)
        self.a=frame(single=True)
        self.p=Pocket(self.down,POINTS)

    def train(self):
        self.assertEqual(self.p.observe(self.a,[],True)['pocket'],'SINGLE')

    def test_calibration(self):
        with self.assertRaises(ValueError):
            Pocket(self.down,POINTS[::-1])
        with self.assertRaises(ValueError):
            Pocket(frame(True,True),POINTS)
        with self.assertRaises(ValueError):
            Pocket(frame(),POINTS)
        self.assertNotEqual(self.p.observe(self.a,[])['pocket'],'SINGLE')
        self.assertNotEqual(self.p.observe(frame(True,True),[],True)['pocket'],'SINGLE')
        self.train()
        self.assertEqual(self.p.observe(frame(),[])['pocket'],'EMPTY')
        for cut in [np.s_[:125,:],np.s_[300:,:135],np.s_[300:,501:]]:
            a=self.a.copy()
            a[cut]=190
            self.assertNotEqual(self.p.observe(a,[])['pocket'],'SINGLE')
        self.assertNotEqual(self.p.observe(frame(True,True),[])['pocket'],'SINGLE')

    def test_pair_and_clear(self):
        self.train()
        preview=GatePreview(self.p.observe)
        def run(a):
            for _ in range(14):
                t=0 if preview.last is None else preview.last+.05
                obs=preview.update(a,[],t,t+.02)
            return obs
        self.assertTrue(run(self.a)['ready'])
        for stop in [290,313]:
            pair=self.a.copy()
            pair[210:stop,245:380]=GREEN
            self.assertEqual(run(pair)['pocket'],'MULTIPLE')
            self.assertFalse(run(self.a)['ready'])
            self.assertFalse(run(frame())['locked'])
            self.assertTrue(run(self.a)['ready'])

    def test_down_obstruction_and_history(self):
        self.train()
        preview=GatePreview(self.p.observe)
        double=[dict(kind='green',xyxy=[248,327,330,450])]*2
        self.assertTrue(preview.update(self.a,double,0,.02)['locked'])
        overlap=self.down.copy()
        overlap[225:445,215:385]=GREEN
        left=self.down.copy()
        left[400:,105:220]=GREEN
        right=self.down.copy()
        right[400:,387:530]=GREEN
        stamp=0
        for image,reason in [(overlap,'GREEN OVERLAPS V'),(left,'GREEN AT LEFT FORK'),
                             (right,'GREEN AT RIGHT FORK'),(frame(True,True),'GREEN VISIBLE'),
                             (self.down,'NO GREEN')]:
            for _ in range(12):
                stamp+=.05
                obs=preview.update(image,[],stamp,stamp+.02)
                self.assertFalse(obs['ready'])
                self.assertTrue(obs['locked'])
            self.assertEqual(obs['pose'],'down')
            status,history=status_lines(obs)
            self.assertIn(reason,status)
            self.assertNotIn('WAIT',status)
            self.assertIn('TWO BOXES',history)
        obscured=self.down.copy()
        obscured[220:349,138:485]=GREEN
        self.assertEqual(self.p.observe(obscured,[])['pose'],'unknown')
        for _ in range(12):
            stamp+=.05
            obs=preview.update(frame(),[],stamp,stamp+.02)
        self.assertFalse(obs['locked'])

    def test_neighbours(self):
        self.train()
        for c in [DARK,(20,115,247),(233,161,30),GREEN]:
            a=self.a.copy()
            a[335:406,172:220]=c
            self.assertNotEqual(self.p.observe(a,[])['pocket'],'SINGLE')
        box=dict(kind='green',xyxy=[228,326,360,458])
        self.assertEqual(self.p.observe(self.a,[box,box])['pocket'],'MULTIPLE')
        for k in ['danger','black','orange']:
            self.assertEqual(self.p.observe(self.a,[dict(box,kind=k)])['pocket'],'BLOCKED')
        a=self.a.copy()
        a[378:382,245:380]=(10,60,20)
        self.assertNotEqual(self.p.observe(a,[])['pocket'],'SINGLE')
        a=frame()
        a[313:458,130:274]=GREEN
        self.assertNotEqual(self.p.observe(a,[])['pocket'],'SINGLE')

    def test_single_with_two_visible_faces(self):
        self.a[411:458,241:385]=(24,67,23)
        self.train()
        self.assertEqual(self.p.observe(self.a,[])['pocket'],'SINGLE')
        self.a[357:362,241:385]=(24,67,23)
        self.assertEqual(self.p.observe(self.a,[])['reason'],'CHECK SEAM')

    def test_builtin_002(self):
        pocket=builtin()
        self.assertEqual(pocket.reference_top,314)
        with np.load(REFERENCE,allow_pickle=False) as data:
            empty,single=data['empty'],data['single']
            boxes=json.loads(str(data['boxes']))
        self.assertEqual(pocket.check(empty,[])['pose'],'down')
        self.assertEqual(pocket.check(single,boxes)['pocket'],'SINGLE')
        self.assertEqual(pocket.check(single,boxes+[boxes[-1]])['pocket'],'MULTIPLE')
        self.assertEqual(pocket.check(single,boxes+[dict(kind='black',xyxy=[93,406,145,455])])['pocket'],'BLOCKED')
        early=single.copy()
        early[1,153:161,135:150]=255
        self.assertEqual(pocket.check(early,boxes)['reason'],'BEFORE REF')
        hidden=single.copy()
        hidden[0,:pocket.upper,:]=200
        self.assertEqual(pocket.check(hidden,boxes)['pose'],'unknown')
        pair=single.copy()
        pair[1,105:160,116:173]=255
        self.assertEqual(pocket.check(pair,boxes)['pocket'],'MULTIPLE')
        with tempfile.TemporaryDirectory() as tmp:
            p,name=restore(Path(tmp))
            self.assertEqual(name,gate_pixels.SOURCE)
            self.assertEqual(p.reference,pocket.reference)

    def test_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'B3-gate-2').mkdir()
            folder=root/'B3-gate-1'
            folder.mkdir()
            with self.assertRaises(SystemExit):
                stream(root,io.BytesIO())
            frames=iter([self.down,self.a,self.a])
            cam=Obj(read=lambda:(True,next(frames)),get=lambda code:0)
            session=dict(takes=[],pre_s=1.5,post_s=2.)
            keys=iter([13,-1,-1,-1,ord('g'),ord('q')])
            def wait(delay):
                key=next(keys)
                if key==-1:
                    mouse.call_args.args[1](cv2.EVENT_LBUTTONDOWN,*next(points),0,None)
                return key
            points=iter(POINTS)
            with patch.object(cv2,'namedWindow'),patch.object(cv2,'imshow'),patch.object(
                    cv2,'setMouseCallback') as mouse,patch.object(cv2,'waitKey',side_effect=wait),patch.object(
                    cv2,'getWindowProperty',return_value=1):
                teach(cam,Obj(detect=lambda image:[]),folder,session,manual=True)
            self.assertEqual(len(session['takes']),2)
            restored,name=restore(root)
            self.assertEqual(name,folder.name)
            self.assertEqual(restored.observe(self.a,[])['pocket'],'SINGLE')
            data=io.BytesIO()
            stream(root,data)
            self.assertEqual(verify(data),2)
            with zipfile.ZipFile(data) as z:
                info=json.loads(z.read('session.json'))['gate_map']
                self.assertEqual(info['points'],[list(p) for p in POINTS])
                for key,image in [('empty',self.down),('single',self.a)]:
                    raw=z.read(info[key]+'/0000.png')
                    self.assertTrue(np.array_equal(cv2.imdecode(np.frombuffer(raw,np.uint8),1),image))

            for key,side in [('1','left'),('2','right'),(' ',None)]:
                dest=root/('B3-gate-3'+str(side))
                dest.mkdir()
                run=dict(takes=[],pre_s=.2,post_s=.3)
                cam=Obj(read=lambda:(True,self.a.copy()),get=lambda code:0)
                stamps=iter(range(1,9))
                def read(*args):
                    i=next(stamps)
                    return dict(image=self.a.copy(),boxes=[],read_ns=i*100_000_000),None,None
                with patch.object(cv2,'namedWindow'),patch.object(cv2,'imshow'),patch.object(
                        cv2,'setMouseCallback'),patch.object(cv2,'waitKey',side_effect=[-1,-1,ord(key),-1,-1,-1,ord('q')]),patch.object(
                        cv2,'getWindowProperty',return_value=1),patch('gate_map.read_frame',read),patch(
                        'gate_map.time',Obj(monotonic=lambda:1.0)):
                    teach(cam,Obj(),dest,run,reuse=True)
                take=json.loads((dest/run['takes'][-1]['name']/'take.json').read_text(encoding='utf8'))
                self.assertEqual(take['manual_at_trigger']['fork_side'],side)
                self.assertEqual(take['manual_at_trigger']['reference'],info)
                for k in ('empty','single'):
                    self.assertTrue((dest/info[k]/'0000.png').is_file())
                self.assertTrue(take['complete'])
                self.assertEqual([r['dt_ms'] for r in take['frames']],[-200,-100,0,100,200,300])
                self.assertTrue(all('gate' in r for r in take['frames']))

    def test_qt_close_after_one_photo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            desktop=root/'Desktop'
            desktop.mkdir()
            (root/'model.bin').write_bytes(b'test')
            @contextmanager
            def camera():
                yield (Obj(read=lambda:(True,self.down),get=lambda code:0),
                       Obj(detect=lambda image:[]),Obj(cv2=cv2,MODEL=root))
                self.assertEqual(verify(next(desktop.glob('B3-gate-*.zip'))),1)
            closed=cv2.error('(-27:Null pointer) in function cvGetPropVisible_QT')
            with patch.object(Path,'home',return_value=root),patch('gate_samples.open_camera',camera),patch.object(
                    cv2,'namedWindow'),patch.object(cv2,'imshow'),patch.object(cv2,'setMouseCallback'),patch.object(
                    cv2,'waitKey',side_effect=[13,-1]),patch.object(cv2,'getWindowProperty',side_effect=[1,closed]):
                main(['--map'])
            self.assertFalse(list(desktop.glob('*.part')))


if __name__=='__main__':
    unittest.main()
