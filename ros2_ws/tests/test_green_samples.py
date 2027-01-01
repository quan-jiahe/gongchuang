import csv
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
import green_samples as g


class Survey(unittest.TestCase):
    def test_repeat_2d(self):
        import green50_2d as g
        gauge=g.Gauge2D()
        check=g.repeat_check(gauge.H)
        self.assertLess(check['aligned']['max_2d'],1.5)
        self.assertLess(check['aligned']['mean_2d'],check['raw']['mean_2d'])
        for t in g.read_rows(g.ROOT/'green50_repeat.csv')[0]:
            xy=gauge.locate(int(t['edge_u']),int(t['bottom_y']),'C')
            self.assertIsNotNone(xy)
            self.assertLess(np.linalg.norm(xy-[int(t['right_cm']),int(t['forward_cm'])]),1.5)

    def test_measured_2d(self):
        import green50_2d as g2
        points,digest=g2.combine(g2.ROWS)
        result=g2.evaluate(points)
        stored=json.loads(g2.MODEL.read_text(encoding='utf8'))
        self.assertEqual(stored['row_csv_sha256'],digest)
        self.assertTrue(np.allclose(stored['matrix'],result['matrix'],atol=1e-5))
        self.assertEqual(result['validation']['n'],29)
        self.assertEqual(result['rows_only']['n'],10)
        self.assertLess(result['validation']['max_2d'],2.5)
        self.assertEqual([p['id'] for p in points if not p['use']],['G020'])
        gauge=g2.Gauge2D()
        for p in points:
            view='A' if p['group'].startswith('G') else 'B'
            xy=gauge.locate(*p['raw_uv'],view)
            if p['use']:
                self.assertLess(np.linalg.norm(xy-[p['right'],p['forward']]),2.0)
            else:
                self.assertIsNone(xy)
        for _ in range(7):
            text=gauge.read(dict(pixel_status='MATCH',L_u=351,C_u=374,R_u=398,bottom_y=286),'B')
        self.assertIn('L RIGHT +5.0',text)
        self.assertIsNone(g2.view_id(np.zeros((480,640,3),np.uint8)))
        self.assertIsNone(gauge.locate(635,205,'A'))
        self.assertIsNone(gauge.locate(299,280,None))

    def test_multi(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for n,(y,offsets) in enumerate(g.PLAN,1):
                img=np.zeros((480,640,3),np.uint8)
                for x in offsets:
                    u=298+x*8
                    start=u-32 if x<0 else u
                    img[230:270,start:start+33]=(0,180,0)
                points=g.row_points(img,dict(boxes=[]),offsets)
                self.assertEqual([p['edge_u'] for p in points],[298+8*x for x in offsets])
                self.assertTrue(all(p['bottom_y']==269 for p in points))
                bad=img.copy()
                bad[245:250,150:450]=(0,180,0)
                self.assertFalse(g.row_points(bad,dict(boxes=[]),offsets))
                good=dict(points=points)
                miss=dict(points=[])
                self.assertFalse(g.save_row(folder,n,[img]*7,[good]*4+[miss]*3))
                moved=dict(points=[dict(p,edge_u=p['edge_u']+20) for p in points])
                self.assertFalse(g.save_row(folder,n,[img]*7,[good]*4+[moved]*3))
                self.assertTrue(g.save_row(folder,n,[img]*7,[good]*5+[miss]*2))
            with (folder/'points.csv').open(encoding='utf-8-sig') as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),10)
            self.assertEqual([r['reference'] for r in rows],list('RRLLRLRRLL'))
            self.assertEqual(len(list(folder.glob('*.png'))),3)

    def test_measured_green50(self):
        from green50 import Gauge,samples,validate
        longitudinal,lateral=samples()
        self.assertLess(validate(longitudinal,True)[1],2)
        self.assertLess(validate(lateral,False)[1],.30)
        for mode,point,expected in [
            ('forward',(255,294,335,386),'15.0 cm'),
            ('side15',(0,24,49,392),'-15.1 cm'),
            ('side15',(620,631,639,354),'+19.9 cm'),
            ('forward',(620,631,639,354),'outside calibration'),
            ('forward',(290,298,307,150),'Outside calibration')]:
            gauge=Gauge(mode)
            l,c,r,y=point
            for j in range(7):
                text=gauge.read(dict(L_u=l,C_u=c,R_u=r,bottom_y=y,
                    pixel_status='CLIPPED' if l==0 or r==639 else 'MATCH'))
            self.assertIn(expected,text)

    def test_session(self):
        img=np.zeros((480,640,3),np.uint8)
        img[100:181,230:321]=(0,180,0)
        block=Obj(block=Obj(value='green'),confidence=.8,x1=228,y1=98,x2=322,y2=185)
        camera=Obj(read=lambda:(True,img.copy()))
        boxes=iter([[block]]*9+[[]]*8)
        detector=Obj(detect=lambda _:next(boxes))
        keys=[None,'take']+[None]*7+['take']+[None]*6+['quit']
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(g,'keypress',side_effect=keys),
              patch.object(g,'time',Obj(monotonic=iter(range(60)).__next__)),
              patch.object(cv2,'namedWindow'),patch.object(cv2,'imshow'),
              patch.object(cv2,'getWindowProperty',return_value=1)):
            folder=Path(tmp)/'sample'
            folder.mkdir()
            g.collect(camera,detector,Obj(paint=lambda *args:None),folder,120,50)
            with zipfile.ZipFile(g.pack(folder,Path(tmp))) as archive:
                self.assertEqual(len(archive.namelist()),5)
                rows=list(csv.DictReader(archive.read('points.csv').decode('utf-8-sig').splitlines()))
                self.assertEqual([r['id'] for r in rows],['G001','G002'])
                self.assertEqual(rows[0]['pixel_status'],'MATCH')
                self.assertEqual(rows[1]['pixel_status'],'HSV_ONLY')
                self.assertEqual([rows[0][k] for k in ('L_u','C_u','R_u','C_v')],['230','275','320','180'])
                self.assertEqual(len(json.loads(archive.read('G001.json'))['frames']),7)
                raw=cv2.imdecode(np.frombuffer(archive.read('G001.png'),np.uint8),1)
                self.assertTrue(np.array_equal(raw,img))

    def test_missing_and_clipped(self):
        img=np.zeros((480,640,3),np.uint8)
        self.assertEqual(g.pixels(img,dict(boxes=[]))[0]['pixel_status'],'MISS')
        img[:80,:80]=(0,255,0)
        self.assertEqual(g.pixels(img,dict(boxes=[]))[0]['pixel_status'],'CLIPPED')


if __name__=='__main__':
    unittest.main()
