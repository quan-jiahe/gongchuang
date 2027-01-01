"""Exercise real pixel processing and the task boundary with temporary fixtures only."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from check_race import fixture
from race_kit import snapshot
from b3_robot.race_view import View, problems
from b3_robot.race import Race, STOP, blank_profile
from b3_robot.race_node import trial_profile
from b3_robot.green_check import blank_config


def save(name,value):
    Path(name).write_text(json.dumps(value),encoding='utf8')


def green(x,y):
    return dict(kind='green',confidence=.9,xyxy=[x,y,x+40,y+40])


class Images(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir,Path.cwd())
        os.chdir(tmp.name)
        c=fixture()
        c['zone'].update(red=[[[0,100,60],[5,255,255]]],
            blue=[[[110,100,60],[122,255,255]]],purple=[[[135,100,60],[155,255,255]]],
            black=[[[0,0,0],[179,255,45]]])
        self.templates={}
        refs=[]
        for index,(name,pose) in enumerate(c['poses'].items()):
            img=np.full((480,640,3),160,np.uint8)
            img[:30,:30,:]=index*50
            self.templates[name]=img
            pose.update(template=name+'.png',patches=[[0,0,30,30]],
                        pocket=[275,340,365,440],wings=[[240,340,275,440],[365,340,400,440]])
            g,h=map(int,name.split('_'))
            for v in [220,350,410]:
                refs.append(dict(h1=g,h2=h,u=320,v=v,area_px=1600))
            cv2.imwrite(pose['template'],img)
        save('green.json',dict(hsv_low=[55,125,100],hsv_high=[65,255,255],open_px=1,
            min_pixels=15,pad_px=20,min_confidence=.5,area_ratio=[.7,1.3],
            aspect=[1,1.35],min_fill=.8,canny=[20,80],max_seam=.02,
            reference_radius_px=50,references=refs))
        model=dict(matrix=[0,-.001,.49,-.001,0,.32,0,0,1],
                   hull=[[1,1],[639,1],[639,479],[1,479]],check_max_m=.001)
        save('floor.json',{'source':'measured','size':[640,480],'0':model,'90':model})
        save('race.json',c)
        self.view=View()
        self.c=c

    def see(self,key,*points):
        img=self.templates[key].copy()
        boxes=[green(x,y) for x,y in points]
        for x,y in points:
            img[y:y+40,x:x+40]=(0,255,0)
        obs=self.view.observe(img,boxes)
        json.dumps([obs,boxes],allow_nan=False)
        return obs

    def test_enter_and_close(self):
        race=Race(self.c,'red',0,0)
        race.go('TAKE',1,0)
        race.target=(.15,0)
        def feed(t,key,y):
            f=self.see(key,(300,y))
            f['stamp']=t
            return race.step(t,0,0,f,lambda *_:True)
        self.assertEqual(feed(1,'210_0',310),('drive',20,20))
        self.assertTrue(race.entered)
        for i in range(3):
            self.assertEqual(feed(1.1+i*.1,'210_0',370),STOP)
        self.assertEqual(race.state,'CLOSE')
        race.step(1.4,0,0,None,lambda *_:True)
        for i in range(3):
            feed(1.5+i*.1,'120_0',370)
        self.assertEqual(race.state,'UP')

    def test_false_positive_and_occlusion(self):
        self.assertEqual(self.see('210_90',(300,180),(340,180))['targets'],[])
        self.assertEqual(self.see('210_0',(300,370),(250,355))['pocket'],'conflict')
        self.assertEqual(self.see('210_90')['pocket'],'empty')
        img=self.templates['210_0'].copy()
        img[350:360,370:385]=0
        self.assertEqual(self.view.observe(img,[])['pocket'],'unknown')
        img[:30,:30]=248
        self.assertIsNone(self.view.observe(img,[])['pose'])

    def test_zero_pose_requires_own_calibration(self):
        self.assertEqual(self.see('210_0',(300,370))['pose'],[210,0])
        floor=self.view.floor
        floor['10']=floor.pop('0')
        save('floor.json',floor)
        with self.assertRaisesRegex(ValueError,'H2 0°'):
            View()
        self.c['poses']['210_10']=self.c['poses'].pop('210_0')
        save('race.json',self.c)
        self.assertIn('poses.210_0.template',problems())

    def test_floor_fit_zero_and_front(self):
        from calibrate_floor import fit
        pixels=[(50,50),(320,50),(590,50),(50,450),(320,450),(590,450),
                (120,180),(310,260),(510,310)]
        rows=[dict(pose=pose,u=u,v=v,forward_m=(500-v)*scale,left_m=(320-u)*scale,
                   split='fit' if i<6 else 'check')
              for pose,scale in [('0',.001),('90',.002)] for i,(u,v) in enumerate(pixels)]
        result=fit(rows)
        self.assertAlmostEqual(result['0']['matrix'][2],.5,places=5)
        self.assertAlmostEqual(result['90']['matrix'][2],1.,places=5)
        with self.assertRaisesRegex(ValueError,'H2 0°'):
            fit([dict(row,pose='10') if row['pose']=='0' else row for row in rows])

    def test_photo_and_empty_templates(self):
        snapshot(self.templates['210_0'],{'boxes':[green(300,180)]},'shots/test')
        self.assertEqual(json.loads(Path('shots/test.json').read_text())['boxes'][0]['kind'],'green')
        self.assertTrue(np.array_equal(cv2.imread('shots/test.png'),self.templates['210_0']))
        save('race.json',blank_profile())
        save('green.json',blank_config())
        self.assertIn('motion.rush_s',problems())
        with self.assertRaises(ValueError):
            View()

    def test_offside_and_persistent_residual(self):
        img=self.templates['210_90'].copy()
        img[180:220,300:340]=(0,255,0)
        side=dict(kind='orange',confidence=.8,xyxy=[0,50,25,80])
        boxes=[green(300,180),side]
        self.assertEqual(len(self.view.observe(img,boxes)['targets']),1)
        side['xyxy']=[315,380,360,480]
        self.assertFalse(self.view.observe(img,boxes)['targets'])
        race=Race(self.c,'blue',0,0)
        race.go('BACK',0,0)
        race.go('FIND',1,0)
        for i in range(10):
            stamp=1+i*.1
            f=dict(self.see('210_90',(300,370)),stamp=stamp)
            self.assertEqual(race.step(stamp,0,0,f,None),STOP)
            self.assertEqual(race.state,'FIND')

    def test_retreat_and_trial(self):
        race=Race(self.c,'red',0,0)
        race.go('TAKE',1,0)
        race.target=(.15,0)
        race.entered=True
        f=self.see('210_0',(300,295))
        race.step(1,0,0,dict(f,stamp=1),lambda *_:True)
        self.assertFalse(race.entered)
        race=Race(trial_profile('spin','20'),'blue',0,0,'spin')
        self.assertEqual(race.step(.1,10,30,None,None),('drive',-20,20))
        self.assertEqual(race.step(3,361,30,None,None),STOP)
        self.assertEqual(race.step(3.2,365,0,None,None),STOP)
        self.assertEqual(race.state,'TRIAL_END')
        for value in ['0','nan','6']:
            with self.assertRaises(ValueError):
                trial_profile('rush',value)


    def test_pile_band(self):
        from b3_robot.race import pile_view
        def box(x1,x2,kind='green',y1=45,y2=80):
            return dict(kind=kind,confidence=.9,xyxy=[x1,y1,x2,y2])
        def hit(*boxes):
            return pile_view(boxes,100,100)['hit']
        self.assertTrue(hit(box(10,45),box(50,90,'orange')))
        self.assertFalse(hit(box(10,45),box(10,45)))
        self.assertFalse(hit(box(10,90)))
        self.assertFalse(hit(box(10,45),box(50,90,'danger')))
        self.assertFalse(hit(box(10,45,y2=70),box(50,90,y2=70)))
        self.assertFalse(hit(box(10,45,y2=40),box(50,90,y2=40)))

    def test_v_tip_reference(self):
        from b3_robot.race import pile_view
        # Two visible orange boxes from the near-contact preview, excluding window chrome.
        def measure(dy=0,dx=0,h2=20):
            return pile_view([dict(kind='orange',confidence=.69,xyxy=[201+dx,194+dy,360+dx,303+dy]),
                              dict(kind='orange',confidence=.84,xyxy=[333+dx,162+dy,439+dx,249+dy])],640,480,h2)
        self.assertTrue(measure()['hit'])
        self.assertFalse(measure(h2=90)['hit'])
        self.assertTrue(measure(-4,3)['hit'])
        self.assertFalse(measure(-24)['hit'])
        self.assertFalse(measure(0,100)['hit'])
        self.assertFalse(measure(-16)['tip'])

    def test_visual_rush(self):
        def trial():
            return Race(trial_profile('rush','2'),'red',0,0,'rush')
        def tick(t,hit,stamp=None):
            return a.step(t,0,0,dict(stamp=t if stamp is None else stamp,pile=dict(hit=hit)),None)
        a=trial()
        for t,hit,stamp in [(0,False,0),(.1,True,.1),(.12,True,.1),(.14,True,.1),
                            (.2,False,.2),(.3,True,.3),(.4,True,.4)]:
            self.assertEqual(tick(t,hit,stamp),('drive',50,50))
        self.assertEqual(tick(.5,True),STOP)
        self.assertEqual(a.state,'TRIAL_END')
        a=trial()
        self.assertEqual(tick(.3,True,0),STOP)
        self.assertEqual(a.state,'RUSH_NO_VIEW')
        a=trial()
        self.assertEqual(tick(2,False),STOP)
        self.assertEqual(a.state,'RUSH_TIMEOUT')
        a=trial()
        for t in (0,.05,.1):
            self.assertEqual(tick(t,True),STOP)
        self.assertEqual(a.state,'TRIAL_END')

    def test_coast_reference(self):
        import tempfile, csv
        from pathlib import Path
        from b3_robot.race_node import coast_time
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'telemetry.csv'
            with path.open('w',newline='') as out:
                writer=csv.writer(out)
                writer.writerow(['state','yaw_deg','rate_dps','command'])
                writer.writerow(['TURN',0,0,('drive',-30,30)])
                writer.writerow(['TURN',47.8,150,STOP])
                writer.writerow(['TRIAL_END',62.8,0,STOP])
            seconds=coast_time(path,30)
            self.assertAlmostEqual(seconds,.1)
            with self.assertRaises(ValueError):
                coast_time(path,20)
            cfg=trial_profile('turn','30')
            self.assertEqual(cfg['motion']['brake_s'],0)
            cfg['motion']['brake_s']=seconds
            race=Race(cfg,'blue',0,0,'turn')
            self.assertNotEqual(race.step(.1,10,500,None,None),STOP)
            self.assertNotEqual(race.step(.2,29,150,None,None),STOP)
            self.assertEqual(race.step(.22,30,150,None,None),STOP)
            self.assertEqual(race.step(.4,45,0,None,None),STOP)
            self.assertEqual(race.state,'TRIAL_END')


if __name__=='__main__':
    unittest.main()
