"""Synthetic 640x480 frames. Use the same BGR, component and controller code as the Pi."""
import json
import unittest
import numpy as np

import test_race_view as image_fixtures
import test_race_zone as board_fixtures
from test_race_view import save,green
from test_race_zone import box
from check_finish import settings, staged, tick, STOP
from b3_robot.danger import detect
from b3_robot.full_view import MultiView, full_fingerprint, load
from b3_robot.trip_zone import panels, observe_zone, occupied, delta


class Camera(unittest.TestCase):
    def setUp(self):
        image_fixtures.Images.setUp(self)
        self.full=settings()
        save('finish.json',self.full)
        for item,hsv in [('orange',([9,100,100],[20,255,255])),('black',([0,0,0],[179,255,35]))]:
            save(item+'.json',dict(load('green.json'),hsv_low=hsv[0],hsv_high=hsv[1]))
        self.view=MultiView()

    def snapshot(self,img,boxes):
        packet=self.view.observe(img,boxes)
        json.dumps([packet,boxes],allow_nan=False)
        return packet

    def test_three_profiles(self):
        for kind,color in [('green',(0,255,0)),('orange',(0,128,250)),('black',(10,10,10))]:
            for y in (180,370):
                img=self.templates['210_90'].copy()
                img[y:y+40,300:340]=color
                frames=self.snapshot(img,[dict(green(300,y),kind=kind)])
                self.assertEqual(frames['offers'][0][0],kind)
                if y==370:
                    self.assertEqual(frames['pocket'],'single')
                    self.assertEqual(frames['cargo_kind'],kind)
                self.assertFalse(frames['safety']['front'])
        self.assertEqual(frames['profile'],full_fingerprint(self.full))
        save('black.json',{})
        self.assertNotEqual(self.view.digest,full_fingerprint(self.full))
        with self.assertRaises(ValueError):
            MultiView()

    def test_danger_union_and_arbitration(self):
        for pixel,yolo,source in [(True,False,'hsv'),(False,True,'yolo'),(True,True,'both')]:
            img=self.templates['120_90'].copy()
            if pixel:
                img[220:261,300:340]=(255,255,0)
            boxes=[dict(green(300,220),kind='danger',confidence=.01)] if yolo else []
            f=self.snapshot(img,boxes)
            r=f['safety']
            self.assertEqual(r['sources'],[source])
            self.assertTrue(r['front'])
            self.assertFalse(r['contact'])
            machine,_=staged('RUSH')
            self.assertEqual(tick(machine,f),STOP)
        img=self.templates['120_90'].copy()
        img[370:395,260:308]=(255,255,0)
        risk=self.snapshot(img,[])['safety']
        self.assertTrue(risk['contact'] and risk['spin'])
        self.assertEqual(risk['away'],-1)

    def test_off_path_and_invalid(self):
        img=self.templates['120_90'].copy()
        img[160:201,500:530]=(255,255,0)
        r=self.snapshot(img,[])['safety']
        self.assertTrue(r['valid'] and len(r['objects'])==1)
        self.assertFalse(r['spin'] or r['front'])
        cfg=self.full['danger']
        self.assertFalse(detect(img[:300],[],cfg)['valid'])
        self.assertFalse(detect(img,[dict(kind='danger',xyxy=[1,1,1,1],confidence=.8)],cfg)['valid'])
        self.assertFalse(detect(img,[],{})['valid'])

    def test_partial_view(self):
        img=np.full((480,640,3),218,np.uint8)
        f=self.snapshot(img,[])
        self.assertIsNone(f['pose'])
        self.assertFalse(f['safety']['valid'])
        self.assertTrue(f['safety']['transition_ok'])
        a,_=staged('RUSH')
        self.assertEqual(tick(a,f),STOP)
        img[340:360,278:292]=(255,255,0)
        f=self.snapshot(img,[])
        self.assertFalse(f['safety']['transition_ok'])

    def test_neighbor_and_separate_danger(self):
        img=self.templates['210_90'].copy()
        img[180:220,300:380]=(0,255,0)
        img[400:440,280:302]=(255,255,0)
        f=self.snapshot(img,[green(300,180)])
        self.assertEqual(f['offers'],[])
        self.assertTrue(f['safety']['contact'])

    def test_camera_to_delivery_with_existing_green(self):
        # Real image path through the same bank geometry used in the ROS node.
        self.view.green['reference_radius_px']=120
        machine,_=staged('CARRY')
        machine.high['green']=1
        machine.history=[{'kind':'green'}]
        machine.counts['green']=1
        def photo(pose,cargo,new=False):
            img=self.templates[pose].copy()
            img[160:330,225:365]=(0,0,225)
            img[160:330,365:377]=(0,0,0)
            img[160:330,377:517]=(0,0,225)
            img[330:338,225:365]=(210,0,210)
            img[330:338,377:517]=(210,0,210)
            boxes=[green(235,180)]
            if cargo:
                boxes.append(green(300,370))
            if new:
                boxes.append(green(300,180))
            for b in boxes:
                x,y,r,s=b['xyxy']
                img[y:s,x:r]=(0,255,0)
            return self.snapshot(img,boxes)
        f=photo('120_90',True)
        self.assertEqual(f['banks']['red']['green']['counts']['green'],1)
        for t in (1.,1.1,1.2):
            self.assertEqual(tick(machine,f,t),STOP)
        self.assertEqual(machine.state,'RELEASE')
        self.assertEqual(tick(machine,f,1.3),('servo','gate',210))
        opened=photo('210_90',True)
        opened['stamp']=1.4
        machine.step(1.4,0,0,opened,lambda *_:True)
        self.assertEqual(tick(machine,opened,1.5),('drive',20,20))
        done=photo('210_90',False,True)
        self.assertEqual(done['offers'],[])
        tick(machine,done,1.6)
        self.assertEqual(machine.state,'EXIT')
        self.assertEqual(tick(machine,done,1.7),('drive',-20,-20))
        tick(machine,done,2.2)
        self.assertEqual(machine.state,'VERIFY')
        for t in (2.3,2.4,2.5):
            tick(machine,done,t)
        self.assertEqual(machine.counts['green'],2)
        self.assertEqual(machine.state,'LEAVE')

    def test_diagonal_hsv_only(self):
        img=self.templates['210_90'].copy()
        self.view.green['reference_radius_px']=250
        img[178:218,145:185]=(0,255,0)
        self.assertTrue(self.snapshot(img,[green(145,178)])['offers'])
        img[258:287,195:210]=(255,255,0)
        f=self.snapshot(img,[green(145,178)])
        self.assertFalse(f['safety']['front'])
        self.assertEqual(f['offers'],[])

    def test_blue_board(self):
        board=board_fixtures.ZoneTests()
        board.setUp()
        self.view.cfg['zone']=board.cfg
        self.view.full['danger'].update(hsv_low=[100,100,70],hsv_high=[120,255,255])
        img=board.photo(hue=113)
        img[:30,:30]=0
        f=self.snapshot(img,[])
        self.assertIn('blue',f['banks'])
        self.assertEqual(len(f['safety']['objects']),2)
        self.assertTrue(all(o.get('panel') for o in f['safety']['objects']))
        self.assertFalse(f['safety']['front'])
        f=self.snapshot(img,[dict(green(254,200),kind='danger')])
        self.assertTrue(f['safety']['front'])
        img=board.photo(hue=113,divider=False)
        img[:30,:30]=0
        self.assertTrue(self.snapshot(img,[])['safety']['front'])


class Occupancy(unittest.TestCase):
    def setUp(self):
        fixture=board_fixtures.ZoneTests()
        fixture.setUp()
        self.cfg=fixture.cfg
        self.field=panels(fixture.photo(),self.cfg)
        self.first=box([183,170,205,199])
        self.second=box([240,181,277,217])
        self.third=box([340,180,418,230],'orange')

    def read(self,*boxes,k='green'):
        z=observe_zone(self.field['red'],boxes,self.cfg,k,40)
        json.dumps(z,allow_nan=False)
        return z

    def test_repeat(self):
        one=self.read(self.first)
        two=self.read(self.first,self.second)
        self.assertTrue(occupied(self.first,self.field))
        self.assertFalse(occupied(box([223,321,248,344]),self.field))
        self.assertTrue(delta(one,two,'green',.03))
        self.assertFalse(delta(one,one,'green',.03))
        self.assertFalse(delta(self.read(),two,'green',.03))
        self.assertFalse(delta(one,self.read(self.first,self.second,self.third),'green',.03))
        self.assertFalse(delta(one,self.read(box([210,175,230,206]),self.second),'green',.03))
        self.assertTrue(two['blocked'])  # counting does not require a free slot for a third item
        self.assertTrue(delta(self.read(self.first,k='orange'),
                              self.read(self.first,self.third,k='orange'),'orange',.03))

    def test_wrong_half_never_confirmed(self):
        for o in (box([272,196,329,228]),box([334,196,380,228]),box([213,193,261,240],'orange'),
                  box([213,193,261,240],'danger'),box([213,193,261,240],state='suspect'),
                  box([222,234,264,271])):
            self.assertTrue(self.read(o)['ambiguous'])
            self.assertFalse(delta(self.read(),self.read(o),'green',.03))

    def test_crossing_needs_correct_object(self):
        self.field['red']['material']=[248,160,392,260]
        self.field['red']['injured']=[404,160,548,260]
        cross=box([303,242,341,283])
        z=self.read(cross)
        self.assertTrue(z['crossing'] and z['blocked'] and z['ambiguous'])
        self.assertFalse(z['delivered'])
        self.assertFalse(self.read(cross,box([320,310,357,357],'black'))['crossing'])
        for obj,expected in [(cross,('drive',20,20)),(dict(cross,kind='black'),STOP)]:
            machine,f=staged('PUSH')
            machine.baseline=self.read()
            f.update(pocket='empty',cargo_kind=None)
            f['banks']['red']['green']=self.read(obj)
            self.assertEqual(tick(machine,f),expected)


if __name__=='__main__':
    unittest.main()
