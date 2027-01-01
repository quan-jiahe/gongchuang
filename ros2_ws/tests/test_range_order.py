import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from range_order import estimate, label


def box(x,b,kind='green',w=24,h=28):
    return dict(kind=kind,confidence=.8,xyxy=[x,b-h,x+w,b])


def order(*boxes, angle=50):
    return estimate(boxes,640,480,angle,1.,1.04)


class RangeOrder(unittest.TestCase):
    def test_scan_pitch_shift_and_very_different_shapes(self):
        for angle in (None,20,90):
            for offset in (-90,0,100):
                boxes=[box(30,210+offset,'orange',88,54),box(170,307+offset,'black'),
                       box(280,205+offset),box(320,340+offset,'danger')]
                raw=json.dumps(boxes)
                result=order(*boxes,angle=angle)
                self.assertEqual([q['rank'] for q in result['items']],[1,2,3,3])
                self.assertEqual(result['search_groups'],[[1],[0,2]])
                self.assertTrue(all(q['band'] is None for q in result['items']))
                self.assertEqual(raw,json.dumps(boxes))
                self.assertNotIn('_cm',json.dumps(result,allow_nan=False))

    def test_single_is_never_automatically_near(self):
        for y,name in ((188,'far'),(255,'mid'),(295,'near')):
            data=order(box(120,y))
            self.assertEqual(data['status'],'single')
            self.assertEqual(data['items'][0]['band'],name)
            self.assertEqual(label(data['items'][0],'single'),name[0].upper())
        data=order(box(100,195,w=33,h=36),angle=None)
        self.assertEqual(label(data['items'][0],'single'),'-')
        self.assertEqual(order(box(100,312,'danger'))['search_groups'],[])

    def test_real_green_anchors(self):
        for y,w,h,band,hint in [(268,43,46,'near','near'),(252,39,42,'mid',None),
                                (233,35,36,'far',None),(236,35,28,'far','far')]:
            b=box(300,y,w=w,h=h)
            self.assertEqual(order(b)['items'][0]['band'],band)
            self.assertEqual(order(b,angle=None)['items'][0]['size_hint'],hint)
        self.assertEqual(order(box(100,268,'black'))['items'][0]['band'],'mid')
        self.assertEqual(order(box(.04,386,w=44,h=94))['skipped'][0]['reason'],'edge')

    def test_same_green_and_danger_box_never_promotes_a_target(self):
        for dy in (-.2,0,.2):
            green=box(286.25,219.17,w=26.83,h=28)
            danger=box(286.08,219.17+dy,'danger',27.17,28.16)
            for pair in ([green,danger],[danger,green]):
                data=order(*pair)
                self.assertEqual([q['kind'] for q in data['items']],['danger'])
                self.assertEqual(data['skipped'][0]['reason'],'danger_conflict')
                self.assertEqual(data['search_groups'],[])

    def test_coarse_size_hint_only_for_isolated_cubes(self):
        for kind,side,expected in [('green',20,'~F'),('green',57,'~N'),('green',37,'-'),
                                   ('danger',19,'~F'),('orange',56,'-'),('black',20,'-')]:
            data=order(box(100,220,kind,side,side),angle=None)
            self.assertEqual(label(data['items'][0],'single'),expected)
        data=order(box(100,350,w=57,h=57),box(101,365),angle=None)
        self.assertTrue(all(q['size_hint'] is None for q in data['items']))

    def test_bad_contacts_no_stale_carryover(self):
        boxes=[box(0,205),box(30,479),box(70,250,w=4),box(120,96),
               box(200,272),box(201,285,'danger'),box(360,199)]
        result=order(*boxes)
        self.assertEqual(result['search_groups'],[[6]])
        self.assertEqual([q['reason'] for q in result['skipped']],
                         ['edge','edge','tiny','above_floor','overlap'])
        self.assertEqual(order()['items'],[])
        for now in (.99,1.26):
            self.assertEqual(estimate(boxes,640,480,50,1,now)['status'],'stale')
        self.assertEqual(estimate(boxes,1280,720,50,1,1)['status'],'unsupported')

    def test_no_chain_of_ties(self):
        data=order(box(100,196),box(200,201),box(300,206))
        self.assertEqual(data['search_groups'],[[2,1],[0]])


if __name__=='__main__':
    unittest.main()
