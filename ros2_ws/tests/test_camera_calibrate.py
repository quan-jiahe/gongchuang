from pathlib import Path
import sys
import unittest
import math

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from camera_calibrate import OBJECT, accept, corners, fit
from ray_projection import Camera
from range_order import estimate


class IntrinsicsTests(unittest.TestCase):
    def setUp(self):
        self.K=np.array([[470.,0,320],[0,475,240],[0,0,1]])
        self.D=np.array([-.09,.02,.001,-.002,0.])

    def test_pattern_and_duplicate(self):
        im=np.full((480,640,3),255,np.uint8)
        for j in range(7):
            for i in range(10):
                if (i+j)%2==0:
                    im[100+j*40:140+j*40,120+i*40:160+i*40]=0
        p=corners(im)
        self.assertEqual(p.shape,(54,2))
        self.assertEqual(accept(p,[]),'Ready')
        self.assertNotEqual(accept(p[::-1],[p]),'Ready')
        with self.assertRaises(ValueError):
            fit([p]*20)
        with self.assertRaises(ValueError):
            fit([p]*3)
        with self.assertRaises(ValueError):
            corners(im[:220])

    def test_fit_reprojection_and_order(self):
        views=[]
        for i in range(20):
            r=np.array([-.35+.18*(i%5),-.36+.23*(i//5),.05])
            t=np.array([-80.+((i*3)%7-3)*19,-50.+((i*3)%5-2)*23,260.+(i%3)*30])
            p=cv2.projectPoints(OBJECT,r,t,self.K,self.D)[0].reshape(-1,2)
            self.assertEqual(accept(p,views),'Ready')
            views.append(p)
        data=fit(views)
        self.assertEqual(len(data['check_rms_px']),5)
        np.testing.assert_allclose(data['K'],self.K,atol=.01)
        cam=Camera(data)
        boxes=[dict(kind='green',xyxy=[90,180,130,220]),
               dict(kind='black',xyxy=[320,260,360,310])]
        info=estimate(boxes,640,480,50,1.,1.03,cam)
        self.assertTrue(info['rectified'])
        self.assertEqual(info['search_groups'],[[1],[0]])
        self.assertEqual([b['band'] for b in info['items']],['near','far'])
        with self.assertRaises(ValueError):
            Camera(dict(data,size=[1280,720]))

    def test_rays_pitch_and_horizon(self):
        cam=Camera(dict(K=self.K,D=self.D,size=[640,480]))
        self.assertIsNone(cam.ground(320,240,15,0))
        self.assertIsNone(cam.ground(320,120,15,0))
        self.assertIsNone(cam.ground(320,240,-1,.35))
        for deg in (5,20,40):
            pitch=math.radians(deg)
            c,s=math.cos(pitch),math.sin(pitch)
            point=np.array([[7.,15*c-40*s,15*s+40*c]])
            uv=cv2.projectPoints(point,np.zeros(3),np.zeros(3),self.K,self.D)[0].reshape(2)
            np.testing.assert_allclose(cam.ground(*uv,15,pitch),[7.,40.],atol=.001)


if __name__=='__main__':
    unittest.main()
