"""Sparse undistortion. Camera axes point right, down and forward."""
import json
import math
from pathlib import Path

import cv2
import numpy as np


class Camera:
    def __init__(self, data):
        self.K=np.asarray(data['K'],dtype=float)
        self.D=np.asarray(data['D'],dtype=float)
        if (data['size']!=[640,480] or self.K.shape!=(3,3) or self.D.shape!=(5,)
                or not np.isfinite(self.K).all() or not np.isfinite(self.D).all()
                or min(self.K[0,0],self.K[1,1])<=0
                or not (0<self.K[0,2]<640 and 0<self.K[1,2]<480)):
            raise ValueError('相机内参或分辨率不匹配')

    @classmethod
    def load(cls,path):
        return cls(json.loads(Path(path).read_text(encoding='utf8')))

    def rectify(self,points):
        xy=np.asarray(points,dtype=float).reshape(-1,1,2)
        return cv2.undistortPoints(xy,self.K,self.D,P=self.K).reshape(-1,2)

    def ground(self,u,v,height_cm,pitch_rad):
        """Level floor, zero roll. Origin at the optical centre's ground foot.

        Offline only until a measured, synchronized pitch and height are available.
        """
        if not all(map(math.isfinite,(u,v,height_cm,pitch_rad))) or height_cm<=0:
            return None
        x,y=cv2.undistortPoints(np.array([[[u,v]]],dtype=float),self.K,self.D).reshape(2)
        c,s=math.cos(pitch_rad),math.sin(pitch_rad)
        down,forward=c*y+s,c-s*y
        if down<=1e-4 or forward<=0 or not np.isfinite([x,y]).all():
            return None
        return float(x*height_cm/down),float(forward*height_cm/down)
