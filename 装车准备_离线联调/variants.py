"""Two alternative exact preprocessing implementations; never selected automatically."""
import cv2,numpy as np
from fast_obs import Fast
class Lookup(Fast):
    def __init__(self,*args):
        super().__init__(*args)
        self.lut=np.arange(256,dtype=np.float32)/np.float32(255.)
        self.floatbuf=np.empty(self.temp.shape,dtype=np.float32)
        self.planes=[self.input[0,i,60:420] for i in [2,1,0]]
    def prep(self,bgr):
        if bgr.shape!=(480,640,3):raise ValueError('input geometry changed')
        cv2.resize(bgr,(480,360),dst=self.temp,interpolation=cv2.INTER_LINEAR)
        cv2.LUT(self.temp,self.lut,dst=self.floatbuf)
        cv2.mixChannels([self.floatbuf],self.planes,[0,0,1,1,2,2])
        return self.input
class SplitLookup(Lookup):
    def __init__(self,*args):
        super().__init__(*args)
        self.channels=[np.empty((360,480),np.uint8) for _ in range(3)]
    def prep(self,bgr):
        if bgr.shape!=(480,640,3):raise ValueError('input geometry changed')
        cv2.resize(bgr,(480,360),dst=self.temp,interpolation=cv2.INTER_LINEAR)
        cv2.mixChannels([self.temp],self.channels,[0,0,1,1,2,2])
        for k in range(3):cv2.LUT(self.channels[k],self.lut,dst=self.planes[k])
        return self.input
