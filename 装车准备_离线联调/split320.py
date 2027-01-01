"""Pi ARM 320x320 candidate. Explicit, reversible and never selected by default.
Mirrors six-class single-label NMS and clip/letterbox; validate on the actual weights first.
"""
import time
import numpy as np,cv2
from rescue_perception import Block,Detection
class Fast:
    def __init__(self,session,labels):
        self.session=session
        names=list(session.class_names)
        if tuple(session.input_shape)!=(1,3,320,320) or names[:6]!=['bluequ','redqu','hexin','putong','shuangyuan','danger']:
            raise ValueError('Unsupported model signature')
        self.classes={names.index(name):block for name,block in zip(labels,Block)}
        if len(self.classes)!=4:raise ValueError('Unexpected rescue labels')
        self.input=np.empty((1,3,320,320),np.float32)
        self.input.fill(np.float32(114)/np.float32(255))
        self.temp=np.empty((240,320,3),np.uint8)
        self.last={}
    def prep(self,bgr):
        if bgr.shape!=(480,640,3):raise ValueError('Expected 640x480 BGR, no crop')
        cv2.resize(bgr,(320,240),dst=self.temp,interpolation=cv2.INTER_LINEAR)
        np.divide(self.temp[:,:,::-1].transpose((2,0,1)),np.float32(255),out=self.input[0,:,40:280])
        return self.input
    def post(self,raw):
        a=raw[0]
        if a.shape[0]<10 or a.shape[1]!=2100:raise ValueError('Wrong output shape')
        ids=np.flatnonzero(np.max(a[6:10],axis=0)>.20)
        if len(ids)==0:return []
        filtered=a[:10,ids]
        if not np.isfinite(filtered).all():raise ValueError('Invalid tensor')
        kinds=filtered[4:].argmax(0)
        pred=[]
        for k,block in self.classes.items():
            sub=filtered[:,kinds==k]
            if not sub.shape[1]:continue
            boxes=sub[:4,:].T.copy()
            scores=sub[4+k]
            boxes[:,:2]-=.5*boxes[:,2:]
            keep=cv2.dnn.NMSBoxes(boxes.tolist(),scores.tolist(),.2,.45)
            for j in np.asarray(keep,dtype=int).ravel():
                x,y,w,h=map(float,boxes[j])
                pred.append(Detection(block,float(scores[j]),max(0.,min(640.,x/.5)),max(0.,min(480.,(y-40)/.5)),
                                  max(0.,min(640.,(x+w)/.5)),max(0.,min(480.,(y+h-40)/.5))))
        return sorted(pred,key=lambda d:-d.confidence)[:300]
    def detect(self,frame):
        t=time.perf_counter();p=self.prep(frame);a=time.perf_counter()
        raw=self.session.execute(p);b=time.perf_counter()
        ds=self.post(raw)
        self.last=dict(prep=(a-t)*1000,infer=(b-a)*1000,post=(time.perf_counter()-b)*1000)
        return ds

"""Two alternative exact preprocessing implementations; never selected automatically."""
import cv2,numpy as np

class Lookup(Fast):
    def __init__(self,*args):
        super().__init__(*args)
        self.lut=np.arange(256,dtype=np.float32)/np.float32(255.)
        self.floatbuf=np.empty(self.temp.shape,dtype=np.float32)
        self.planes=[self.input[0,i,40:280] for i in [2,1,0]]
    def prep(self,bgr):
        if bgr.shape!=(480,640,3):raise ValueError('input geometry changed')
        cv2.resize(bgr,(320,240),dst=self.temp,interpolation=cv2.INTER_LINEAR)
        cv2.LUT(self.temp,self.lut,dst=self.floatbuf)
        cv2.mixChannels([self.floatbuf],self.planes,[0,0,1,1,2,2])
        return self.input
class SplitLookup(Lookup):
    def __init__(self,*args):
        super().__init__(*args)
        self.channels=[np.empty((240,320),np.uint8) for _ in range(3)]
    def prep(self,bgr):
        if bgr.shape!=(480,640,3):raise ValueError('input geometry changed')
        cv2.resize(bgr,(320,240),dst=self.temp,interpolation=cv2.INTER_LINEAR)
        cv2.mixChannels([self.temp],self.channels,[0,0,1,1,2,2])
        for k in range(3):cv2.LUT(self.channels[k],self.lut,dst=self.planes[k])
        return self.input

"""Passive, 320² benchmark variants. Input & output contract fixed to the verified B3 export."""
import cv2,numpy as np

from rescue_perception import Detection

class OriginalPost:
    """Keep all Ultralytics NMS and coordinate operations identical to ArmDetector."""
    def post(self,raw):
        import torch
        from ultralytics.utils import nms,ops
        with torch.inference_mode():
            # NMS modifies its input. Never write to a shared ARM inference buffer.
            boxes=nms.non_max_suppression(torch.from_numpy(raw[:,:10].copy()),
                    conf_thres=.2,iou_thres=.45,classes=list(self.classes))[0]
            boxes[:,:4]=ops.scale_boxes((320,320),boxes[:,:4],(480,640))
        return [Detection(self.classes[int(k)],score,x1,y1,x2,y2)
                for x1,y1,x2,y2,score,k in boxes.tolist()]

class Guard(OriginalPost):
    """Use original tie-breaking; only take the standalone path with distinct confidences."""
    guarded=0
    tie_frames=0
    def post(self,raw):
        if raw.shape[0]!=1 or raw.shape[1]<10 or raw.shape[2]!=2100 or raw.dtype!=np.float32:
            raise ValueError('unexpected ARM output')
        a=raw[0,:10]
        ids=np.flatnonzero(np.max(a[6:10],axis=0)>np.float32(.20))
        if not len(ids):return []
        rows=a[:,ids].T
        if not np.isfinite(rows).all():raise ValueError('invalid model data')
        cls=rows[:,4:].argmax(axis=1)
        ok=cls>=2
        rows=rows[ok];cls=cls[ok]
        if not len(rows):return []
        scores=rows[np.arange(len(rows)),4+cls]
        if len(set(scores.tolist()))!=len(scores):
            self.guarded+=1;self.tie_frames+=1
            return super().post(raw)
        if len(rows)>256 or (rows[:,2:4]<=0).any():
            self.guarded+=1
            return super().post(raw)
        # Use float32 for both half-extents and inverse letterbox, as in the torch reference.
        xy=rows[:,:2];half=rows[:,2:4]*np.float32(.5)
        boxes=np.column_stack((xy-half,xy+half))
        # Matching reference class offsets also preserves its float32 IoU rounding.
        shifted=boxes+cls[:,None].astype(np.float32)*np.float32(7680)
        shifted[:,2:]-=shifted[:,:2]
        keep=np.asarray(cv2.dnn.NMSBoxes(shifted.tolist(),scores.tolist(),.2,.45),dtype=int).ravel()[:300]
        boxes=boxes[keep]
        boxes[:,1::2]-=np.float32(40)
        boxes/=np.float32(.5)
        np.clip(boxes[:,0::2],0.,640.,out=boxes[:,0::2])
        np.clip(boxes[:,1::2],0.,480.,out=boxes[:,1::2])
        return [Detection(self.classes[int(cls[k])],float(scores[k]),*box) for k,box in zip(keep,boxes.tolist())]

class OriginalLookup(OriginalPost,Lookup):pass
class GuardedLookup(Guard,Lookup):pass
class GuardedSplit(Guard,SplitLookup):pass
