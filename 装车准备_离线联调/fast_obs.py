"""Pi ARM 480x480 candidate. Explicit, reversible and never selected by default.
Mirrors six-class single-label NMS and clip/letterbox; validate on the actual weights first.
"""
import time
import numpy as np,cv2
from rescue_perception import Block,Detection
class Fast:
    def __init__(self,session,labels):
        self.session=session
        names=list(session.class_names)
        if tuple(session.input_shape)!=(1,3,480,480) or names[:6]!=['bluequ','redqu','hexin','putong','shuangyuan','danger']:
            raise ValueError('Unsupported model signature')
        self.classes={names.index(name):block for name,block in zip(labels,Block)}
        if len(self.classes)!=4:raise ValueError('Unexpected rescue labels')
        self.input=np.empty((1,3,480,480),np.float32)
        self.input.fill(np.float32(114)/np.float32(255))
        self.temp=np.empty((360,480,3),np.uint8)
        self.last={}
    def prep(self,bgr):
        if bgr.shape!=(480,640,3):raise ValueError('Expected 640x480 BGR, no crop')
        cv2.resize(bgr,(480,360),dst=self.temp,interpolation=cv2.INTER_LINEAR)
        np.divide(self.temp[:,:,::-1].transpose((2,0,1)),np.float32(255),out=self.input[0,:,60:420])
        return self.input
    def post(self,raw):
        a=raw[0]
        if a.shape[0]<10 or a.shape[1]!=4725:raise ValueError('Wrong output shape')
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
                pred.append(Detection(block,float(scores[j]),max(0.,min(640.,x/.75)),max(0.,min(480.,(y-60)/.75)),
                                  max(0.,min(640.,(x+w)/.75)),max(0.,min(480.,(y+h-60)/.75))))
        return sorted(pred,key=lambda d:-d.confidence)[:300]
    def detect(self,frame):
        t=time.perf_counter();p=self.prep(frame);a=time.perf_counter()
        raw=self.session.execute(p);b=time.perf_counter()
        ds=self.post(raw)
        self.last=dict(prep=(a-t)*1000,infer=(b-a)*1000,post=(time.perf_counter()-b)*1000)
        return ds
