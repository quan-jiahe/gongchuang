"""Black tetrahedron proposals for the read-only 640x480 camera preview."""
from pathlib import Path

import cv2
import numpy as np
from black_cv import overlap, vivid_center


def patches(image):
    # Work at half scale. Blur downsampling suppresses compression speckle.
    small=cv2.resize(image[96:448],(320,176),interpolation=cv2.INTER_AREA)
    b,g,r=cv2.split(small)
    peak=cv2.max(cv2.max(b,g),r)
    seen=set()
    for limit in (20,28,36,46,58,76,100):
        mask=cv2.threshold(peak,limit,255,cv2.THRESH_BINARY_INV)[1]
        for c in cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[-2]:
            x,y,w,h=cv2.boundingRect(c)
            if (3<=w<=68 and 3<=h<=85 and .3*h<=w<=2*h and x and y and
                    x+w<320 and y+h<176 and mask[y+h//2,x+w//2]):
                seen.add((x,y,w,h))
    # Difference-of-means peaks still work when an object touches a dark border.
    inner=cv2.blur(peak,(3,3))
    contrast=cv2.subtract(cv2.blur(peak,(11,11)),inner)
    peaks=cv2.findNonZero(((contrast==cv2.dilate(contrast,np.ones((7,7),np.uint8)))
                           &(contrast>18)&(inner<=85)).astype(np.uint8))
    if peaks is not None:
        for x,y in peaks.reshape(-1,2)[:100].tolist():
            seen.add((x-4,y-6,9,11))
    boxes=[]
    crops=[]
    for x,y,w,h in sorted(seen)[:180]:
        dx,dy=round(.6*w),round(.6*h)
        crop=small[max(y-dy,0):y+h+dy,max(x-dx,0):x+w+dx]
        boxes.append((2*x,2*y+96,2*w,2*h))
        crops.append(cv2.resize(crop,(12,12)))
    return np.asarray(boxes,np.float32).reshape(-1,4),np.asarray(crops,np.uint8).reshape(-1,432)


def attributes(x):
    b,g,r=cv2.split(x.reshape(-1,144,3))
    peak=cv2.max(cv2.max(b,g),r).astype(np.float32)
    mean=peak.mean(1,keepdims=True)
    std=peak.std(1,keepdims=True)
    return np.hstack(((peak-mean)/(std+6),x.astype(np.float32)/90-1))


def aligned_bar(image,box):
    """Reject a long dark divider continuing through both sides of the patch."""
    x,y,r,b=box
    w,h=r-x,b-y
    crop=image[max(0,round(y-.32*h)):round(b+.32*h),
               max(0,round(x-.32*w)):round(r+.32*w)]
    peak=cv2.resize(crop,(28,28)).max(2)
    core=int(np.median(peak[10:18,10:18]))
    if core>65:
        return True
    limit=min(78,core+22)
    for c in cv2.findContours((peak<=limit).astype(np.uint8),cv2.RETR_EXTERNAL,
                              cv2.CHAIN_APPROX_SIMPLE)[-2]:
        l,t,dx,dy=cv2.boundingRect(c)
        if not (l<=15 and l+dx>=13 and t<=15 and t+dy>=13):
            continue
        if dx>=27 or dy>=27 or cv2.contourArea(c)>.88*(dx-1)*(dy-1):
            return True
        if t==0 and dy>=21 and dy>=1.25*dx:
            return True
    return False


class BlackSearch:
    def __init__(self):
        with np.load(Path(__file__).with_name('black_cv_v2.npz'),allow_pickle=False) as data:
            self.layers=[(np.ascontiguousarray(data[f'{i}.weight']),data[f'{i}.bias']) for i in (0,2,4)]

    def predict(self,image):
        proposals,crops=patches(image)
        if not len(crops):
            return []
        x=attributes(crops)
        for i,(w,b) in enumerate(self.layers):
            x=x@w+b
            if i<2:
                np.maximum(x,0,out=x)
        # Local centre offsets and log-size ratios compensate for blurred tips.
        keep=x[:,0]>=-2.2
        x=x[keep]
        p=proposals[keep]
        center=p[:,:2]+(.5+x[:,1:3])*p[:,2:]
        half=.5*p[:,2:]*np.exp(x[:,3:].clip(-1,1))
        scores=1/(1+np.exp(-x[:,0]))
        boxes=np.column_stack((center-half,center+half,scores)).tolist()
        return sorted((a for a in boxes if 0<a[0]<a[2]<639 and 110<a[1]<a[3]<430),
                      key=lambda a:-a[4])

    def detect(self,image,yolo,weak=()):
        if image.shape!=(480,640,3) or image.dtype!=np.uint8:
            return []
        boxes=self.predict(image)
        kept=[]
        def duplicate(b):
            return any(overlap(b,q['xyxy'])>.25 for q in yolo) or any(
                overlap(b,q['xyxy'])>.25 for q in kept)
        for q in sorted(weak,key=lambda q:-q['confidence']):
            box=q['xyxy']
            if q['kind']!='black' or not .20<=q['confidence']<.28 or duplicate(box):
                continue
            if vivid_center(image,box):
                continue
            support=next((a[4] for a in boxes if overlap(a,box)>.25),0)
            kept.append(dict(kind='black',source='yolo+opencv' if support else 'yolo-low',
                             cv_score=support,yolo_score=q['confidence'],xyxy=box))
        for x,y,r,b,score in boxes:
            if score<.88:
                break
            box=[x,y,r,b]
            if min(r-x,b-y)<7 or duplicate(box) or vivid_center(image,box) or aligned_bar(image,box):
                continue
            kept.append(dict(kind='black',source='opencv',cv_score=score,xyxy=box))
        return kept
