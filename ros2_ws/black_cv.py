"""Black tetrahedron proposals for the read-only 640x480 camera preview."""
from pathlib import Path

import cv2
import numpy as np


def proposals(image):
    """Look for dark islands at multiple exposures, before any preview drawing."""
    if image.shape != (480,640,3) or image.dtype != np.uint8:
        return []
    b,g,r=cv2.split(image)
    peak=cv2.max(cv2.max(b,g),r)
    seen=set()
    result=[]
    for limit in (24,38,55,78,105):
        mask=cv2.threshold(peak,limit,255,cv2.THRESH_BINARY_INV)[1]
        for contour in cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[-2]:
            x,y,w,h=cv2.boundingRect(contour)
            if not (6<=w<=130 and 8<=h<=165 and .32*h<=w<=1.7*h):
                continue
            if x<2 or y<2 or x+w>=639 or y+h>=479:
                continue
            box=(x,y,x+w,y+h)
            if box in seen:
                continue
            area=cv2.contourArea(contour)
            if not .22*w*h<=area<=.92*w*h:
                continue
            seen.add(box)
            # The top-level contour can be a bright hole in the threshold mask.
            if not mask[y+h//2,x+w//2]:
                continue
            result.append(box)
    return result


def features(image,boxes):
    """Normalize local contrast so background colour cannot dominate shape."""
    features=[]
    for x,y,r,b in boxes:
        w,h=r-x,b-y
        dx,dy=round(.32*w),round(.32*h)
        patch=image[max(0,y-dy):b+dy,max(0,x-dx):r+dx]
        features.append(cv2.resize(patch,(12,12),interpolation=cv2.INTER_AREA))
    patches=np.asarray(features,np.float32).reshape(-1,12,12,3)
    gray=patches.mean(axis=3)
    contrast=(gray-gray.mean(axis=(1,2),keepdims=True))/(gray.std(axis=(1,2),keepdims=True)+5)
    return contrast.reshape(-1,144)


def overlap(a,b):
    common=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return common/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-common)


def vivid_center(image,box):
    """Reject saturated, well-lit faces even if the main detector missed the colour."""
    x,y,r,b=box
    dx,dy=.3*(r-x),.3*(b-y)
    patch=image[max(0,round(y+dy)):round(b-dy),max(0,round(x+dx)):round(r-dx)]
    if not patch.size:
        return True
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    return cv2.countNonZero(cv2.inRange(hsv,(0,105,65),(179,255,255)))>.6*patch.shape[0]*patch.shape[1]


class BlackCV:
    def __init__(self):
        with np.load(Path(__file__).with_name('black_cv_weights.npz'),allow_pickle=False) as data:
            self.layers=[(np.ascontiguousarray(data[f'{i}.weight']),data[f'{i}.bias']) for i in (0,2,4)]

    def scores(self,x):
        for i,(w,b) in enumerate(self.layers):
            x=x@w+b
            if i<2:
                np.maximum(x,0,out=x)
        return 1/(1+np.exp(-np.clip(x.ravel(),-30,30)))

    def merge(self,boxes,scores,yolo,weak):
        """Return supplemental boxes only. Keep original YOLO boxes first."""
        kept=[]
        def duplicate(b):
            return any(overlap(b,q['xyxy'])>.25 for q in yolo) or any(
                overlap(b,q['xyxy'])>.25 for q in kept)
        for q in sorted(weak,key=lambda q:-q['confidence']):
            box=q['xyxy']
            if q['kind']!='black' or not .20<=q['confidence']<.28 or duplicate(box):
                continue
            support=max((float(s) for b,s in zip(boxes,scores)
                         if s>=.10 and overlap(b,box)>.25),default=0)
            kept.append(dict(kind='black',source='yolo+opencv' if support else 'yolo-low',
                             cv_score=support,yolo_score=q['confidence'],xyxy=box))
        for i in np.argsort(-scores,kind='stable'):
            score=float(scores[i])
            if score<.55:
                break
            x,y,r,b=map(float,boxes[i])
            w,h=r-x,b-y
            if min(w,h)<11 or y<120 or b>=430:
                continue
            # Dark segmentation often loses the narrow apex to motion blur.
            box=[max(0.,x-.1*w),y-.25*h,min(640.,r+.1*w),b+.1*h]
            if duplicate(box):
                continue
            kept.append(dict(kind='black',source='opencv',cv_score=score,xyxy=box))
        return kept

    def detect(self,image,yolo,weak=()):
        if image.shape!=(480,640,3) or image.dtype!=np.uint8:
            return []
        boxes=proposals(image)
        # Skip cluttered masks rather than spend the frame on thousands of patches.
        if len(boxes)>160:
            boxes=[]
        scores=self.scores(features(image,boxes)) if boxes else np.empty(0)
        return [q for q in self.merge(boxes,scores,yolo,weak) if not vivid_center(image,q['xyxy'])]


def paint_candidates(image,extras):
    for q in extras:
        x,y,r,b=map(round,q['xyxy'])
        tag={'yolo-low':'LOW','yolo+opencv':'Y+CV','opencv':'CV'}[q['source']]
        cv2.rectangle(image,(x,y),(r,b),(250,250,250),2)
        cv2.rectangle(image,(x,y),(r,b),(0,0,0),1)
        for color,width in [((0,0,0),3),((255,255,255),1)]:
            cv2.putText(image,'black? '+tag,(max(0,min(x,537)),max(y-4,14)),
                        0,.4,color,width,cv2.LINE_AA)
