"""Only independent SEARCH empty-scoop candidate scoring. Never reject a danger or alter loads."""
import cv2,numpy as np
import math
def features(img,cls,box):
    x,y,u,v=box
    a,b=max(0,int(x)),max(0,int(y));c,d=min(640,math.ceil(u)),min(480,math.ceil(v))
    patch=img[b:d,a:c]
    if min(patch.shape[:2])<6:return (0,0,0)
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    low,high={2:((0,0,0),(179,145,95)),3:((32,60,38),(90,255,255)),4:((3,90,65),(26,255,255))}[cls]
    mask=cv2.inRange(hsv,low,high)
    area=mask.size
    cov=cv2.countNonZero(mask)/area
    if cov<.08:return cov,0.,0.
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:return cov,0.,0.
    top=max(contours,key=cv2.contourArea);shape=cv2.contourArea(top)/area
    hue_detail=cv2.mean(hsv,mask=mask)
    if cls==2:
        context=img[max(0,b-3):d+3,max(0,a-3):c+3]
        cue=max(0.,float(cv2.mean(cv2.cvtColor(context,cv2.COLOR_BGR2HSV))[2]-hue_detail[2])/100.)
    else:cue=hue_detail[1]/255
    return cov,shape,cue

def confirm(score,fts,rule):
    cutoff,cov,shape,cue=rule
    return score>=cutoff and fts[0]>=cov and fts[1]>=shape and fts[2]>=cue
