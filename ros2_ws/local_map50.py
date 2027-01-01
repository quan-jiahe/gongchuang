"""Read-only, vehicle-facing map of the current frame at H1 120 / H2 50."""
from collections import deque
import math
import statistics

import cv2
import numpy as np

from green50_2d import Gauge2D, RIMS, rim_height, rim_profile
from range_order import complete_box

MAX_AGE = .25
COLORS = {'green':(90,225,116), 'orange':(32,160,255),
          'black':(0,0,0), 'danger':(255,207,117)}
D_ROW=RIMS['D'][0]


def map_rim(image):
    """Allow a small upward translation of D only for the live search inset."""
    profile=rim_profile(image)
    height=rim_height(profile)
    if height is not None or profile is None:
        return height
    y=np.asarray(rim_profile(image,top=380))
    valid=y>0
    if valid.sum()<135:
        return None
    offset=RIMS['D'][1]-np.median(y[valid])
    if not 0<offset<=16:
        return None
    # Verify the complete translated V, including the apex and both wings.
    matched=rim_height(np.where(valid,y+offset,0))
    if matched is None:
        return None
    row=matched-offset
    return row if D_ROW-15<=row<D_ROW else None


def draw_block(panel, center, kind):
    """Preliminary-round symbols, not estimates of footprint or yaw."""
    x,y=center
    if kind=='black':
        triangle=np.array([[x,y-6],[x-6,y+4],[x+6,y+4]],np.int32)
        cv2.fillConvexPoly(panel,triangle,COLORS[kind])
        cv2.polylines(panel,[triangle],True,(245,245,245),1,cv2.LINE_AA)
    else:
        w,h=(6,3) if kind=='orange' else (4,4)
        cv2.rectangle(panel,(x-w,y-h),(x+w,y+h),COLORS[kind],-1)


class LocalMap50:
    def __init__(self):
        self.gauge = Gauge2D()
        self.rim = deque(maxlen=3)
        self.last = None
        self.focus = None

    def observe(self, image, boxes, stamp, now, black_candidates=()):
        """Estimate bottom-centre positions. No dead reckoning or stale targets."""
        data = dict(stamp=stamp, valid_until=stamp+MAX_AGE, status='STALE',
                    objects=[], target_index=None, unmapped=[], rim_y=None,black_hints=[])
        if self.last is not None and stamp-self.last > MAX_AGE:
            self.rim.clear()
            self.focus = None
        if not 0 <= now-stamp <= MAX_AGE or (self.last is not None and stamp<=self.last):
            self.rim.clear()
            self.focus = None
            return data
        self.last = stamp
        height = map_rim(image)
        if height is None:
            self.rim.clear()
            self.focus = None
            data['status'] = 'CHECK V'
            data['unmapped'] = list(range(len(boxes)))
            return data
        self.rim.append(height)
        data['rim_y'] = round(height,2)
        if len(self.rim)<3 or max(self.rim)-min(self.rim)>2:
            self.focus = None
            data['status'] = 'SETTLING'
            return data
        height = statistics.median(self.rim)
        approximate=height<D_ROW
        data.update(status='APPROX' if approximate else 'OK',rim_y=round(height,2))
        # D -> B: the six floor marks moved ~24 px for 33.5 px of rim travel.
        # Shift the point into D before applying the existing hull and projection.
        shift=max(0.,D_ROW-height)*.70
        def locate(u,v):
            return self.gauge.locate(u,v+shift,max(D_ROW,height))
        # Only overlay hints. Never mix their indices or scores with primary detections.
        for i,q in enumerate(black_candidates):
            x,t,r,b=q['xyxy']
            if q['kind']!='black' or not complete_box(x,t,r,b):
                continue
            xy=locate((x+r)/2,b)
            if xy is not None:
                data['black_hints'].append(dict(candidate_index=i,right_cm=round(float(xy[0]),2),
                                                mat_forward_cm=round(float(xy[1]),2)))
        candidates = []
        for i,box in enumerate(boxes):
            x,t,r,b = box['xyxy']
            if not (box['kind'] in COLORS and complete_box(x,t,r,b)):
                data['unmapped'].append(i)
                continue
            xy = locate((x+r)/2,b)
            if xy is None:
                data['unmapped'].append(i)
                continue
            right,forward = map(float,xy)
            item = dict(kind=box['kind'],box_index=i,right_cm=round(right,2),
                        mat_forward_cm=round(forward,2))
            data['objects'].append(item)
            if box['kind']!='green' or box['confidence']<.55:
                continue
            # A focus marker is only a search preference, never a clear-path signal.
            if any(j!=i and min(r,other['xyxy'][2])>max(x,other['xyxy'][0])
                   and min(b,other['xyxy'][3])>max(t,other['xyxy'][1])
                   for j,other in enumerate(boxes)):
                continue
            candidates.append((forward+abs(right),len(data['objects'])-1,(right,forward)))
        # Keep a preference only if a new observation is nearby and competitive.
        if candidates:
            best = min(candidates)
            if self.focus is not None:
                near = min(candidates,key=lambda c:math.dist(c[2],self.focus))
                if math.dist(near[2],self.focus)<=5 and near[0]<=best[0]+3:
                    best = near
            _,data['target_index'],self.focus = best
        else:
            self.focus = None
        return data


def paint_map(image, data, boxes):
    """Small top-down inset. Mat ticks are in cm and the right side is positive."""
    if image.shape != (480,640,3):
        return
    panel = image[30:294,464:636]
    # Keep right-hand detections visible through the inset.
    cv2.addWeighted(panel,.22,np.full_like(panel,(35,28,21)),.78,0,panel)
    def label(text, x, y, color=(226,223,211)):
        cv2.putText(panel,text,(x,y),0,.39,color,1,cv2.LINE_AA)
    def point(right,forward):
        return round(88+2.5*right),round(226-2.5*forward)
    for x in range(-20,21,10):
        cv2.line(panel,point(x,0),point(x,80),(105,96,84) if x==0 else (62,53,45))
    for f in range(0,81,10):
        cv2.line(panel,point(-20,f),point(20,f),(62,53,45))
        if f%20==0:
            label(str(f),6,point(0,f)[1]+4)
    approx=data['status']=='APPROX'
    title='~cm APPROX  V ' if approx else 'MAT cm     V '
    label(title+(f"{data['rim_y']:.1f}" if data['rim_y'] is not None else '--'),6,16,
          (0,205,255) if approx else (226,223,211))
    label('-20',26,240)
    label('0',84,240)
    label('+20',124,240)
    bottom = data['status']
    if bottom in ('OK','APPROX'):
        bottom=f"MAP {len(data['objects'])}/{len(boxes)}  ?{len(data['black_hints'])}"
    for hint in data['black_hints']:
        px,py=point(hint['right_cm'],hint['mat_forward_cm'])
        triangle=np.array([[px,py-6],[px-6,py+4],[px+6,py+4]],np.int32)
        cv2.polylines(panel,[triangle],True,(255,255,255),1,cv2.LINE_AA)
        label('?',px+6,py)
    for j,item in enumerate(data['objects']):
        x,f = item['right_cm'],item['mat_forward_cm']
        p = point(x,f)
        if j==data['target_index']:
            bottom = f'R {x:+.1f}  F {f:.1f}'
            cv2.circle(panel,p,8,(255,255,255),1,cv2.LINE_AA)
            l,t,r,b = boxes[item['box_index']]['xyxy']
            cv2.drawMarker(image,(round((l+r)/2),round(b)),(255,255,255),cv2.MARKER_CROSS,12,2)
        draw_block(panel,p,item['kind'])
    label(bottom,7,257)
