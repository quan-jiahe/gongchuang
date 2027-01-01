"""Green pairs in the approach view. Tool contact still requires H2=0 geometry."""
from itertools import combinations

import cv2

from fork_preview import guidance
from gate_map import masks


def pair_hint(image, boxes, far):
    """Return an approach point for two green boxes, never clearance to close."""
    hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv,(36,48,38),(91,255,255))
    candidates = []
    for i,q in enumerate(boxes):
        if q['kind']!='green' or q['confidence']<.40:
            continue
        l,t,r,b = map(round,q['xyxy'])
        if l<4 or r>636 or min(r-l,b-t)<14 or b<(150 if far else 100):
            continue
        crop = green[t:b,l:r]
        if cv2.countNonZero(crop)<.28*crop.size:
            continue
        candidates.append((i,l,t,r,b))
    pairs = []
    for one,two in combinations(candidates,2):
        (i,l,t,r,b),(j,x,y,u,v) = sorted((one,two),key=lambda a:a[4],reverse=True)
        w,h = r-l,b-t
        # The rear cube in 134704 exposed only 40 of the front cube's 92 px.
        if not (.52*w<u-x<1.6*w and .35*h<v-y<1.65*h):
            continue
        gap = max(l,x)-min(r,u)
        if v-y>.45*h and abs(b-v)<.34*h and -.28*w<gap<.30*w:
            layout = 'V'
            cx = (max(l,x)+min(r,u))/2
        elif gap<-.48*min(w,u-x) and -.45*h<t-v<.28*h and b-v>.5*h:
            layout = 'FORK'
            cx = (l+r)/2
        else:
            continue
        pad=max(95,w) if far else w
        if any(k not in (i,j) and a['xyxy'][3]>=b-.3*h
               and a['xyxy'][0]<max(305,cx)+pad and a['xyxy'][2]>min(305,cx)-pad
               for k,a in enumerate(boxes)):
            continue
        pairs.append((-b,abs(cx-305),cx,layout))
    if pairs:
        neg,_,cx,layout = min(pairs)
        return dict(layout=layout,cx=cx,bottom=-neg,dx=cx-(305 if far else 300))
    # An elongated box can justify looking down, never a blind push.
    if far and len(candidates)==1:
        i,l,t,r,b = candidates[0]
        ratio = (r-l)/(b-t)
        if ((1.45<ratio<2.4 or .35<ratio<.55) and boxes[i]['confidence']>=.55
                and not any(k!=i and a['xyxy'][3]>=t for k,a in enumerate(boxes))):
            return dict(layout='V' if ratio>1 else 'FORK',cx=(l+r)/2,bottom=b,dx=(l+r)/2-305)


def tool_view(image, boxes, obs):
    """Keep debris vetoes separate from the double-green pickup veto."""
    plan = obs.get('guidance') or {}
    down = obs.get('pose')=='down'
    if plan.get('reason')=='CHECK FORK SIDE' and not down:
        # Centre-on depth pair. Check both exits, align to the closer free edge.
        planes = masks(image)
        choices = [guidance(*planes,boxes,rear=obs.get('error')=='REAR_GREEN',
                            center_side=s) for s in ('left','right')]
        forks = [q for q in choices if q and q['mode']=='FORK']
        if forks:
            plan = min(forks,key=lambda q:abs(q['aim'][0]-q['tip'][0]))
    if plan:
        obs['guidance'] = plan
    if obs.get('pose') not in ('open','down'):
        return 'POSE'
    if obs.get('error') in ('BAD_BOX','FOREIGN') or obs.get('dark_object'):
        return 'FOREIGN'
    for q in boxes:
        l,t,r,b = q['xyxy']
        if q['kind']!='green' and l<575 and r>40 and (b>=190 or q['kind']=='danger'):
            return 'OBSTACLE_'+q['kind']
    if plan.get('mode')=='HOLD':
        return plan['reason']


def separate_target(image, boxes, rows, previous=None):
    """Require a visible gap, even when both cleared cubes are still in one view."""
    greens = [q for q in rows if q['rank'] and q.get('green',0)>=.3
              and boxes[q['index']]['confidence']>=.45 and q['state']!='DANGER']
    if len(greens)<2:
        return
    _,mask,_ = masks(image)
    options = []
    for q in greens:
        index = q['index']
        cx,b = q['center']
        w,h = q['size']
        if not .55<w/h<1.55 or b<165:
            continue
        l,t,r,_ = boxes[index]['xyxy']
        gaps = []
        for j,a in enumerate(boxes):
            if j==index:
                continue
            x,y,u,v = a['xyxy']
            if v<t-.35*h or u<min(cx,300)-1.5*w or x>max(cx,300)+1.5*w:
                continue
            if a['kind']!='green' or v>b+.32*h:
                break
            left,right = round(min(r,u)/2),round(max(l,x)/2)
            top,end = round(max(t,y)/2),round(min(b,v)/2)
            if right-left<.22*w or end-top<.25*h:
                break
            strip = mask[top:end,left:right]
            if cv2.countNonZero(strip)>.22*strip.size:
                break
            gaps.append(2*(right-left))
        else:
            if gaps:
                bonus = 45 if previous is not None and abs(cx-previous)<75 else 0
                options.append((abs(cx-300)-.25*b-bonus,index,cx,b,min(gaps)))
    if options:
        _,i,cx,b,gap = min(options)
        return dict(cx=cx,bottom=b,dx=cx-300,gap_px=gap,confidence=boxes[i]['confidence'])

