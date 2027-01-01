"""Per-frame forward depth order for floor objects in the read-only preview."""
import math

MAX_AGE = .25
KINDS = ('green', 'orange', 'black', 'danger')
# 640x480, manually settled H2=50 only. The gap absorbs return-position error.
# The 30 cm green YOLO bottoms start at 267 px, above the HSV contour.
FAR_ROW, NEAR_ROW = 240, 270
GREEN_NEAR_ROW = 265
TIE_PX = 7


def band50(bottom,kind='green'):
    if bottom >= (GREEN_NEAR_ROW if kind=='green' else NEAR_ROW):
        return 'near'
    if bottom <= FAR_ROW:
        return 'far'
    return 'mid'


def cube_hint(box):
    """Uncalibrated apparent-size hint for one isolated 40 mm cube only.

    Green box heights in the 50 degree logs were 45..51 px at 30 cm and
    27..30 px at 50 cm. Leave the middle unknown. Other poses are unverified.
    """
    if box['kind'] not in ('green','danger'):
        return None
    x,t,r,b=box['xyxy']
    w,h=r-x,b-t
    if not .60<=w/h<=1.65:
        return None
    if box['kind']=='green':
        if h<=32 and w<=37:
            return 'far'
        if h>=44 and w>=40:
            return 'near'
        return None
    if h<=25 and w<=28:
        return 'far'
    if h>=54 and w>=48:
        return 'near'
    return None


def contact_problem(index, boxes):
    """A lower detection covering the bottom edge can truncate the rear box."""
    box=boxes[index]
    x, t, r, b = box['xyxy']
    hidden=False
    for j, other in enumerate(boxes):
        if j == index or other['kind'] not in KINDS:
            continue
        left, top, right, bottom = other['xyxy']
        width=min(right,r)-max(left,x)
        if width<=0:
            continue
        # Coincident class predictions are not two ground contacts. Keep the
        # danger warning independently of subpixel bottom jitter and box order.
        if (box['kind']=='danger') != (other['kind']=='danger'):
            common=width*max(0,min(b,bottom)-max(t,top))
            union=(r-x)*(b-t)+(right-left)*(bottom-top)-common
            if union>0 and common>=.70*union:
                if other['kind']=='danger':
                    return 'danger_conflict'
                continue
        if top <= b <= bottom and width >= .35*(r-x):
            hidden=True
    return 'overlap' if hidden else None


def complete_box(x,t,r,b):
    # Detector coordinates are fractional. E.g. G016 starts at x=0.04..0.21.
    return 1<=x<r<639 and 1<=t<b<479


def tied(delta_y,height_a,height_b):
    return abs(delta_y)<=max(TIE_PX,min(12,.1*max(height_a,height_b)))


def estimate(boxes, width, height, h2, stamp, now, camera=None):
    """Group by forward depth, never by category or confidence. No track memory."""
    out = dict(status='stale', stamp=stamp, valid_until=stamp+MAX_AGE,
               preset=h2, rectified=False, items=[], search_groups=[], skipped=[])
    if not 0 <= now-stamp <= MAX_AGE:
        return out
    if (width,height) != (640,480):
        out['status']='unsupported'
        return out
    rows=[]
    for i, box in enumerate(boxes):
        x,t,r,b=box['xyxy']
        if box['kind'] not in KINDS:
            continue
        if not complete_box(x,t,r,b):
            reason='edge'
        elif min(r-x,b-t)<6:
            reason='tiny'
        elif h2==50 and b<150:
            reason='above_floor'
        else:
            reason=contact_problem(i,boxes)
            if reason is None:
                rows.append((b,i,b-t))
                continue
        out['skipped'].append(dict(box_index=i,reason=reason))
    if rows and camera is not None:
        points=[((boxes[i]['xyxy'][0]+boxes[i]['xyxy'][2])/2,b) for b,i,_ in rows]
        corrected=camera.rectify(points)
        if all(math.isfinite(v) and 0<=v<480 for _,v in corrected):
            rows=[(float(v),i,h) for (_,v),(_,i,h) in zip(corrected,rows)]
            out['rectified']=True
    # On a level floor, a lower contact point means less forward depth for
    # any common pitch. Box height only widens the jitter tolerance for big
    # objects. A wide orange block must not outrank a nearer black pyramid.
    rows.sort(key=lambda q:(-q[0],q[1]))
    groups=[]
    anchor=anchor_size=0
    for bottom,i,size in rows:
        if not groups or not tied(anchor-bottom,size,anchor_size):
            groups.append([])
            anchor,anchor_size=bottom,size
        kind=boxes[i]['kind']
        if kind!='danger':
            groups[-1].append(i)
        x,_,r,raw_bottom=boxes[i]['xyxy']
        out['items'].append(dict(box_index=i,kind=kind,rank=len(groups),
                                 band=band50(raw_bottom,kind) if h2==50 else None,
                                 size_hint=cube_hint(boxes[i]) if h2!=50 and len(boxes)==1 else None,
                                 offset_px=round((x+r-width)/2,1)))
    out['search_groups']=[g for g in groups if g]
    out['status']='empty' if not rows else 'single' if len(rows)==1 else 'ranked'
    return out


def label(item, status):
    if item['size_hint']:
        return '~'+item['size_hint'][0].upper()
    rank=str(item['rank']) if status=='ranked' else ''
    band=item['band']
    return (rank+(band[0].upper() if band else '')) or '-'


def describe(order):
    summary=' '.join(f"{q['kind']}[{q['box_index']}]={label(q,order['status'])}"
                     for q in order['items'])
    return f"ORDER {order['status']} {summary} search={order['search_groups']} skipped={len(order['skipped'])}"


def paint_order(cv2, image, boxes, order, skip_green=False):
    for item in order['items']:
        if skip_green and item['kind']=='green':
            continue
        text=label(item, order['status'])
        if text=='-':
            continue
        x,_,_,b=boxes[item['box_index']]['xyxy']
        origin=(min(598,round(x)+2), min(475,round(b)+14))
        for color,thickness in (((0,0,0),3),((255,255,255),1)):
            cv2.putText(image,text,origin,0,.44,color,thickness,cv2.LINE_AA)
