"""Estimate left-hand material half from an unmirrored 640x480 camera frame.

Only pixel evidence. Confirmation still needs an empty baseline, release,
withdrawal, an empty pocket, and repeated observations in the mission layer.
"""
import math


def _mask(hsv, ranges, cv2, np):
    if not isinstance(ranges, (list, tuple)) or not ranges:
        raise ValueError('missing HSV')
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for low, high in ranges:
        if (len(low) != 3 or len(high) != 3 or
                any(type(a) is not int or type(b) is not int or not 0 <= a <= b <= top
                    for a, b, top in zip(low, high, (179, 255, 255)))):
            raise ValueError('invalid HSV')
        mask |= cv2.inRange(hsv, tuple(low), tuple(high))
    return mask


def _lip(rect, purple, fraction, np):
    x, y, w, h = rect
    # Purple crest below each team panel. Use the inner edge, not the outer
    # edge, so a green box balanced on the rail is not counted as delivered.
    top = y+h
    rows = np.count_nonzero(purple[top:top+h, x:x+w], axis=1)
    hits = np.flatnonzero(rows >= fraction*w)
    return top+int(hits[0]) if len(hits) else None


def _pair(panels, purple, black, cfg, cv2, np, detailed=False):
    _, _, stats, _ = cv2.connectedComponentsWithStats(panels)
    candidates = []
    for x, y, w, h, area in stats[1:].tolist():
        if area < cfg['min_area'] or x == 0 or y == 0 or x+w >= panels.shape[1]:
            continue
        rect = x,y,w,h
        edge = _lip(rect,purple,cfg['lip_fraction'],np)
        if edge is not None:
            candidates.append((rect,edge,area))
    candidates.sort()
    pairs = []
    for i, (left, ly, size) in enumerate(candidates):
        x,y,w,h = left
        for (a,b,c,d), ry, other in candidates[i+1:]:
            if not 0 < a-x-w < min(w,c):
                continue
            top, bottom = max(y,b), min(y+h,b+d)
            if bottom <= top:
                continue
            dark = black[top:bottom, x+w:a]
            if cv2.countNonZero(dark) < cfg['divider_fraction'] * dark.size:
                continue
            pairs.append((size+other, left, ly, ry, (a,b,c,d)))
    if not pairs:
        return None
    pairs.sort(reverse=True)
    if len(pairs)>1 and pairs[0][0]==pairs[1][0]:
        return None
    return pairs[0][1:] if detailed else pairs[0][1:4]


def _evidence(pair, boxes, cfg, width, height):
    (x,y,w,_), lip, other_lip = pair
    aim = x+w/2
    margin = cfg['inset_px']
    level = abs(lip-other_lip) <= cfg['level_px']
    blocked = False
    inside = []
    approaching = []
    for box in boxes:
        a,b,c,d = map(float,box['xyxy'])
        if box['kind']=='green':
            # A detector may crop a visible green face at the lip. Require both
            # the YOLO extent and the color component to clear all four edges.
            bounds = (box.get('adhesion') or {}).get('bounds')
            if bounds is not None:
                u,v,r,s = map(float,bounds)
                if not (0<=u<r<=width and 0<=v<s<=height):
                    raise ValueError('invalid component')
                a,b,c,d = min(a,u),min(b,v),max(c,r),max(d,s)
        if not (0 <= a < c <= width and 0 <= b < d <= height):
            raise ValueError('invalid box')
        if box['kind']=='green' and box.get('in_pocket'):
            continue
        fully_in = (a>x+margin and c<x+w-margin and b>y+margin and d<lip-margin)
        if fully_in and box['kind']=='green':
            inside.append(box)
            continue
        # Cover the swept image corridor from the camera centre to the lip.
        # A closer object can intersect it even when its centre is off-axis.
        p = min(1., max(0., (d-lip)/(height-lip)))
        mid = aim + (width/2-aim)*p
        if d <= y or a >= mid+w/2+margin or c <= mid-w/2-margin:
            continue
        if box['kind']=='green' and d>=lip-margin:
            approaching.append(box)
        else:
            blocked = True
    # One green can be our cargo crossing the lip. An explicit pocket flag
    # distinguishes that cargo while carrying. Additional pieces block.
    carried = any(q.get('in_pocket') and q['kind']=='green' for q in boxes)
    blocked |= len(approaching) + len(inside) + int(carried) > 1
    single = (len(inside)==1 and (inside[0].get('adhesion') or {}).get('state')=='single'
              and 0 < float(inside[0].get('confidence',0)) <= 1)
    return dict(dx=aim-width/2, lip_y=lip, level=level, blocked=bool(blocked),
                inside=len(inside), delivered=bool(level and single and not blocked))


def locate_zones(image, boxes, cfg):
    """Return per-team material-side observations. Missing calibration gives {}."""
    try:
        if any(type(cfg.get(k)) not in (float,int) or not math.isfinite(cfg[k]) or cfg[k]<0
               for k in ('min_area','divider_fraction','lip_fraction','level_px','inset_px')):
            return {}
        if not (0<cfg['divider_fraction']<=1 and 0<cfg['lip_fraction']<=1
                and cfg['min_area']>0 and image.shape==(480,640,3)):
            return {}
        import numpy as np
        import cv2
        if image.dtype != np.uint8:
            return {}
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        black = _mask(hsv,cfg['black'],cv2,np)
        purple = _mask(hsv,cfg['purple'],cv2,np)
        result = {}
        for team in ('red','blue'):
            if not cfg.get(team):
                continue
            pair = _pair(_mask(hsv,cfg[team],cv2,np),purple,black,cfg,cv2,np)
            if pair is not None:
                result[team] = _evidence(pair,boxes,cfg,image.shape[1],image.shape[0])
        return result
    except (KeyError,ValueError,ImportError,TypeError,AttributeError,OverflowError):
        return {}
