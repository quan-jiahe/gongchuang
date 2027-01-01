"""Per-frame evidence for repeated deliveries, in an unmirrored camera image."""
from .race_zone import _mask, _pair
from .danger import overlaps


def panels(image,z):
    import cv2
    import numpy as np
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    purple=_mask(hsv,z['purple'],cv2,np)
    black=_mask(hsv,z['black'],cv2,np)
    out={}
    for team in ('red','blue'):
        match=_pair(_mask(hsv,z[team],cv2,np),purple,black,z,cv2,np,detailed=True)
        if not match:
            continue
        (x,y,w,h),lip,other,(u,v,r,b)=match
        out[team]=dict(material=[x,y,x+w,lip],injured=[u,v,u+r,other],
                       panels=[[x,y,x+w,y+h],[u,v,u+r,v+b]],
                       level=abs(lip-other)<=z['level_px'])
    return out


def side(kind):
    return 'injured' if kind=='orange' else 'material'


def bounds(box):
    a,b,r,s=box['xyxy']
    x,y,u,v=(box.get('adhesion') or {}).get('bounds',box['xyxy'])
    return [min(a,x),min(b,y),max(r,u),max(s,v)]


def occupied(box,field):
    for z in field.values():
        a,b,_,s=z['material']
        _,y,r,v=z['injured']
        if overlaps(bounds(box),[a,min(b,y),r,max(s,v)]):
            return True
    return False


def observe_zone(pair,boxes,cfg,kind,clearance):
    """Return occupancy along with a free aiming point on the requested half."""
    from .race_view import contains
    margin=cfg['inset_px']
    dest=side(kind)
    x,y,r,lip=pair[dest]
    counts=dict(green=0,black=0,orange=0)
    positions={k:[] for k in counts}
    seen=[]
    slots=[(x+margin,r-margin)]
    pending=[]
    on_lip=[]
    ambiguous=invalid=False
    for box in boxes:
        if box.get('in_pocket'):
            continue
        rect=bounds(box)
        a,b,c,d=rect
        k=box['kind']
        halves=[s for s in ('material','injured') if overlaps(rect,pair[s])]
        # An item in transit over the intended lip cannot count as delivered.
        # Allow just that one to remain in the push corridor, never a neighbour.
        if (halves==[dest] and k==kind and a>=x+margin and c<=r-margin
                and b>=y+margin and d>lip-margin):
            pending.append(box)
            on_lip.append(box)
            ambiguous=True
            continue
        if not halves:
            pending.append(box)
            continue
        if (k not in counts or halves!=[side(k)] or not contains(pair[side(k)],rect,margin)
                or (box.get('adhesion') or {}).get('state')!='single'
                or any(overlaps(rect,old) for old in seen)):
            invalid=ambiguous=True
            continue
        seen.append(rect)
        counts[k]+=1
        l,_,right,_=pair[side(k)]
        positions[k].append(((a+c)*.5-l)/(right-l))
        if dest==side(k):
            # Keep the projected column of each existing item free of new pushes.
            remaining=[]
            for lo,hi in slots:
                if lo<a-margin:
                    remaining.append((lo,min(hi,a-margin)))
                if hi>c+margin:
                    remaining.append((max(lo,c+margin),hi))
            slots=remaining
    lo,hi=max(slots,key=lambda ab:ab[1]-ab[0],default=(x,x))
    aim=(lo+hi)*.5
    crowded=hi-lo<clearance
    corridor=[]
    for box in pending:
        a,b,c,d=bounds(box)
        if d<y or a>=max(aim,320)+clearance/2 or c<=min(aim,320)-clearance/2:
            continue
        corridor.append(box)
    crossing=False
    if len(corridor)==1 and not crowded and (not on_lip or on_lip==corridor):
        one=corridor[0]
        a,b,c,d=bounds(one)
        crossing=(one['kind']==kind and (one.get('adhesion') or {}).get('state')=='single'
                  and lo<=a and c<=hi and a<=320+cfg['align_px'] and c>=320-cfg['align_px'])
    blocked=crowded or bool(corridor)
    for xs in positions.values():
        xs.sort()
    return dict(dx=aim-320, lip_y=lip,level=pair['level'],counts=counts,positions=positions,
                slot=[(lo-x)/(r-x),(hi-x)/(r-x)],blocked=blocked,axis=(320-x)/(r-x),
                crossing=crossing and not invalid,obstacle=bool(corridor),crowded=crowded,
                ambiguous=ambiguous,inside=counts[kind],
                delivered=pair['level'] and not ambiguous and counts[kind]>0)


def delta(before,after,kind,tolerance):
    """Match the original occupants in normalized panel coordinates, require one addition."""
    if (not before or not after or after['ambiguous'] or before['ambiguous']
            or after.get('obstacle') or not after['delivered'] or not after['level'] or not before['level']):
        return False
    for k in ('green','black','orange'):
        old,new=before['positions'][k],after['positions'][k]
        if (len(old)!=before['counts'][k] or len(new)!=after['counts'][k]
                or len(new)!=len(old)+int(k==kind)):
            return False
        def coincides(values):
            return all(abs(a-b)<=tolerance for a,b in zip(old,values))
        if k!=kind:
            if not coincides(new):
                return False
        else:
            left,right=before['slot']
            possible=[i for i,val in enumerate(new) if left<val<right
                      and coincides(new[:i]+new[i+1:])]
            if len(possible)!=1:
                return False
    return True
