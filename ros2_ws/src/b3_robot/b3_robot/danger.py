"""Unfiltered detector reports AND/OR independent light-blue pixel evidence."""
import math


PIXELS=('hsv_low','hsv_high','min_pixels','max_pixels','min_fill','max_aspect','min_confidence')
MOTION=('front_m','swing_m','pad_m','near_y_0','near_y_90','clear_frames','hold_s','retreat_s','divert_deg')


def blank_danger():
    return dict.fromkeys(PIXELS+MOTION)


def number(x):
    return type(x) in (float,int) and math.isfinite(x)


def validate_danger(cfg,pixels_only=False):
    if not isinstance(cfg,dict):
        raise ValueError('danger')
    for key in (PIXELS if pixels_only else PIXELS+MOTION):
        if key.startswith('hsv'):
            if not isinstance(cfg.get(key),list) or len(cfg[key])!=3:
                raise ValueError('danger.'+key)
        elif not number(cfg.get(key)):
            raise ValueError('danger.'+key)
    if not all(type(a) is type(b) is int and 0<=a<=b<=cap
               for a,b,cap in zip(cfg['hsv_low'],cfg['hsv_high'],(179,255,255))):
        raise ValueError('danger.hsv')
    if not (0<cfg['min_pixels']<=cfg['max_pixels']<=640*480 and
            0<cfg['min_fill']<=1 and cfg['max_aspect']>=1 and
            0<=cfg['min_confidence']<=1):
        raise ValueError('危险块图像阈值越界')
    if pixels_only:
        return True
    if not (0<cfg['swing_m']<=cfg['front_m']
            and cfg['pad_m']>0 and 0<cfg['near_y_0']<480 and 0<cfg['near_y_90']<480
            and type(cfg['clear_frames']) is int and cfg['clear_frames']>=2
            and 0<cfg['hold_s']<15 and 0<cfg['retreat_s']<=5 and 0<cfg['divert_deg']<=180):
        raise ValueError('危险块检测或避让参数越界')
    return True


def detect(image,boxes,cfg):
    """A low score weakens evidence, never erases it. Invalid is distinct from clear."""
    objects=[]
    try:
        validate_danger(cfg,pixels_only=True)
        import cv2
        import numpy as np
        if image.shape!=(480,640,3) or image.dtype!=np.uint8:
            raise ValueError('图像尺寸或格式')
        for box in boxes:
            if box['kind']!='danger':
                continue
            score=float(box['confidence'])
            x,y,r,b=map(float,box['xyxy'])
            if not (0<=x<r<=640 and 0<=y<b<=480 and 0<=score<=1):
                raise ValueError('异常检测框')
            objects.append(dict(xyxy=[x,y,r,b],source='yolo',confidence=score,
                                uncertain=score<cfg['min_confidence'],pixels=None))
        hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
        # Count on the raw image. Morphological opening could erase a visible sliver.
        mask=cv2.inRange(hsv,tuple(cfg['hsv_low']),tuple(cfg['hsv_high']))
        stats=cv2.connectedComponentsWithStats(mask)[2]
        for x,y,w,h,n in stats[1:].tolist():
            if n<cfg['min_pixels']:
                continue
            uncertain=(n>cfg['max_pixels'] or max(w/h,h/w)>cfg['max_aspect']
                       or n/(w*h)<cfg['min_fill'])
            incoming=[x,y,x+w,y+h]
            for item in objects:
                a,b,r,s=item['xyxy']
                if item['source']=='yolo' and min(r,x+w)>max(x,a) and min(s,y+h)>max(y,b):
                    item.update(source='both',pixels=n,uncertain=uncertain,
                                xyxy=[min(a,x),min(b,y),max(r,x+w),max(s,y+h)])
                    break
            else:
                objects.append(dict(xyxy=incoming,source='hsv',uncertain=uncertain,
                                    pixels=n,confidence=None))
        return dict(valid=True,objects=objects)
    except (AttributeError,KeyError,TypeError,ValueError,OverflowError,ImportError) as e:
        return dict(valid=False,objects=objects,reason=str(e))


def overlaps(a,b):
    return a[0]<b[2] and a[2]>b[0] and a[1]<b[3] and a[3]>b[1]


def assess(report,pose,model,v,cfg,h2,panels=()):
    """Use both floor coordinates and the tested image footprint, before actuating."""
    from .race_view import ground
    areas=[pose['pocket'],*pose['wings']]
    left=min(a[0] for a in areas)-v['margin_px']
    right=max(a[2] for a in areas)+v['margin_px']
    width=v['sweep_m']+cfg['pad_m']
    out=dict(valid=report['valid'],front=False,spin=False,contact=False,
             away=1,sources=[],objects=report['objects'])
    nearest=math.inf
    for obj in report['objects']:
        box=obj['xyxy']
        x,y,r,b=box
        # Only a broad HSV-only panel bounded by a verified pair, black divider
        # and two purple lips can be background. A YOLO report always survives.
        if (obj['source']=='hsv' and obj['uncertain'] and obj['pixels']>cfg['max_pixels']
                and any(list(p)==list(box) for p in panels)
                and not any(overlaps(box,q) for q in areas)):
            obj['panel']=True
            continue
        contact=any(overlaps(box,a) for a in areas)
        pt=ground(model,box)
        near=b>=cfg['near_y_'+str(h2)]
        front=contact or (near and r>left and x<right)
        spin=contact or near
        if pt:
            f,l=pt
            radius=math.hypot(f,l)
            # Test the near corners too. A wide object can clip a wing while its
            # centre lies outside the straight corridor.
            points=[pt]
            for edge in (x,r):
                p=ground(model,[edge,y,edge,b])
                if p:
                    points.append(p)
            obj['floor']=points
            front |= any(a<=cfg['front_m'] and abs(c)<=width for a,c in points)
            spin |= any(math.hypot(a,c)<=cfg['swing_m']+cfg['pad_m'] for a,c in points)
        else:
            # An unprojectable central object cannot be cleared by a missed bottom edge.
            front |= r>left and x<right
            radius=0 if near else math.inf
        obj.update(front=front,spin=spin,contact=contact)
        if not (front or spin):
            continue
        if radius<=nearest:
            nearest=radius
            out['away']=-1 if (x+r)/2<=320 else 1
        out['front'] |= front
        out['spin'] |= spin
        out['contact'] |= contact
        out['sources'].append(obj['source'])
    return out
