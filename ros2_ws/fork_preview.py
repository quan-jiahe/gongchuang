"""H2=0 separation geometry. Half-resolution masks in, camera pixels out."""
import cv2
import numpy as np

import gate_pixels as pixels

# Hardware marks are drawing / tool selection references, never pose acceptance tests.
TIPS = (pixels.LEFT[0], pixels.RIGHT[0])
APEX = ((pixels.OUTER[2][0]+pixels.OUTER[3][0])//2, pixels.OUTER[2][1])
# Display dead band only. The centred 130011 observations stayed within 7 px.
ALIGN_PX = 12


def _valley(light, green, lo, hi):
    """Find a narrow dark crease with lit green on both sides across many scan lines."""
    h,w=light.shape
    d=min(10,max(4,w//10))
    a,b=max(d,int(lo*w)),min(w-d,int(hi*w))
    if b<=a:
        return None
    left,right=slice(a-d,b-d),slice(a+d,b+d)
    shoulder=np.minimum(light[:,left],light[:,right])
    contrast=cv2.subtract(shoulder,light[:,a:b])
    contrast[(green[:,left]==0)|(green[:,right]==0)]=0
    strong=contrast.max(axis=1)>=30
    if np.count_nonzero(strong)<.46*h:
        return None
    at=contrast[strong].argmax(axis=1)+a
    mid=int(np.median(at))
    if np.count_nonzero(abs(at-mid)<=max(3,.07*w))>=.42*h:
        return mid


def _tone_step(light):
    # Two touching top faces can differ slightly in brightness without a
    # black line between them. Require a persistent, localised step.
    h,w=light.shape
    lo,hi=round(.36*w),round(.64*w)
    a=light[h//9:2*h//3].astype(np.int16)
    diff=a[:,lo-4:hi-4]-a[:,lo+4:hi+4]
    score=np.abs(np.mean(np.clip(diff,-16,16),axis=0))
    peak=int(score.argmax())
    if score[peak]>=6 and score[peak]>np.median(score)+3:
        return lo+round(float(np.median(np.flatnonzero(score>=.8*score[peak]))))


def _joined(v,green,rect,hits,down):
    """A large green blob alone is insufficient. Look for a real split or two boxes."""
    x,y,r,b=rect
    w,h=r-x,b-y
    if w>=1.34*h and w>=65:
        if down:
            # Exclude a merged duplicate spanning both independently detected cubes.
            if len(hits)>2:
                hits=[a for a in hits if a[2]-a[0]<.78*w]
            if len(hits)>2:
                # A shorter top-face detection can duplicate a whole cube.
                hits=[a for a in hits if not any(
                    abs(a[0]+a[2]-b[0]-b[2])<.2*w and abs(a[1]-b[1])<.2*h and
                    a[3]<b[3] for b in hits)]
                if len(hits)>2:
                    return None
        if len(hits)==2:
            (l,t,u,f),(p,q,s,z)=sorted(hits)
            level=abs(f-z)<.30*h or (down and abs(t-q)<.15*h)
            if (level and abs(p-u)<.18*w and
                    l<x+.22*w and s>r-.22*w and x+.32*w<(p+u)/2<x+.68*w):
                return 'V',(p+u)//2
        ys=slice(y+h//10,b-h//10)
        seam=_valley(v[ys,x:r],green[ys,x:r],.32,.68)
        if seam is not None:
            return 'V',x+seam
        if down and hits:
            step=_tone_step(v[y:b,x:r])
            if step is not None:
                return 'V',x+step
    elif h>=1.24*w and h>=88:
        xs=slice(x+w//4,r-w//4)
        seam=_valley(v[y:b,xs].T,green[y:b,xs].T,.18,.56)
        if seam is not None:
            return 'FORK',y+seam
        if len(hits)==2:
            (l,t,u,f),(p,q,s,z)=sorted(hits,key=lambda a:a[1])
            if (abs(q-f)<.14*h and min(u,s)-max(l,p)>.30*w and
                    t<y+.2*h and z>y+.6*h and y+.18*h<(q+f)/2<y+.56*h):
                return 'FORK',(q+f)//2


def _layout(v,green,parts,hits,down):
    if len(parts)==1:
        return _joined(v,green,parts[0],hits,down)
    # Narrow separation between distinct components. Reject diagonal neighbours.
    (l,t,u,f),(p,q,s,z)=sorted(parts)
    width=min(u-l,s-p)
    height=min(f-t,z-q)
    if (abs(p-u)<=.22*width and abs(f-z)<=.30*height and
            min(f,z)-max(t,q)>.60*height and max(u-l,s-p)<1.6*width):
        return 'V',(p+u)//2
    (_,t,_,f),(_,q,_,z)=sorted(parts,key=lambda a:a[1])
    if (abs(q-f)<=.25*height and min(u,s)-max(l,p)>.53*width and
            z-q>=.8*(f-t) and max(u-l,s-p)<1.9*width):
        return 'FORK',q


def _duplicate(rect,old):
    # The detector sometimes reports both halves of the same near face.
    l,t,u,f=rect
    x,y,r,b=old
    overlap=max(0,min(u,r)-max(l,x))*max(0,min(f,b)-max(t,y))
    return (abs(f-b)<.35*min(f-t,b-y) and
            overlap>.40*min((u-l)*(f-t),(r-x)*(b-y)))


def _fork_tips(v,green):
    """Follow moderate image shifts when both dark arms are visible.

    Never require a template match. If obscured, keep the reference markers.
    """
    dark=np.uint8((v[141:198]<65)&(green[141:198]==0))
    tips=[]
    for side,strip in enumerate((dark[:,:76],dark[:,224:][:,::-1])):
        n,labels,stats,_=cv2.connectedComponentsWithStats(strip)
        if n<=1:
            return TIPS
        i=1+int(np.argmax(stats[1:,4]))
        left,top,w,h,area=stats[i].tolist()
        end=left+w-1
        if area<550 or left>30 or top+h<strip.shape[0]-2 or end>=strip.shape[1]-1:
            return TIPS
        rows=np.nonzero(labels[:,end-1:end+1]==i)[0]
        tips.append((639-2*end if side else 2*end,282+int(2*np.median(rows))))
    dx=[t[0]-ref[0] for t,ref in zip(tips,TIPS)]
    return tips if max(map(abs,dx))<=24 and abs(dx[0]-dx[1])<=12 else TIPS


def _outer_edge(v,green):
    """Top of the lowered bar, in half-resolution pixels."""
    dark=np.uint8((v<85)&(green==0))
    band=cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))[107:155]
    edge=np.where(band.any(axis=0),107+band.argmax(axis=0),155)
    mid=edge[105:183]
    height=int(mid.min())
    tip=int(np.median(np.flatnonzero(mid<=height+1)))+105
    if not (110<=height<=142 and 122<=tip<=165):
        return None
    # The first dark row can span dozens of columns at contact. Retain
    # the measured centre as a prior when the apparent apex is broad.
    return edge,(round((2*APEX[0]+2*tip)/3),2*height)


def _obstructed(obstacles,left,top,right,bottom):
    return any(l<right and u>left and t<bottom and f>top for l,t,u,f in obstacles)


def guidance(v,green,other,boxes,down=False,rear=False,center_side=None):
    """Select the nearer cube's exposed flank, or the near end of a lateral seam.

    All tests use the current unpainted frame. No action, angle or duration is
    produced. Positive X is right as seen from the vehicle.
    """
    apex=APEX
    if down:
        edge=_outer_edge(v,green)
        if edge is None or cv2.countNonZero(green[183:,60:245])>55:
            return None
        limit,apex=edge
        # Only use the faces above the bar. A narrow strip of the same cube
        # can show through under it. Do not treat it as a new target.
        outside=np.arange(240)[:,None]<limit
        green=np.where(outside,green,0)
        v=np.where(outside,v,255)
        other=np.where(outside,other,0)
    # Close small fragments on shadowed faces, keep the original for crease detection.
    joined=cv2.morphologyEx(green,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    stats=cv2.connectedComponentsWithStats(joined)[2][1:]
    parts=[]
    for x,y,w,h,area in stats.tolist():
        if area<500 or min(w,h)<17 or y+h<65:
            continue
        if x+w<=50 or x>=255:
            continue
        if area<.38*w*h or x<3 or x+w>317:
            return None
        parts.append((x,y,x+w,y+h))
    # Ignore isolated background greens beyond a much closer pocket pair.
    if down and parts:
        front=max(part[3] for part in parts)
        parts=[part for part in parts if part[3]>=.8*front]
    elif any(b>=155 for _,_,_,b in parts):
        parts=[part for part in parts if part[3]>=95]
    if not 1<=len(parts)<=2:
        return None
    x,y=min(p[0] for p in parts),min(p[1] for p in parts)
    r,b=max(p[2] for p in parts),max(p[3] for p in parts)
    if b<84:
        return None
    hits=[]
    obstacles=[]
    for box in boxes:
        l,t,u,f=[round(n/2) for n in box['xyxy']]
        if box['kind']!='green':
            obstacles.append((l,t,u,f))
        elif min(u,r)-max(x,l)>8 and min(b,f)-max(y,t)>8:
            if not any(_duplicate((l,t,u,f),old) for old in hits):
                hits.append((l,t,u,f))
    if len(hits)>2 and not (down and len(parts)==1):
        return None
    layout=_layout(v,green,parts,hits,down)
    outline=False
    # Side-on near pairs have a long, flared silhouette. Only use it when
    # the independent rear-green veto fired. No claim of a measured seam.
    if not layout and rear and len(parts)==1 and b>=215 and b-y>=116:
        back=np.count_nonzero(green[y+10:y+22,x:r],axis=1)
        near=np.count_nonzero(green[166:177,x:r],axis=1)
        if 36<=np.median(back)<=74 and 1.17*np.median(back)<np.median(near)<=105:
            layout=('FORK',y+round(.26*(b-y)))
            outline=True
    if down and not layout and len(parts)==2:
        (l,t,u,f),(p,q,s,z)=sorted(parts)
        if (u<apex[0]//2<p and p-u>.4*min(u-l,s-p) and abs(f-z)<15
                and min(f,z)>=apex[1]//2-6 and not _obstructed(obstacles,x,y,r,b)):
            return dict(mode='APART',gap_px=2*(p-u),gap=[2*u,2*p,2*min(f,z)-12])
    if not layout:
        return None
    mode,seam=layout

    def clear(left,top,right,bottom,occupied=None,contact=None,contact_end=None):
        if not 0<=left<right<=320 or bottom<=top:
            return False
        if _obstructed(obstacles,left,top,right,bottom):
            return False
        # Check outside the cube, including the destination. The cube's own
        # dark front face must neither veto nor dilute a smaller obstacle.
        inside_l,inside_r=occupied or (right,right)
        for edge,start,end in (('left',left,inside_l),('right',inside_r,right)):
            if end<=start:
                continue
            # Only the side being pushed into must be free to full depth.
            limit=contact_end if edge==contact else bottom
            region=np.s_[top:limit,start:end]
            blocked=((v[region]<58)&(green[region]==0))|(other[region]>0)
            if np.count_nonzero(blocked)>=80:
                return False
        return True

    if mode=='V':
        # At pocket depth a lowered V would come down on the pair. Show the
        # seam for re-acquisition only, never suggest lowering onto the blocks.
        spare=max(9,(r-x)//8)
        if not clear(x-spare,y+4,r+spare,b,(x,r)):
            return dict(mode='HOLD',reason='V EXIT BLOCKED')
        # Use the last row supporting both inner edges, not a low outside corner.
        strip=max(6,(r-x)//10)
        both=np.any(green[y:b,seam-strip:seam],axis=1)&np.any(green[y:b,seam:seam+strip],axis=1)
        rows=np.flatnonzero(both)
        if not rows.size or rows[-1]<.65*(b-y):
            return dict(mode='HOLD',reason='CHECK V GAP')
        aim=[2*seam,2*(y+int(rows[-1]))]
        # A clear seam is not sufficient if a third object lies between the
        # tip and the two blocks. Leave the V bar itself out of the floor strip.
        stop=apex[1]//2-4
        if b<stop:
            a=min(apex[0]//2,seam)-spare
            c=max(apex[0]//2,seam)+spare
            if not clear(a,b,c,stop):
                return dict(mode='HOLD',reason='V PATH BLOCKED')
        dx=aim[0]-apex[0]
        align=None if abs(dx)<=ALIGN_PX else ('left' if dx<0 else 'right')
        return dict(mode='V',direction='outward',aim=aim,dx=dx,align=align,
                    tip=list(apex),reposition=not down and b>=stop,at_edge=down and b>=stop)
    if down or b<155:
        return None
    row=seam+round(.36*(b-seam))
    cols=np.flatnonzero(np.count_nonzero(green[row-3:row+4,x:r],axis=0)>=5)+x
    if len(cols)<34 or np.max(np.diff(cols))>5:
        return dict(mode='HOLD',reason='CHECK CONTACT')
    left,right=int(cols[0]),int(cols[-1])
    span=right-left
    # Inner face of left fork moves the near cube right. Mirror for right fork.
    # Keep a dead band at equal reach and never substitute a distant fork.
    tips=_fork_tips(v,green)
    dl=abs(2*left-tips[0][0])
    dr=abs(2*right-tips[1][0])
    centered=abs(dl-dr)<32 or min(dl,dr)>span*1.6
    if centered and not center_side:
        return dict(mode='HOLD',reason='CHECK FORK SIDE')
    use_left=center_side=='left' if centered else dl<dr
    side='left' if use_left else 'right'
    tip=tips[0 if use_left else 1]
    edge=left if use_left else right
    step=round(.55*span)
    a,c=(min(tip[0]//2,left),right+step) if use_left else (left-step,max(tip[0]//2,right))
    if ((use_left and c>tips[1][0]//2+7) or (not use_left and a<tips[0][0]//2-6)
            or not clear(a,seam+4,c,b,(left,right),side,row+12)):
        return dict(mode='HOLD',reason='FORK PATH BLOCKED')
    overlap=2*left<tip[0] if use_left else 2*right>tip[0]
    return dict(mode='FORK',fork=side,direction='right' if use_left else 'left',
                centered=centered,
                aim=[2*edge,2*row],tip=list(tip),seam_y=None if outline else 2*seam,
                overlap=overlap,outline=outline)


def paint_guidance(view,plan,label_y=6):
    """Draw on the preview copy only. Arrows describe block travel, never steering."""
    if not plan:
        return
    dark=(16,16,16)
    yellow=(25,225,255)
    white=(245,245,245)
    mode=plan['mode']
    if mode=='APART':
        label=f"V   |   APART   gap {plan['gap_px']} px   |   RECHECK"
        l,r,y=plan['gap']
        for color,thick in ((dark,5),(yellow,2)):
            cv2.line(view,(l,y),(r,y),color,thick,cv2.LINE_AA)
            for k in (l,r):
                cv2.line(view,(k,y-8),(k,y+8),color,thick,cv2.LINE_AA)
    elif mode=='HOLD':
        label='HOLD   '+plan['reason']
    else:
        x,y=plan['aim']
        tip=tuple(plan['tip'])
        aim=(x,y)
        if mode=='FORK':
            label=plan['fork'].upper()+' FORK   |   PUSH '+plan['direction'].upper()
            if plan.get('overlap'):
                label+='   |   OVERLAP'
            signs=[1 if plan['direction']=='right' else -1]
        else:
            align=plan.get('align')
            hint='AIM '+align.upper() if align else 'SPLIT'
            if plan['reposition']:
                hint='TOO CLOSE'
            label=f"V TIP   |   {hint}   dx {plan['dx']:+} px"
            if plan.get('at_edge'):
                label+='   |   AT EDGE'
            signs=[] if align or plan['reposition'] else [-1,1]
        label+=f'   ({x},{y})'
        for color,thick in ((dark,4),(white,1)):
            cv2.line(view,tip,aim,color,thick,cv2.LINE_AA)
            cv2.circle(view,tip,6,color,thick,cv2.LINE_AA)
        for color,thick in ((dark,6),(yellow,3)):
            for sign in signs:
                cv2.arrowedLine(view,(x+sign*16,y),(x+sign*76,y),color,thick,
                                cv2.LINE_AA,tipLength=.28)
        for color,thick in ((dark,5),((65,75,255),2)):
            cv2.drawMarker(view,aim,color,cv2.MARKER_CROSS,25,thick,cv2.LINE_AA)
            cv2.circle(view,aim,8,color,thick,cv2.LINE_AA)
    cv2.rectangle(view,(6,label_y),(20+cv2.getTextSize(label,0,.55,1)[0][0],label_y+29),dark,-1)
    cv2.putText(view,label,(13,label_y+21),0,.55,yellow,1,cv2.LINE_AA)
