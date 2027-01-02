"""Demo 07 near-field measurements. Image coordinates are native 640 x 480 pixels."""
import math


def gate_profile():
    # Optical calibration is specific to the commanded DOWN pose.
    return dict(enabled=False, pocket_roi=[120,270,490,480], center_x=300,
                x_center_tol=85, y_safe_close=420, y_sweep_guard=310,
                single_green_area=None, area_ratio_bounds=[.65,1.35], max_foreign_px=120,
                jam_tilt_deg=2.5, close_watch_s=.40, pull_back_s=.55, max_slip_xy=[45,40])


def validate_gate(g):
    def number(x):
        return type(x) in (int,float) and math.isfinite(x) and x>0
    for key, default in gate_profile().items():
        val=g.get(key)
        if key=='enabled':
            continue
        if isinstance(default,list):
            if not isinstance(val,list) or len(val)!=len(default) or not all(map(number,val)):
                raise ValueError('gate.'+key)
        elif not number(val):
            raise ValueError('gate.'+key)
    l,t,r,b=g['pocket_roi']
    lo,hi=g['area_ratio_bounds']
    if not (all(type(x) is int for x in (l,t,r,b)) and
            l<=g['center_x']-g['x_center_tol']<g['center_x']+g['x_center_tol']<=r<=640
            and t<=g['y_sweep_guard']<g['y_safe_close']<b<=480
            and 0<lo<1<hi and g['single_green_area']<=(r-l)*(b-t)
            and g['pull_back_s']<=2 and g['close_watch_s']<=5 and g['jam_tilt_deg']<45):
        raise ValueError('gate limits')


def measure(image, boxes, g):
    """Count all green, including pixels outside the selected YOLO box."""
    import cv2
    import numpy as np
    if image.shape!=(480,640,3) or image.dtype!=np.uint8:
        return dict(error='RESOLUTION')
    l,t,r,b=g['pocket_roi']
    hsv=cv2.cvtColor(image[t:b,l:r],cv2.COLOR_BGR2HSV)
    kernel=np.ones((3,3),np.uint8)

    def mask(low,high):
        return cv2.morphologyEx(cv2.inRange(hsv,low,(high,255,255)),cv2.MORPH_OPEN,kernel)

    green=mask((36,48,38),91)
    ref=g['single_green_area']
    lo,hi=g['area_ratio_bounds']
    # A shadowed front face may be much dimmer than the top. Require a bright
    # seed, then grow only through connected saturated green, never into black.
    bright=cv2.countNonZero(green)
    if bright>.20*ref:
        dim=mask((40,65,20),85)
        if cv2.countNonZero(dim & ~green)>.02*ref:
            _,labels,stats,_=cv2.connectedComponentsWithStats(dim|green)
            seeds=np.bincount(labels[green>0],minlength=len(stats))
            green |= np.uint8((seeds>.05*ref)[labels])*255
    foreign=mask((3,110,80),25) | mask((92,65,85),130)
    area=cv2.countNonZero(green)
    other=cv2.countNonZero(foreign)
    out=dict(green_px=area,bright_px=bright,foreign_px=other)
    hits=[]
    for box in boxes:
        x,y,u,v=box['xyxy']
        if not all(map(math.isfinite,(x,y,u,v))) or not (0<=x<u<=640 and 0<=y<v<=480):
            return dict(out,error='BAD_BOX')
        if u<=l or x>=r or v<g['y_sweep_guard'] or y>=b:
            continue
        if box['kind']!='green':
            return dict(out,error='FOREIGN')
        hits.append((x,y,u,v))
    if other>=g['max_foreign_px']:
        return dict(out,error='FOREIGN')
    if area>hi*ref:
        return dict(out,error='AREA_HIGH')
    if len(hits)>1:
        return dict(out,error='TWO_GREENS')
    if area>=lo*ref:
        # A rear cube can end just above the ROI and be the only YOLO hit.
        # Check the continuation of the near silhouette above the counting ROI.
        pad=min(t,round(.7*math.sqrt(ref)))
        above=cv2.cvtColor(image[t-pad:t,l:r],cv2.COLOR_BGR2HSV)
        rear=cv2.morphologyEx(cv2.inRange(above,(36,48,38),(91,255,255)),cv2.MORPH_OPEN,kernel)
        cols=np.count_nonzero(green,axis=0)>.25*math.sqrt(ref)
        rear_px=int(np.count_nonzero(rear[:,cols]))
        out['rear_px']=rear_px
        if rear_px>.14*ref and np.count_nonzero(green[:12,cols])>.015*ref:
            return dict(out,error='REAR_GREEN')
    # Only an open gate should have clear floor here. Keep this veto separate
    # because the lowered gate itself is dark and can intersect the same ROI.
    dark=cv2.inRange(hsv[:,:,2],0,32)
    # Ignore only full-width zero padding at the image boundary after translation.
    # A dark object touching the bottom still has nonzero pixels elsewhere in its row.
    if b==image.shape[0] and not image[-1].any():
        valid=np.flatnonzero(image[t:b].any(axis=(1,2)))
        if valid.size:
            dark[valid[-1]+1:]=0
    if area>=lo*ref:
        dark &= ~cv2.dilate(green,np.ones((19,9),np.uint8))
    blobs=cv2.connectedComponentsWithStats(cv2.morphologyEx(dark,cv2.MORPH_OPEN,kernel))[2]
    out['dark_object']=bool(np.any(blobs[1:,4]>=200))
    if not hits and area>=lo*ref and other==0 and not out['dark_object']:
        # YOLO can drop a green block seated right against the bottom edge; keep it
        # alive if HSV confirms one clean, centered, deeply seated green blob.
        stats=cv2.connectedComponentsWithStats(green)[2][1:]
        big=[s for s in stats if s[4]>.04*ref]
        if len(big)==1:
            bx,by,bw,bh,_=big[0]
            fx,fy,fu,fv=float(l+bx),float(t+by),float(l+bx+bw),float(t+by+bh)
            if fv>=g['y_safe_close'] and abs((fx+fu)/2-g['center_x'])<=g['x_center_tol']:
                hits=[(fx,fy,fu,fv)]
                out['hsv_fallback']=True
    if not hits:
        return dict(out,error='EMPTY' if area<.03*ref else 'NO_BOX')
    x,y,u,v=hits[0]
    cx=(x+u)/2
    out.update(cx=cx,bottom_y=v,bounds=[round(z) for z in hits[0]],clipped=v>=479)
    if not (l<=cx<r and v<=b and abs(cx-g['center_x'])<=g['x_center_tol']):
        return dict(out,error='OFF_CENTER')
    if area<lo*ref:
        return dict(out,error='AREA_LOW')
    # A disconnected second green or green belonging to a different box is unsafe.
    stats=cv2.connectedComponentsWithStats(green)[2][1:]
    if sum(stats[:,4]>.04*ref)>1:
        return dict(out,error='TWO_GREENS')
    tile=green[max(0,int(y)-t):math.ceil(v)-t, max(0,int(x)-l):math.ceil(u)-l]
    if cv2.countNonZero(tile)<area*.5:
        return dict(out,error='BOX_MISMATCH')
    # The detector sometimes stops at the top/front seam. Keep the raw bottom
    # for the open-gate threshold and compare the visible footprint across poses.
    support=np.count_nonzero(green[:,max(0,int(x)-l):math.ceil(u)-l],axis=1)
    rows=np.flatnonzero(support>.35*(u-x))
    if rows.size:
        out['foot_y']=t+int(rows[-1])+1
    return dict(out,error=None)


class Tilt:
    """Bias and gravity baseline from distinct stationary samples, then XY integration."""
    def __init__(self, start, rolling=False):
        self.start=start
        self.rolling=rolling
        self.gyro_times=[]
        self.last={}
        self.samples={'gyro':[], 'accel':[]}
        self.xy=[0.,0.]
        self.gravity=None
        self.degrees=0.

    def read(self, now, imu, arm=False, moving=False):
        imu=imu or {}
        for key,limit in (('gyro',.20),('accel',.30 if arm else .60)):
            stamp=imu.get(key+'_stamp')
            vec=imu.get(key+'_xyz')
            if key=='accel' and stamp is None and key not in self.last:
                continue
            valid=(stamp is not None and 0<=now-stamp<=limit and vec and len(vec)==3
                   and all(type(x) in (float,int) and math.isfinite(x) for x in vec))
            if not valid:
                # During gate closure, accel polling can lag behind servo UART traffic;
                # fall back to fresh gyro XY integration instead of aborting closure.
                if key=='accel' and not arm:
                    continue
                return 'IMU_INVALID'
            if stamp<self.start and arm:
                continue
            prev=self.last.get(key)
            if prev is not None:
                if stamp==prev:
                    continue
                if not 0<stamp-prev<=limit:
                    if key=='accel' and not arm:
                        self.last[key]=stamp
                        if self.gravity and not moving:
                            self.gravity_angle=angle(self.gravity,vec)
                        continue
                    return 'IMU_GAP'
            self.last[key]=stamp
            if arm:
                self.samples[key].append(vec)
                if self.rolling:
                    # Keep the most recent stationary window. Braking vibration must
                    # age out without discarding newer, already settled readings.
                    if key=='gyro':
                        self.gyro_times.append(stamp)
                        while len(self.gyro_times)>5 and stamp-self.gyro_times[1]>=.10:
                            self.gyro_times.pop(0)
                            self.samples[key].pop(0)
                    else:
                        del self.samples[key][:-5]
            elif key=='gyro':
                for i in (0,1):
                    self.xy[i]+=(vec[i]-self.bias[i])*(stamp-prev)
            elif self.gravity and not moving:
                self.gravity_angle=angle(self.gravity,vec)
        if arm:
            return
        self.degrees=max(math.hypot(*self.xy),0. if moving else self.gravity_angle)

    def ready(self):
        gyro,accel=self.samples['gyro'],self.samples['accel']
        if (len(gyro)<5 or self.last['gyro']-(self.gyro_times[0] if self.rolling else self.start)<.10
                or (accel and len(accel)<5)):
            return False
        def mean(rows):
            return tuple(sum(c)/len(rows) for c in zip(*rows))
        self.bias=mean(gyro)
        if any(math.dist(v,self.bias)>3 for v in gyro):
            return False
        self.gravity_angle=0.
        if accel:
            self.gravity=mean(accel)
            if any(angle(self.gravity,v)>1.5 for v in accel):
                return False
        return True


def angle(a,b):
    scale=math.hypot(*a)*math.hypot(*b)
    if scale<1e-6:
        return math.inf
    dot=sum(x*y for x,y in zip(a,b))/scale
    return math.degrees(math.acos(max(-1,min(1,dot))))
