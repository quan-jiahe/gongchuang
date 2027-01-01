"""H2=0 near-field diagnostics. No motor, servo or ROS interface."""
import time
import cv2
import numpy as np

# Approximate 640x480 coordinates read from the 16:43 VNC reference.
# The front face runs off the image. Measure the far edge of the top face.
TOP = 274
TOP_TOL = 12
# New 640x480 observations: last possible entry at 246, fully inside at 340.
# Keep a margin at the outer limit. Don't extrapolate past the close example.
LIMIT = 246
FULL = 340
CENTER = 304
OFFSET = 54
GUARD = (108, 176, 492, TOP-TOP_TOL)
POCKET = (134, TOP-TOP_TOL, 476, 442)
# Two raised bar patches, then the two fork tips. Coarse pose rejection only.
DARK_PATCHES = ((62,74,92,96), (514,122,544,142),
                (46,348,90,376), (508,346,544,374))
LOWERED = ((182,282,218,300),(266,254,314,276),(394,282,430,302))
MIN_FRAMES = 5
MAX_GAP = .25
STILL_S = .25
CLEAR_S = .4


def cut(m, rect):
    x,y,r,b = rect
    return m[y//2:b//2,x//2:r//2]


def overlaps(a,b):
    x,y,r,s = a
    l,t,u,v = b
    return min(r,u)-max(x,l)>4 and min(s,v)-max(y,t)>4


def significant(mask, pixels):
    # Count foreground pixels, not the white centre of a specular ring.
    stats = cv2.connectedComponentsWithStats(mask)[2]
    return bool(np.any(stats[1:,cv2.CC_STAT_AREA]*4>=pixels))


def gate_pose(v):
    # The two sides of the raised bar move together. Never search for
    # unrelated dark objects independently. The stationary fork tips stay fixed.
    def dark(p):
        a = cut(v,p)
        return cv2.countNonZero(cv2.inRange(a,0,102)) >= .55*a.size
    missing = [p for p in DARK_PATCHES[2:] if not dark(p)]
    if missing:
        return 'unknown',missing
    for dy in (0,-12,-24,-32,12):
        if all(dark((x,y+dy,r,b+dy)) for x,y,r,b in DARK_PATCHES[:2]):
            return 'open',[]
    if all(dark(p) for p in LOWERED):
        return 'down',[]
    return 'unknown',DARK_PATCHES[:2]


def measure(image, boxes):
    """Read unpainted pixels. YOLO can veto, never establishes a single cube."""
    obs = dict(pocket='UNKNOWN',reason='FORMAT')
    if image.shape!=(480,640,3) or image.dtype!=np.uint8:
        return obs
    frame = cv2.resize(image,(320,240),interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    v = hsv[:,:,2]
    pose,missing = gate_pose(v)
    if missing:
        return dict(pocket='UNKNOWN',reason='CHECK POSE',missing=missing)
    # Low light on the vertical face breaks it into noisy islands. Use the
    # better-lit top for placement, while still checking dark floor objects.
    floor_v = float(np.median(cut(v,GUARD)))
    brightness = max(.80,min(1.22,floor_v/174))
    green = cv2.inRange(hsv,(36,48,round(42*brightness)),(91,255,255))
    green = cv2.morphologyEx(green,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    zone = np.zeros_like(green)
    for rect in (GUARD,POCKET):
        cut(zone,rect)[:] = 255
    # Retain the lower face to measure extension, even if truncated at y=480.
    cut(zone,(134,442,476,480))[:] = 255
    if pose=='down':
        # Look only behind the lowered bar. Visible green is not a count.
        inside = cut(green,(146,330,466,480))
        seen = cv2.countNonZero(inside)>3000
        return dict(pocket='DOWN',reason='GREEN VISIBLE' if seen else 'CHECK INSIDE')
    green = cv2.bitwise_and(green,zone)
    n,labels,stats,_ = cv2.connectedComponentsWithStats(green)
    parts = sorted((i for i in range(1,n) if stats[i,4]>=100),
                   key=lambda i: -stats[i,4])
    found = []
    obstacles = set()
    for box in boxes:
        kind = box['kind']
        if box.get('confidence',1)<{'danger':.2,'black':.28,'orange':.35,'green':.3}.get(kind,2):
            continue
        bounds = box['xyxy']
        if not any(overlaps(bounds,p) for p in (GUARD,POCKET)):
            continue
        if kind!='green':
            obstacles.add(kind.upper())
        else:
            found.append(bounds)

    # Don't discard evidence of a second green just because another colour
    # is also visible. It must survive the next frame's occlusion.
    # Narrow rim fragments at the cropped near face can be split by shadow.
    # Never discard even a thin fragment on the far side of the target.
    if parts:
        main = stats[parts[0]]
        parts = [parts[0]]+[j for j in parts[1:] if not (
            stats[j,2]<10 and stats[j,1]>=main[1]+40 and
            main[0]-10 <= stats[j,0] <= main[0]+main[2]+10)]
    if len(found)>1:
        return dict(pocket='MULTIPLE',reason='TWO GREENS')
    if len(parts)>1:
        # A dim front face can detach from the top at the start of entry.
        # This exception is outside the ready window and only returns WAIT.
        x,y,w,h,_ = map(int,main)
        a,k,u,d,_ = map(int,stats[parts[1]])
        if (len(parts)==2 and 2*y<LIMIT-TOP_TOL and h>=46 and
                y+h-3<=k<=y+h+4 and a>=x-3 and a+u<=x+w+3 and
                d<=28 and k+d<193 and
                np.median(v[k:k+d,a:a+u])<65*brightness and not obstacles):
            return dict(pocket='ENTERING',reason='DARK FACE')
        return dict(pocket='MULTIPLE',reason='TWO GREENS')
    def result(state,reason):
        return dict(obs,pocket=state,reason=reason)

    if parts:
        i = parts[0]
        x,y,w,h,area = map(int,stats[i])
        bounds = (2*x,2*y,2*(x+w),2*(y+h))
        l,t,r,b = bounds
        cx = (l+r)//2
        obs.update(bounds=bounds,top=t,width=2*w,dx=cx-CENTER)
        if found:
            a,k,u,d = found[0]
            # The measurement is clipped at the guard's upper boundary.
            # Compare only the portion of a detection in the same crop.
            if not overlaps(found[0],bounds) or max(k,GUARD[1])<t-22 or a<l-32 or u>r+32:
                return result('MULTIPLE','BOX MISMATCH')
        # A long merged pair can be wider than one cube as well. Depth
        # evidence survives even when YOLO reports only the further cube.
        if 2*h>226 or (b>=390 and 2*h>1.65*(2*w) and 2*h>=180):
            return result('MULTIPLE','LONG GREEN')
        if 2*w>232:
            return result('MULTIPLE','TOO WIDE')
        if area*4>36500:
            return result('MULTIPLE','EXCESS AREA')
        # Only inspect the upper top face at reference depth. Earlier in
        # the approach the normal cube edge can look like a second seam.
        if TOP-TOP_TOL<=t<=FULL+TOP_TOL and b>=388 and w>=60:
            body = np.uint8(labels==i)*255
            core = cv2.erode(body,np.ones((7,7),np.uint8))
            smooth = cv2.medianBlur(v,3)
            gradient = cv2.absdiff(smooth[2:,:],smooth[:-2,:])
            edges = ((gradient>30) & (core[1:-1,:]>0))[y+6:y+49,x:x+w]
            if np.any(np.sum(edges,axis=1)>.45*w):
                return result('MULTIPLE','INNER SEAM')
    # A close cube can be 210..226 pixels wide at y=300. Check colour
    # independently before interpreting an ambiguous width as a second cube.
    if not obstacles:
        orange = cv2.inRange(hsv,(3,110,80),(24,255,255)) & zone
        if significant(cv2.morphologyEx(orange,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)),500):
            obstacles.add('ORANGE')
    for obstacle in ('DANGER','ORANGE','BLACK'):
        if obstacle in obstacles:
            return result('BLOCKED',obstacle)
    if parts and 2*w>206 and t<FULL-TOP_TOL:
        if t>TOP+TOP_TOL and b>=464:
            return result('UNKNOWN','WIDE NEAR')
        return result('MULTIPLE','TOO WIDE')

    # Veto unlabelled colored objects and dark silhouettes on the floor.
    # Exclude dark shadows on the near face (below the reference top face).
    strip = cut(hsv,GUARD)
    if np.mean(strip[:,:,2]<75)>.65:
        return dict(pocket='UNKNOWN',reason='FLOOR HIDDEN')
    foreign = cv2.inRange(hsv,(0,83,55),(35,255,255)) | cv2.inRange(hsv,(92,65,50),(179,255,255))
    dark = cv2.inRange(v,0,round(67*brightness))
    if parts and 2*w>=126 and t>=LIMIT-TOP_TOL:
        dark[(t+96)//2:,max(0,x-7):x+w+7] = 0
    elif parts and 2*w>=96 and t<LIMIT-TOP_TOL and b<388:
        # The shaded face and its shadow are directly below the cube.
        # Restrict this suppression to the early, never-ready approach.
        dark[(t+94)//2:(t+212)//2,x:x+w] = 0
    dark[POCKET[3]//2:] = 0
    # Drop narrow colour fringes around bright reflections. Dark silhouettes
    # and all YOLO vetoes are evaluated independently of this cleanup.
    foreign = cv2.morphologyEx(foreign,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    residual = (foreign | dark) & zone & ~cv2.dilate(green,np.ones((5,5),np.uint8))
    if significant(residual,340):
        return dict(pocket='BLOCKED',reason='CHECK FLOOR')
    if parts and b<=LIMIT-8:
        return result('FAR','OUTSIDE')
    if not parts:
        if found or cv2.countNonZero(green)>40:
            return dict(pocket='UNKNOWN',reason='GREEN LOST')
        if any(np.mean(cut(v,p)>85)<.9 for p in (GUARD,POCKET)):
            return dict(pocket='UNKNOWN',reason='CHECK FLOOR')
        return dict(pocket='EMPTY',reason='EMPTY')

    if t<LIMIT-TOP_TOL:
        return result('ENTERING','TOP EARLY')
    if t>FULL+TOP_TOL:
        return result('UNKNOWN','PAST REF')
    if abs(cx-CENTER)>OFFSET or l<=POCKET[0]+4 or r>=POCKET[2]-4:
        return result('ENTERING','LEFT' if cx<CENTER else 'RIGHT')
    if 2*w<126 or 2*h<96 or area*4<12000 or area<.56*w*h:
        return result('UNKNOWN','SHAPE')
    if t<TOP-TOP_TOL:
        return result('LIMIT','OUTER EDGE')
    if t>TOP+TOP_TOL:
        if b<min(464,t+118) or 2*w<180 or area*4<18000:
            return result('ENTERING','CHECK DEPTH')
        return result('SINGLE','FULL' if t>=FULL-TOP_TOL else 'INSIDE')
    if b<388 or area*4<15100:
        return result('UNKNOWN','SHAPE')
    return result('SINGLE','REFERENCE')


class GatePreview:
    """Hold suspected doubles until a sustained, visibly clear pocket."""
    def __init__(self,observer=measure):
        self.observer = observer
        self.last = None
        self.lock = False
        self.lock_reason = None
        self.reset()

    def reset(self):
        self.start = None
        self.anchor = None
        self.count = 0

    def update(self,image,boxes,stamp,now):
        if not 0<=now-stamp<=MAX_GAP or (self.last is not None and stamp<=self.last):
            obs = dict(pocket='UNKNOWN',reason='STALE')
        else:
            if self.last is not None and stamp-self.last>MAX_GAP:
                self.reset()
            self.last = stamp
            obs = self.observer(image,boxes)
        state = obs['pocket']
        if state=='MULTIPLE':
            self.lock = True
            self.lock_reason = obs['reason']
        if state not in ('EMPTY','SINGLE'):
            self.reset()
        else:
            key = obs.get('bounds',())
            if self.anchor is None or len(self.anchor)!=len(key) or any(
                    abs(a-b)>7 for a,b in zip(self.anchor,key)):
                self.anchor = key
                self.start = stamp
                self.count = 0
            self.count += 1
            if state=='EMPTY' and self.count>=MIN_FRAMES and stamp-self.start>=CLEAR_S:
                self.lock = False
                self.lock_reason = None
        ready = (state=='SINGLE' and not self.lock and self.count>=MIN_FRAMES
                 and stamp-self.start>=STILL_S)
        obs.update(locked=self.lock,lock_reason=self.lock_reason,frames=self.count,ready=ready)
        return obs


def paint_gate(image,obs,ms):
    from fork_preview import paint_guidance
    color = (55,230,85) if obs['ready'] else (40,180,255)
    if obs['locked'] or obs['pocket']=='BLOCKED':
        color = (60,65,255)
    def text(s,y,ink):
        for c,n in [((0,0,0),3),(ink,1)]:
            cv2.putText(image,s,(9,y),0,.51,c,n,cv2.LINE_AA)
    if 'bounds' in obs:
        rect = obs['bounds']
        cv2.rectangle(image,rect[:2],rect[2:],color,2)
    timing = f'{ms:.1f} ms' if ms is not None else 'SIM'
    text(f"H2 0   NO SAVE   Capture: bash b3 gate-map    {timing}",43,(255,255,255))
    gate = 'READY?' if obs['ready'] else 'WAIT'
    pocket = 'UNVERIFIED' if obs['locked'] and obs['pocket']=='SINGLE' else obs['pocket']
    text(f"{pocket}   GATE {gate}   {obs['reason']}   n={obs['frames']}",67,color)
    if obs['locked']:
        text(f"HISTORY {obs['lock_reason']}   CLEAR: EMPTY 0.4s",91,color)
    paint_guidance(image,obs.get('guidance'),label_y=100 if obs['locked'] else 76)


def run(detector):
    # Share the unpainted-frame observer with the recording preview.
    from gate_map import builtin
    pocket = builtin()
    preview = GatePreview(pocket.observe)
    paint = detector.paint
    print('B3_GATE  manual H2=0  REF 002  FORK / V  VIEW ONLY  Q/Esc exits',flush=True)
    report = 0
    def observe(image,boxes,fps,age):
        nonlocal report
        start = time.monotonic()
        boxes = list(boxes)
        raw = [dict(kind=d.block.value,confidence=d.confidence,xyxy=(d.x1,d.y1,d.x2,d.y2))
               for d in boxes]
        obs = preview.update(image,raw,start-age/1000,start)
        ms = (time.monotonic()-start)*1000
        result = paint(image,boxes,fps,age)
        pocket.draw(image,obs.get('pose'))
        paint_gate(image,obs,ms)
        if start-report>=1:
            print('GATE',obs,flush=True)
            report = start
        return result
    detector.paint = observe
    try:
        detector.main()
    finally:
        detector.paint = paint
        print('仅预览，未保存。空框取图请运行 bash b3 gate-map，多帧采集用 bash b3 gate-samples。',flush=True)
