"""Camera owner for pick-test. Only observations cross the private socket."""
import json
import os
import socket
import time

import cv2

from gate_map import builtin, GatePreview, masks
from gate_samples import read_frame
from green_samples import open_camera
from local_map50 import LocalMap50
from pick_plan import classify
from pick_pairs import pair_hint, separate_target, tool_view
from fork_preview import paint_guidance
from range_order import estimate
from b3_robot.pocket_check import measure
from b3_robot.recording import CameraLog, encode


def nested_green(image, boxes, g):
    """Index of a weak, nested half-face detection on a close, cropped cube."""
    l,t,r,b = g['pocket_roi']
    hits = []
    for i,box in enumerate(boxes):
        x,y,u,v = box['xyxy']
        if not (0<=x<u<=640 and 0<=y<v<=480):
            return None
        if u>l and x<r and v>=g['y_sweep_guard'] and y<b:
            if box['kind']!='green':
                return None
            hits.append((box.get('confidence',0),i,(x,y,u,v)))
    if len(hits)!=2:
        return None
    (low,index,(a,c,d,e)),(high,_,(x,y,u,v)) = sorted(hits)
    w,h = u-x,v-y
    # Require the same ground contact and nearly the same visible height.
    # Never discard a short rear detection, a peer, or a pair of adjacent boxes.
    if not (low<=.55 and high>=.70 and v>=b-15 and y>=t and l<=x<u<=r
            and 140<=w<=235 and 1.35*h<=w<=2.1*h
            and .35*w<=d-a<=.62*w and .78*h<=e-c<=1.05*h
            and abs(v-e)<=5 and abs(y-c)<=.20*h and min(abs(x-a),abs(u-d))<=8):
        return None
    overlap = (min(u,d)-max(x,a))*(min(v,e)-max(y,c))
    if overlap<.95*(d-a)*(e-c):
        return None
    # The inner edge must cross uninterrupted green. A floor gap, dark crease
    # or sustained brightness step is evidence for two touching top faces.
    edge = round(d if abs(x-a)<abs(u-d) else a)
    band = image[round(c+.15*(e-c)):round(c+.85*(e-c)),edge-14:edge+15]
    hsv = cv2.cvtColor(band,cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv,(36,48,38),(91,255,255))
    light = hsv[:,:,2]
    if ((green>0).all(axis=1).mean()>=.90
            and (light.max(axis=1)-light.min(axis=1)<22).mean()>=.80):
        return index


class Observer:
    def __init__(self):
        self.profile = builtin()
        self.mode = None

    def observe(self, mode, image, boxes, stamp, now):
        if mode!=self.mode:
            self.mode = mode
            self.preview = GatePreview(self.profile.observe)
            self.pairs = 0
            self.pick_x = None
            self.mapper = LocalMap50()
        out = dict(mode=mode,stamp=stamp)
        if mode=='WAIT':
            return out
        far = mode=='FAR'
        g = self.profile.bottom_cfg
        transition = False
        if far:
            data = self.mapper.observe(image,boxes,stamp,now)
            out['map_status'] = data['status']
            floor = image[280:375:5,120:490:5]
            out['scan_clear'] = ((data['status'] in ('OK','APPROX') or
                                  (floor.mean()>75 and image[::8,::8].std()>15)) and
                                 all(q['xyxy'][3]<285 for q in boxes))
        else:
            duplicate = nested_green(image,boxes,g) if mode!='WEDGE' else None
            if duplicate is not None:
                # Keep the unmodified detections in the camera log for replay.
                out['duplicate_green'] = duplicate
                boxes = boxes[:duplicate]+boxes[duplicate+1:]
            locked = self.preview.lock
            obs = self.preview.update(image,boxes,stamp,now)
            self.pairs = self.pairs+1 if obs['pocket']=='MULTIPLE' else 0
            # Every pair vetoes closure now. Latch until empty only on confirmation.
            if not locked and self.pairs==1:
                self.preview.lock = False
                self.preview.lock_reason = None
            out.update(obs)
            if obs.get('pose') is None:
                return dict(out,veto='STALE')
            if mode=='CHECK':
                check = measure(image,boxes,g)
                out.update(check,inside=(obs['pose']=='down' and not check['error']
                           and check.get('foot_y',0)>=g['y_safe_close']
                           and not obs.get('guidance')),bottom=check.get('bottom_y'))
                return out
            out['tool_block'] = tool_view(image,boxes,out)
            # A gap after a stroke can still be much smaller than the far-field
            # ISO radius. Reacquire a direction without granting gate clearance.
            if (mode=='RELOOK' and obs.get('pose')=='open'
                    and out['tool_block'] in (None,'CHECK GAP / SPACE')
                    and obs.get('error') in ('EMPTY','AREA_LOW','NO_BOX','TWO_GREENS')
                    and (out.get('guidance') or {}).get('mode') in (None,'HOLD')):
                rows = classify(cv2,image,boxes,estimate(boxes,640,480,0,stamp,now))
                apart = separate_target(image,boxes,rows,self.pick_x)
                if apart and (obs.get('error')!='TWO_GREENS' or abs(apart['dx'])>55):
                    self.pick_x = apart['cx']
                    out.pop('guidance',None)
                    out.update(apart,apart=True,tool_block=None,ready=False)
                    return out
            if mode=='RELOOK' and obs['locked'] and obs['pocket']=='SINGLE' and not out['tool_block']:
                # Fresh single must rebuild the entire stillness window after a stroke.
                self.preview = GatePreview(self.profile.observe)
                return dict(out,veto='RECHECK_SINGLE')
            if mode=='WEDGE':
                if not out.get('guidance') and not out['tool_block']:
                    out.update(pair_hint(image,boxes,False) or {})
                return out
            if not out['tool_block'] and obs['pose']=='open' and not out.get('guidance'):
                if (obs['pocket'] in ('EMPTY','ENTERING') or obs.get('error')=='NO_BOX') and not obs['locked']:
                    hint = pair_hint(image,boxes,False)
                    if hint and (obs.get('error')!='NO_BOX' or
                                 (270<hint['bottom']<310 and obs['green_px']<.21*g['single_green_area'])):
                        out.update(hint,veto='PAIR_APPROACH')
                        return out
            # The counting ROI starts at 270 but the sweep guard starts at 310.
            # A box between those rows may explain a small sliver of green.
            transition = (obs.get('error')=='NO_BOX' and not obs.get('dark_object')
                          and obs['green_px']<.21*g['single_green_area'])
            if (obs['pose']!='open' or obs['locked'] or obs.get('guidance')
                    or (not transition and obs['pocket'] not in ('EMPTY','ENTERING','SINGLE'))):
                return dict(out,veto=obs['reason'])
        blocked = None
        for box in boxes:
            x,t,r,b = box['xyxy']
            if not (0<=x<r<=640 and 0<=t<b<=480):
                return dict(out,veto='INVALID_BOX')
            if (box['kind']!='green' and x<520 and r>90 and
                    (box['kind']=='danger' or b>=(220 if far else g['y_sweep_guard']))):
                if not far or box['kind']=='danger':
                    return dict(out,veto='OBSTACLE_'+box['kind'])
                blocked = 'OBSTACLE_'+box['kind']
        if not far and out['pocket']=='SINGLE':
            return dict(out,dx=out['cx']-g['center_x'],bottom=out['bottom_y'])
        order = estimate(boxes,640,480,50 if far else 0,stamp,now)
        rows = classify(cv2,image,boxes,order)
        out['candidates'] = rows
        locations = {}
        if far:
            locations = {q['box_index']:q for q in data['objects']}
        mid = 305 if far else g['center_x']
        options = []
        flank = []
        for q in rows:
            i = q['index']
            x,b = q['center']
            if boxes[i]['confidence']<.55:
                continue
            # Check the strip from the car to the candidate, including skipped boxes.
            if any(j!=i and v['xyxy'][3]>=b-7 and v['xyxy'][0]<max(mid,x)+95
                   and v['xyxy'][2]>min(mid,x)-95 for j,v in enumerate(boxes)):
                continue
            if q['state']=='ISO':
                options.append((q['rank'],abs(x-mid),i,x,b))
            elif (far and q['state']=='PEEL' and q['rank']==1 and b>=265
                  and q.get('green',0)>=.4
                  and (abs(x-mid)<=32 or (x<mid and q['side']=='R')
                       or (x>mid and q['side']=='L'))):
                # An exposed outside green can be inspected before committing
                # to any forward motion. Keep other blocks out of the turn sector.
                flank.append((q['rank'],abs(x-mid),i,x,b))
        if not options:
            if far:
                if flank:
                    rank,_,i,x,b = min(flank)
                    return dict(out,rank=rank,cx=x,dx=x-mid,bottom=b,inspect=True,
                                confidence=boxes[i]['confidence'])
                hint = pair_hint(image,boxes,True)
                if hint:
                    return dict(out,**hint)
                # Multi-block pile / non-green neighbor fallback (strictly no danger block).
                if not any(v['kind']=='danger' for v in boxes):
                    peels = []
                    piles = []
                    for q in rows:
                        i = q['index']
                        if boxes[i]['confidence']<.50 or q.get('green',0)<.30:
                            continue
                        x,b = q['center']
                        if any(j!=i and v['xyxy'][3]>b and v['xyxy'][0]<max(mid,x)+95
                               and v['xyxy'][2]>min(mid,x)-95 for j,v in enumerate(boxes)):
                            continue
                        if q['state']=='PEEL' and 'aim' in q:
                            peels.append((q['rank'] or 9, abs(x-mid), i, q))
                        elif q['state'] in ('PILE','REAR') and q['rank']:
                            piles.append((q['rank'], abs(x-mid), i, q))
                    if peels:
                        rank,_,i,q = min(peels)
                        ax,_ = q['aim']
                        return dict(out,layout='PEEL',peel_side=q['side'],cx=ax,
                                    dx=ax-mid,bottom=q['center'][1],rank=rank,
                                    confidence=boxes[i]['confidence'])
                    if piles:
                        rank,_,i,q = min(piles)
                        x,b = q['center']
                        return dict(out,layout='PILE',peel_side='R' if x<mid else 'L',
                                    cx=x,dx=x-mid,bottom=b,rank=rank,
                                    confidence=boxes[i]['confidence'])
            if not far:
                out['clear_to_reset'] = not any(q['xyxy'][3]>205 for q in boxes)
            if boxes or not far:
                out['veto'] = blocked or 'NO_ISOLATED_GREEN'
            elif data['status']=='CHECK V':
                out['veto'] = 'CHECK_SEARCH_VIEW'
            return out
        rank,_,i,x,b = min(options)
        if transition:
            l,t,r,_ = boxes[i]['xyxy']
            a,y,u,v = g['pocket_roi']
            mask = masks(image)[1]
            mask[int(t/2):int(b/2)+3,int(l/2):int(r/2)+2] = 0
            extra = cv2.countNonZero(mask[y//2:v//2,a//2:u//2])
            if not y<b<g['y_sweep_guard'] or extra>50:
                return dict(out,veto='UNMATCHED_GREEN')
            out.update(pocket='ENTERING',reason='BEFORE_GUARD')
        out.update(cx=x,dx=x-mid,bottom=b,rank=rank,confidence=boxes[i]['confidence'])
        if i in locations:
            out.update(locations[i])
        return out


def show(image, data, state):
    for i,box in enumerate(data['boxes']):
        if i==data.get('duplicate_green'):
            continue
        x,y,r,b = map(round,box['xyxy'])
        cv2.rectangle(image,(x,y),(r,b),(60,230,70) if box['kind']=='green' else (0,100,250),2)
    if data.get('cx') is not None and data.get('bottom') is not None:
        cv2.drawMarker(image,(round(data['cx']),round(data['bottom'])),(0,255,255))
    if data['mode'] in ('NEAR','RELOOK'):
        cv2.line(image,(215,420),(385,420),(0,255,255))
    if 'duplicate_green' in data:
        cv2.putText(image,'1 GREEN / DUP',(455,46),0,.5,(0,255,255),1,cv2.LINE_AA)
    paint_guidance(image,data.get('guidance'),84)
    lines = [state+'   SW1 STOP    Q quit',str(data.get('veto') or data.get('reason','')),
             'dx %s  bottom %s  green %s' % tuple(round(data[k]) if data.get(k) is not None else '-'
                                                for k in ('dx','bottom','green_px'))]
    for i,line in enumerate(lines):
        for color,n in [((0,0,0),3),((255,255,255),1)]:
            cv2.putText(image,line,(8,22+22*i),0,.55,color,n,cv2.LINE_AA)
    cv2.imshow('B3 | PICK TEST',image)
    return cv2.waitKey(1)&255 in (27,ord('q'),ord('Q'))


def run(fd):
    cv2.setNumThreads(1)
    display = os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY')
    observer = Observer()
    with socket.socket(fileno=fd) as link, open_camera() as (cam,det,_):
        link.setblocking(False)
        archive = CameraLog()
        state,mode,decision = 'WAIT','WAIT',''
        seq = 0
        last = time.monotonic()
        try:
            while time.monotonic()-last<2:
                while True:
                    try:
                        state,mode,*details = json.loads(link.recv(1024))
                        decision = details[0] if details else ''
                        last = time.monotonic()
                    except BlockingIOError:
                        break
                if state=='EXIT':
                    return
                seq += 1
                row,image,_ = read_frame(cam,det,seq)
                raw = row.pop('image')
                row.update(observer.observe(mode,raw,row['boxes'],row['read_ns']/1e9,time.monotonic()))
                row['state'] = state
                path = archive.tag(row)
                quit_now = display and show(image,row,state+' '+decision)
                if quit_now:
                    row['quit'] = True
                try:
                    link.send(encode(row).encode())
                    sent = True
                except BlockingIOError:
                    sent = False
                archive.offer(path,raw,row,sent)
                if quit_now:
                    return
        finally:
            archive.close()

