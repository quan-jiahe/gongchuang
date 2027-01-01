"""Teach the visible pocket from raw camera frames. Preview only."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

from gate_preview import GatePreview
from fork_preview import guidance, paint_guidance
from gate_samples import Window, camera_info, checkpoint, read_frame, save_take, window_key
import gate_pixels as pixels

sys.path.insert(0,str(Path(__file__).resolve().parent/'src/b3_robot'))
from b3_robot.pocket_check import gate_profile, measure

TITLE = 'B3 | Gate map | VIEW ONLY'
K = np.ones((3,3),np.uint8)
REFERENCE = Path(__file__).with_name('gate_reference.npz')


def masks(image):
    hsv=cv2.cvtColor(cv2.resize(image,(320,240),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2HSV)
    green=cv2.inRange(hsv,(36,48,38),(91,255,255))
    other=cv2.inRange(hsv,(0,85,60),(35,255,255)) | cv2.inRange(hsv,(92,65,50),(179,255,255))
    return hsv[:,:,2].copy(),cv2.morphologyEx(green,cv2.MORPH_OPEN,K),cv2.morphologyEx(other,cv2.MORPH_OPEN,K)


def significant(mask,n):
    stats=cv2.connectedComponentsWithStats(mask)[2]
    return bool(np.any(stats[1:,4]>=n))


class Pocket:
    """Points run along the inner edge of the lowered V, left to right."""
    def __init__(self,empty,points,profile=None):
        if profile not in (None,pixels.PROFILE):
            raise ValueError('UNKNOWN PIXEL PROFILE')
        self.profile=profile
        if profile:
            points=pixels.INNER
        (l,y),(m,t),(r,z)=points
        if not (24<=l<m-40 and m+40<r<=615 and r-l>=160 and
                80<=t<min(y,z)-8 and max(y,z)<440):
            raise ValueError('CHECK L V R')
        sides=(pixels.RIGHT[1:]+pixels.LEFT[:0:-1]) if profile else [(r,479),(l,479)]
        self.poly=np.int32([*points,*sides])
        self.inside=np.zeros((240,320),np.uint8)
        cv2.fillPoly(self.inside,[self.poly//2],255)
        self.safe=cv2.erode(self.inside,K,iterations=4)
        self.zone=self.inside.copy()
        # Inspect the approach to the V as well, including a possible second cube.
        depth=round((r-l)*.22)
        cv2.fillPoly(self.zone,[np.int32([*points,(r,z-depth),(m,t-depth),(l,y-depth)])//2],255)
        # Follow the sloping fork edges all the way to the bottom of the image.
        # Keep the internal clearance and approach checks separate from the overlay.
        self.zone=cv2.erode(self.zone,K,iterations=2)
        self.v0,g,other=empty if isinstance(empty,tuple) else masks(empty)
        self.bottom_cfg=None
        self.shadow=np.zeros_like(g)
        if profile:
            # Left fork casts a repeatable shadow. A darker new object must still veto.
            cv2.fillPoly(self.shadow,[np.int32([(105,380),(167,380),(154,479),(58,479)])//2],255)
        candidate=cv2.inRange(self.v0,0,65)&self.safe
        if significant((g|other)&self.inside,85) or significant(candidate & (
                ~self.shadow | cv2.inRange(self.v0,0,33)),120):
            raise ValueError('CLEAR POCKET')
        self.forks=[]
        for x,a,sign in [(l,y,-1),(r,z,1)]:
            patch=np.zeros_like(g)
            cv2.rectangle(patch,(x//2,a//2),(x//2+sign*32,min(239,a//2+32)),255,-1)
            fixed=(patch>0)&(self.v0<100)
            if fixed.sum()<90:
                raise ValueError('CHECK FORK TIPS')
            self.forks.append(fixed)
        self.bar=[]
        for p,q in zip(points,points[1:]):
            strip=np.zeros_like(g)
            cv2.line(strip,(p[0]//2,p[1]//2-5),(q[0]//2,q[1]//2-5),255,8)
            dark=(strip>0)&(self.v0<100)
            if dark.sum()<.55*cv2.countNonZero(strip):
                raise ValueError('CHECK V EDGE')
            self.bar.append(dark)
        self.upper=max(1,(t-depth)//2)
        self.reference=None
        self.reference_top=None
        self.raised=[]
        self.edges=None
        self.shadow_ref=None

    def pose(self,v,green=None):
        if any(np.mean(v[p]<113)<.75 for p in self.forks):
            return 'unknown'
        # Do not include a foreground cube in the denominator of the bar test.
        # If a wing disappears entirely, its absence is not proof of an open gate.
        covered=[]
        for strip in self.bar:
            values=v[strip]
            visible=values if green is None else values[green[strip]==0]
            if visible.size<.25*values.size:
                return 'unknown'
            covered.append(np.mean(visible<105)>.50)
        if all(covered):
            return 'down'
        if any(covered) or any(np.mean(v[:self.upper][p]<115)<.68 for p in self.raised):
            return 'unknown'
        return 'open'

    def inspect_down(self,green):
        """Report visible evidence inside a lowered gate, never certify the load."""
        obs=dict(pose='down',pocket='DOWN',reason='NO GREEN')
        n,labels,stats,_=cv2.connectedComponentsWithStats(green)
        counts=np.bincount(labels[self.inside>0],minlength=n)
        ids=np.flatnonzero(counts[1:]>55)+1
        if not len(ids):
            return obs
        i=ids[np.argmax(counts[ids])]
        x,y,w,h,_=map(int,stats[i])
        body=labels==i
        if len(ids)>1:
            reason='MULTIPLE GREEN REGIONS'
        elif any(np.mean(body[strip])>.06 for strip in self.bar):
            reason='GREEN OVERLAPS V'
        elif np.count_nonzero(body & (self.inside==0))>55:
            # Only count lateral spill below the two joints as fork contact risk.
            spill=body & (self.inside==0)
            spill[:max(self.poly[0,1],self.poly[2,1])//2]=False
            mid=self.poly[1,0]//2
            left,right=np.count_nonzero(spill[:,:mid])>55,np.count_nonzero(spill[:,mid:])>55
            reason='GREEN AT EDGE'
            if left!=right:
                reason='GREEN AT LEFT FORK' if left else 'GREEN AT RIGHT FORK'
        else:
            reason='GREEN VISIBLE'
        obs.update(reason=reason,bounds=(2*x,2*y,2*(x+w),2*(y+h)))
        return obs

    def draw(self,view,pose):
        if self.profile:
            pixels.outline(view,pose)
        else:
            cv2.polylines(view,[self.poly],True,pixels.CYAN,1,cv2.LINE_AA)

    def observe(self,image,boxes,teach=False):
        if self.bottom_cfg and not teach:
            return self.bottom_preview(image,boxes)
        return self.check(masks(image),boxes,teach)

    def bottom_preview(self,image,boxes):
        """Read-only 0 degree preview. Never infer mechanical completion here."""
        g=self.bottom_cfg
        v,green,other=masks(image)
        # A green cube can obscure the middle of the lowered bar. Look for
        # both visible wings independently, without registering their edges.
        dark=(v<83)&(green==0)
        def coverage(strip):
            return np.mean(strip.sum(axis=0)>=8)
        wings=min(coverage(dark[105:166,40:105]),coverage(dark[105:166,184:244]))
        if wings>.60:
            down=self.inspect_down(green)
            check=measure(image,boxes,g)
            if not check['error'] and check.get('foot_y',0)>=g['y_safe_close']:
                return dict(check,pose='down',pocket='DOWN',reason='GREEN INSIDE')
            if check['error'] in ('EMPTY','NO_BOX','OFF_CENTER'):
                plan=guidance(v,green,other,boxes,down=True)
                if plan and (plan['mode']=='APART' or (check['error']!='OFF_CENTER'
                             and check['green_px']<.05*g['single_green_area'])):
                    down['guidance']=plan
                    if plan['mode'] in ('V','APART'):
                        down.pop('bounds',None)
                        down['reason']='PAIR OUTSIDE' if plan['mode']=='V' else 'APART / CHECK'
            return down
        if coverage(dark[:92,40:265])<.65:
            return dict(pose='unknown',pocket='UNKNOWN',reason='GATE MOVING')
        obs=measure(image,boxes,g)
        error=obs['error']
        state='BLOCKED'
        if error in ('TWO_GREENS','AREA_HIGH','REAR_GREEN'):
            state='MULTIPLE'
        elif obs.get('dark_object'):
            error='DARK OBJECT'
        elif error=='EMPTY':
            state='EMPTY'
        elif error in ('AREA_LOW','OFF_CENTER'):
            state='ENTERING'
        elif not error:
            state='SINGLE' if max(obs['bottom_y'],obs.get('foot_y',0))>=g['y_safe_close'] else 'ENTERING'
            error='BOTTOM OK' if state=='SINGLE' else 'EARLY'
        if state in ('MULTIPLE','ENTERING','EMPTY','SINGLE') or error=='NO_BOX':
            plan=guidance(v,green,other,boxes,rear=error=='REAR_GREEN')
            if plan:
                obs['guidance']=plan
                # One merged YOLO box may even fit the single-area window.
                # Pair evidence can only veto a ready candidate, never grant it.
                if state in ('SINGLE','ENTERING'):
                    state,error='MULTIPLE','GREEN PAIR'
            elif state=='MULTIPLE':
                obs['guidance']=dict(mode='HOLD',reason='CHECK GAP / SPACE')
        return dict(obs,pose='open',pocket=state,reason=error)

    def check(self,planes,boxes,teach=False):
        v,g,other=planes
        pose=self.pose(v,g)
        def wait(reason,state='UNKNOWN'):
            return dict(pocket=state,reason=reason,pose=pose)
        if pose=='unknown':
            return wait('CHECK FORKS / V')
        if pose=='down':
            return self.inspect_down(g)
        if self.reference is None:
            if not teach:
                return wait('NEED SINGLE REF')
            # Both halves must show the raised gate against the old background.
            change=(v[:self.upper]<92)&(self.v0[:self.upper]>125)
            raised=[]
            for side in (slice(0,160),slice(160,320)):
                p=np.zeros_like(change)
                p[:,side]=change[:,side]
                if np.count_nonzero(p.any(axis=0))<45 or p.sum()<250:
                    return wait('CHECK OPEN V')
                raised.append(p)
        hits=[]
        for box in boxes:
            if box.get('confidence',1)<.2:
                continue
            a,b,c,d=np.clip(np.array(box['xyxy'],float)//2,0,[320,240,320,240]).astype(int)
            if not np.any(self.zone[b:d,a:c]):
                continue
            if box['kind']!='green':
                return wait(box['kind'].upper(),'BLOCKED')
            hits.append((a,b,c,d))
        if len(hits)>1:
            return wait('TWO BOXES','MULTIPLE')
        # Label before clipping so an adjoining green cannot vanish at the V edge.
        n,labels,stats,_=cv2.connectedComponentsWithStats(g)
        counts=np.bincount(labels[self.zone>0],minlength=n)
        ids=np.flatnonzero(counts[1:]>55)+1
        if len(ids)>1:
            return wait('TWO GREENS','MULTIPLE')
        if significant(other&self.zone,65):
            return wait('OTHER COLOR','BLOCKED')
        dark=cv2.inRange(v,0,70)&self.zone
        if self.profile:
            # Suppress only similar luminance in the measured shadow. YOLO vetoes
            # and colour checks above apply to the whole zone without exemptions.
            similar=cv2.inRange(cv2.absdiff(self.v0,v),0,26)
            shadow=self.shadow & similar & cv2.inRange(self.v0,34,96) & cv2.inRange(v,34,70)
            if self.shadow_ref is not None:
                shadow &= cv2.inRange(cv2.absdiff(self.shadow_ref,v),0,12)
            dark &= ~shadow
        if not len(ids):
            if hits or cv2.countNonZero(g&self.zone)>20 or significant(dark,65):
                return wait('CHECK FLOOR')
            return wait('CLEAR','EMPTY')
        i=ids[0]
        x,y,w,h,area=map(int,stats[i])
        body=np.uint8(labels==i)*255
        if hits:
            a,b,c,d=hits[0]
            if not np.any(body[b:d,a:c]) or a<x-12 or c>x+w+12 or b<y-12:
                return wait('BOX MISMATCH','MULTIPLE')
        if self.reference:
            rw,rh,ra=self.reference
            if w>1.23*rw or h>1.23*rh or area>1.32*ra:
                return wait('MERGED RISK','MULTIPLE')
        if cv2.countNonZero(body & ~self.safe):
            return wait('CROSSES EDGE','ENTERING')
        if significant(dark & ~cv2.dilate(body,K,iterations=3),85):
            return wait('DARK OBJECT','BLOCKED')
        if w<24 or h<24 or area<.56*w*h or not .50<w/h<2:
            return wait('CHECK SHAPE')
        if self.reference and (w<.78*rw or h<.78*rh or area<.72*ra):
            return wait('SIZE MISMATCH')
        core=cv2.erode(body,K,iterations=3)
        smooth=cv2.medianBlur(v,3)
        seam=(cv2.absdiff(smooth[2:],smooth[:-2])>32)&(core[1:-1]>0)
        # A confirmed single can have a strong top-to-front face transition.
        # Compare edge positions relative to the silhouette on each axis.
        edges=[(np.flatnonzero(seam.sum(axis=1)>.48*w)+1-y)/h,
               (np.flatnonzero(seam.sum(axis=0)>.48*h)-x)/w]
        if self.edges is not None:
            for current,known in zip(edges,self.edges):
                if any(not np.any(abs(known-pos)<.055) for pos in current):
                    return wait('CHECK SEAM','MULTIPLE')
        if teach:
            self.reference=(w,h,area)
            self.reference_top=2*y
            self.raised=raised
            self.edges=edges
            self.shadow_ref=v
        elif self.profile and self.reference_top is not None and 2*y<self.reference_top-4:
            # Keep two half-resolution rows of tolerance for mask jitter.
            return wait('BEFORE REF','ENTERING')
        return dict(pocket='SINGLE',reason='MATCH',pose=pose,bounds=(2*x,2*y,2*(x+w),2*(y+h)))


def pixel_info(pocket):
    return dict(points=pixels.INNER,profile=pixels.PROFILE,
                outline=pocket.poly.tolist(),outer=pixels.OUTER)


def builtin():
    """Use the operator-confirmed 002_OBSERVE even without the original Pi folder."""
    with np.load(REFERENCE,allow_pickle=False) as data:
        if (str(data['empty_sha'])!=pixels.EMPTY_SHA or str(data['single_sha'])!=pixels.SINGLE_SHA):
            raise ValueError('内置参考来源不符')
        def planes(key):
            arr=data[key]
            if arr.shape!=(3,240,320) or arr.dtype!=np.uint8:
                raise ValueError('参考数据格式错误')
            return tuple(arr)
        pocket=Pocket(planes('empty'),pixels.INNER,pixels.PROFILE)
        obs=pocket.check(planes('single'),json.loads(str(data['boxes'])),teach=True)
        if obs.get('bounds')!=(170,314,386,480):
            raise ValueError('内置单绿参考校验失败 '+obs['reason'])
        # Native-resolution count on the SHA-verified 002 frame. Not the race DOWN pose.
        pocket.bottom_cfg=dict(gate_profile(),single_green_area=28400)
        return pocket


def restore(root):
    for path in sorted(root.glob('B3-gate-*/session.json'),reverse=True):
        data=json.loads(path.read_text(encoding='utf8'))
        info=data.get('gate_map',{})
        if path.parent.name==pixels.SOURCE or info.get('builtin')==pixels.SINGLE_SHA:
            return builtin(),pixels.SOURCE
        if not all(k in info for k in ('empty','points','single')):
            continue
        def read(key):
            name=info[key]
            if not isinstance(name,str) or '/' in name or '\\' in name or not name[:3].isdigit():
                raise ValueError('参考组名错误')
            folder=path.parent/name
            take=json.loads((folder/'take.json').read_text(encoding='utf8'))
            raw=(folder/'0000.png').read_bytes()
            if hashlib.sha256(raw).hexdigest()!=take['frames'][0]['sha256']:
                raise ValueError('参考原图校验失败')
            image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if image is None or image.shape!=(480,640,3):
                raise ValueError('参考图像尺寸错误')
            return image,take['frames'][0]['boxes']
        pocket=Pocket(read('empty')[0],info['points'],info.get('profile'))
        result=pocket.observe(*read('single'),teach=True)
        if result['pocket']!='SINGLE':
            raise ValueError('参考校验失败 '+result['reason'])
        return pocket,path.parent.name
    return builtin(),pixels.SOURCE


def include_reference(folder,session):
    """Keep reused event packages self-contained, without counting a preview as a new take."""
    source=folder.parent/session['reference_session']
    original=json.loads((source/'session.json').read_text(encoding='utf8'))
    info=original['gate_map']
    for key in ('empty','single'):
        name=info[key]
        if '/' in name or '\\' in name or not name[:3].isdigit():
            raise ValueError('参考组名错误')
        summary=next(t for t in original['takes'] if t['name']==name)
        (folder/name).mkdir()
        for file in ('take.json','0000.png'):
            shutil.copyfile(source/name/file,folder/name/file)
        session['takes'].append(dict(summary,reused=True))
    session['gate_map']=info


def status_lines(obs):
    if obs.get('pose')=='down':
        status='DOWN   '+obs['reason']
    elif obs['ready']:
        status='GATE READY  /  SINGLE'
    else:
        status='WAIT '+obs['reason']
    history=''
    if obs['locked']:
        history='HISTORY: '+obs['lock_reason']+'   CLEAR: OPEN + EMPTY 0.4s'
    return status,history


def teach(cam,det,folder,session,reuse=False,manual=False):
    cv2.namedWindow(TITLE,cv2.WINDOW_AUTOSIZE)
    points=[]
    empty=None
    pocket=None
    preview=None
    frozen=False
    def click(event,x,y,flags,param):
        if frozen and event==cv2.EVENT_LBUTTONDOWN and len(points)<3 and 0<=x<640 and 0<=y<480:
            points.append((x,y))
    cv2.setMouseCallback(TITLE,click)
    def store(window,index,complete):
        truth={'single_enclosure':True if index==3 else None}
        if window.mode=='event':
            truth['fork_side']=window.fork_side
            if 'reference_session' in session and 'gate_map' not in session:
                include_reference(folder,session)
            truth['reference']=session['gate_map'].copy()
        number=1+max((int(t['name'].split('_')[0]) for t in session['takes']),default=0)
        row=save_take(cv2,folder,number,index,window,
                      truth,camera_info(cv2,cam),complete)
        session['takes'].append(row)
        checkpoint(folder,session)
        print('SAVED',row,flush=True)
        return row['name']
    if not manual:
        pocket,name=restore(folder.parent) if reuse else (builtin(),pixels.SOURCE)
        session['reference_session']=name
        preview=GatePreview(pocket.observe)
        if name==pixels.SOURCE:
            session['gate_map']=dict(pixel_info(pocket),builtin=pixels.SINGLE_SHA,
                                     empty_sha=pixels.EMPTY_SHA,single_file='002_OBSERVE/0000.png',
                                     reference_top=pocket.reference_top)
            print('已加载内置单绿 002_OBSERVE。红十字是接触点，黄箭头是物块方向。HOLD 表示等待。',flush=True)
        print('复用参考',name,'请核对 H2 0°、H1 全开与区域。仅预览。',flush=True)
    else:
        print('H2 0°，H1 120° 放平空框，按回车保存。',flush=True)
        print('沿门内沿依次点左叉交点、V 尖、右叉交点。',flush=True)
        print('再用全开姿态和已核实的单绿按 G。',flush=True)
    print('预览中回车保存单帧，空格拍前后过程，1 记录左叉，2 记录右叉。Q 打包。全程只读。',flush=True)
    seq=0
    msg=''
    window=Window(session['pre_s'],session['post_s'])
    while True:
        history=''
        if frozen:
            view=empty.copy()
            for p in points:
                cv2.circle(view,p,4,(0,240,255),-1)
            if len(points)==3:
                try:
                    pocket=Pocket(empty,points)
                except ValueError as exc:
                    msg=str(exc)
                    points.clear()
                else:
                    session['gate_map']['points']=points.copy()
                    checkpoint(folder,session)
                    frozen=False
                    msg=''
                    print('标点已保存。手动确认 H1 全开，放一块稳妥入框的绿块，按 G。',flush=True)
                    continue
            status='Click inner edge: '+['LEFT FORK','V TIP','RIGHT FORK'][len(points)]+'    B undo / R restart'
        else:
            seq+=1
            record,_,_=read_frame(cam,det,seq)
            view=record['image'].copy()
            done=window.push(record)
            if pocket is None:
                status='H2 0  H1 120   ENTER save empty gate'
                if not manual:
                    pixels.outline(view,'down')
                    status+='   PIXEL'
            else:
                if preview is None:
                    pose=pocket.pose(*masks(record['image'])[:2])
                    status='H1 210   G save confirmed single green'
                else:
                    start=time.monotonic()
                    obs=preview.update(record['image'],record['boxes'],record['read_ns']/1e9,start)
                    record.update(gate=obs,gate_ms=round((time.monotonic()-start)*1000,3))
                    pose=obs.get('pose','unknown')
                    status,history=status_lines(obs)
                    if session.get('gate_map',{}).get('builtin'):
                        status+='   REF 002'
                        if 'green_px' in obs:
                            status+=f"  y={obs.get('bottom_y',0):.0f} A={obs['green_px']}"
                    if 'bounds' in obs:
                        b=obs['bounds']
                        cv2.rectangle(view,b[:2],b[2:],(50,245,80),2)
                pocket.draw(view,pose)
                if preview is not None:
                    paint_guidance(view,obs.get('guidance'))
            if window.active:
                status='CAPTURING '+(window.fork_side or 'event')+'   '+str(len(window.active))
        footer=f"SAVED {len(session['takes'])}   "+('Q zip' if session['takes'] else 'Q quit NO ZIP')
        if not frozen and preview and not window.active:
            footer+='    SPACE / 1 left / 2 right   '+('buffer OK' if window.span()>=session['pre_s'] else 'buffering')
        canvas=cv2.copyMakeBorder(view,0,72,0,0,cv2.BORDER_CONSTANT)
        for j,line in enumerate((status,footer,history or msg)):
            cv2.putText(canvas,line,(8,500+22*j),0,.51,(80,225,255),1,cv2.LINE_AA)
        cv2.imshow(TITLE,canvas)
        key,quit_now=window_key(cv2,TITLE)
        if window.active:
            if done or quit_now:
                store(window,None,done)
                window=Window(session['pre_s'],session['post_s'])
            if quit_now:
                return
            continue
        if quit_now:
            return
        if key=='r':
            points.clear()
            frozen=False
            pocket=preview=None
            window=Window(session['pre_s'],session['post_s'])
            msg=''
        elif frozen:
            if key=='b' and points:
                points.pop()
        elif (key in ('\r','\n') and pocket is None) or (key=='g' and pocket and not preview):
            if pocket:
                obs=pocket.observe(record['image'],record['boxes'],teach=True)
                if obs['pocket']!='SINGLE':
                    window.begin('still')
                    name=store(window,None,True)
                    session.setdefault('rejected',{})[name]=obs['reason']
                    checkpoint(folder,session)
                    window=Window(session['pre_s'],session['post_s'])
                    msg='G rejected, raw saved: '+obs['reason']
                    print(msg,flush=True)
                    continue
            window.begin('still')
            if pocket is None:
                empty=record['image']
                session['gate_map']={}
                session['gate_map']['empty']=store(window,23,True)
                if manual:
                    frozen=True
                else:
                    try:
                        pocket=Pocket(empty,pixels.INNER,pixels.PROFILE)
                    except ValueError as exc:
                        msg='Empty rejected: '+str(exc)+'   ENTER retry'
                        print(msg,flush=True)
                        window=Window(session['pre_s'],session['post_s'])
                        continue
                    session['gate_map'].update(pixel_info(pocket))
                    print('已应用像素轮廓。手动确认 H1 全开，放一块稳妥入框的绿块，按 G。',flush=True)
            else:
                session['gate_map']['single']=store(window,3,True)
                preview=GatePreview(pocket.observe)
            msg=''
            checkpoint(folder,session)
            window=Window(session['pre_s'],session['post_s'])
        elif key in ('\r','\n') and preview:
            window.begin('still')
            store(window,None,True)
            window=Window(session['pre_s'],session['post_s'])
            msg='Saved current frame'
        elif key in (' ','1','2') and preview:
            if window.begin('event'):
                window.fork_side={'1':'left','2':'right'}.get(key)
                msg=''
            else:
                msg='Buffering - press again when ready'
