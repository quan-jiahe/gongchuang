"""Host-side same-frame visibility, pose, green candidates and zone observations."""
import hashlib
import json
import math
from pathlib import Path

from .race import validate, missing, blank_profile, DOWN, FRONT
from .green_check import analyze, blank_config, _ready
from .visual_nav import inside, project


def load(path):
    value=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if Path(path).name=='race.json' and value.get('motion',{}).get('turn_pwm') is None:
        value['motion']['turn_pwm']=30
    return value


def fingerprint():
    h=hashlib.sha256()
    for path in ('race.json','green.json','floor.json'):
        h.update(Path(path).read_bytes())
    return h.hexdigest()


def problems():
    absent=[]
    for p in ('race.json','green.json','floor.json'):
        if not Path(p).is_file():
            absent.append(p)
    if 'race.json' not in absent:
        absent.extend(missing(load('race.json')))
    if 'green.json' not in absent:
        green=load('green.json')
        absent.extend('green.'+k for k in blank_config()
                      if k!='watershed_peak_ratio' and green.get(k) is None)
        if not _ready(green):
            absent.append('green.json 未完成颜色、形状及面积标定')
    return absent


def rect(box):
    x,y,r,b=box
    if not (0<=x<r<=640 and 0<=y<b<=480):
        raise ValueError(f'无效像素范围 {box}')
    return int(x),int(y),math.ceil(r),math.ceil(b)


def cut(img, box):
    x,y,r,b=rect(box)
    return img[y:b,x:r]


def overlap(box, roi):
    return box[0]<roi[2] and box[2]>roi[0] and box[1]<roi[3] and box[3]>roi[1]


def contains(roi,box,pad):
    x,y,r,b=roi
    return x+pad<=box[0] and y+pad<=box[1] and r-pad>=box[2] and b-pad>=box[3]


def ground(model, box):
    x,y,r,b=box
    u=(x+r)/2
    if (x<=0 or r>=640 or b>=480 or not inside(model['hull'],u,b)):
        return None
    f,l=project(model['matrix'],u,b)
    return (f,l) if math.isfinite(l) and 0<f<5 else None


def corridor(i, locations, boxes, model, v, pose):
    """A conservative radial approach cone, including forward overrun."""
    x,y=locations[i]
    dist=math.hypot(x,y)
    free=5.
    others=[(p,boxes[j]['xyxy']) for j,p in enumerate(locations) if j!=i]
    others.extend((ground(model,b),b) for b in boxes[i]['adhesion'].get('neighbors',[]))
    # A far lateral out-of-hull object must not veto every visible candidate.
    # Unknown positions touching the visual path from the wings to G remain conflicts.
    path=[pose['pocket'],*pose['wings'],boxes[i]['xyxy']]
    left=min(b[0] for b in path)-v['margin_px']
    right=max(b[2] for b in path)+v['margin_px']
    for pt,bounds in others:
        if pt is None:
            if bounds[2]<left or bounds[0]>right:
                continue
            return None
        a,b=pt
        along=(a*x+b*y)/dist
        gap=abs(a*y-b*x)/dist-v['sweep_m']
        if along>0 and along<=dist+v['coast_m']:
            if gap<=0:
                return None
            free=min(free,gap)
    return [x,y,free]


class View:
    def __init__(self):
        import cv2
        import numpy as np
        issues=problems()
        if issues:
            raise ValueError('待实测 '+' '.join(issues))
        self.cfg=load('race.json')
        validate(self.cfg)
        # Keep archived poses out of both the matcher and transition checks.
        self.cfg['poses']={k:self.cfg['poses'][k] for k in blank_profile()['poses']}
        self.v=self.cfg['vision']
        self.floor=load('floor.json')
        self.green=load('green.json')
        self.profiles={'green':self.green}
        self.digest=fingerprint()
        if self.floor.get('source')!='measured' or self.floor.get('size')!=[640,480]:
            raise ValueError('floor.json 必须由实测地面点生成')
        for key in (str(DOWN),str(FRONT)):
            if key not in self.floor:
                raise ValueError(f'floor.json 缺少 H2 {key}° 实测标定')
            model=self.floor[key]
            if len(model['hull'])<3 or len(model['matrix'])!=9:
                raise ValueError('地面标定缺失 '+key)
            if model['check_max_m']>=min(self.v['sweep_m'], self.v['center_m']):
                raise ValueError('地面验证误差已超过切入余量 '+key)
        self.templates={}
        for color in ('red','blue','purple','black'):
            for pair in self.cfg['zone'][color]:
                lo,hi=pair
                if len(lo)!=3 or len(hi)!=3 or not all(
                        type(a) is type(b) is int and 0<=a<=b<=n
                        for a,b,n in zip(lo,hi,(179,255,255))):
                    raise ValueError('HSV 范围 '+color)
        for key,pose in self.cfg['poses'].items():
            g,h=map(int,key.split('_'))
            if not any(r['h1']==g and r['h2']==h for r in self.green['references']):
                raise ValueError('缺单绿面积参考 '+key)
            rect(pose['pocket'])
            for box in pose['patches']+pose['wings']:
                rect(box)
            img=cv2.imdecode(np.frombuffer(Path(pose['template']).read_bytes(),np.uint8),1)
            if img is None or img.shape!=(480,640,3):
                raise ValueError('空框模板分辨率错误 '+key)
            self.templates[key]=img
        for key,img in self.templates.items():
            if self.match(img)!=key:
                raise ValueError('姿态特征无法区分 '+key)

    def match(self,img):
        import cv2
        good=[]
        for key,ref in self.templates.items():
            patches=self.cfg['poses'][key]['patches']
            if max(cv2.absdiff(cut(img,b),cut(ref,b)).mean() for b in patches)<=self.v['pose_error']:
                good.append(key)
        return good[0] if len(good)==1 else None

    def measurements(self,img,boxes,g,h):
        return analyze(img,boxes,self.green,g,h)

    def eligible(self,box):
        return True

    def observe(self,img,boxes):
        import cv2
        import numpy as np
        from .race_zone import locate_zones
        key=self.match(img)
        result=dict(calibrated=True,profile=self.digest,pose=None,targets=[],pocket='unknown',
                    entry_clear=False,zones={}, offers=[],cargo_kind=None)
        if self.cfg.get('gate',{}).get('enabled') and not hasattr(self,'field'):
            from .pocket_check import measure
            gate=result['gate']=measure(img,boxes,self.cfg['gate'])
            if 'bounds' in gate and hasattr(self,'floor'):
                gate['xy']=ground(self.floor[str(DOWN)],gate['bounds'])
        if not key:
            return result
        g,h=map(int,key.split('_'))
        result['pose']=[g,h]
        v=self.v
        pose=self.cfg['poses'][key]
        pocket,wings=pose['pocket'],pose['wings']
        model=self.floor[str(h)]
        positions=[ground(model,b['xyxy']) for b in boxes]
        hits=[]
        occupied=np.zeros((480,640),np.uint8)
        cut(occupied,pocket)[:]=1
        for w in wings:
            cut(occupied,w)[:]=1
        evidence=self.measurements(img,boxes,g,h)
        for i,(box,obs) in enumerate(zip(boxes,evidence)):
            if obs:
                box['adhesion']=obs
            bounds=obs.get('bounds',box['xyxy']) if obs else box['xyxy']
            if any(overlap(bounds,r) or overlap(box['xyxy'],r) for r in [pocket,*wings]):
                hits.append(i)
            if obs and obs['state']=='single' and positions[i] and self.eligible(box):
                pt=corridor(i,positions,boxes,model,v,pose)
                if pt:
                    result['offers'].append([box['kind'],*pt])
                    if box['kind']=='green':
                        result['targets'].append(pt)
        status='empty'
        if hits:
            status='conflict'
            if len(hits)==1:
                j=hits[0]
                obs=evidence[j]
                if obs and obs['state']=='single' and positions[j]:
                    x,y,r,b=obs['bounds']
                    no_side=not any(overlap([x,y,r,b],w) for w in wings)
                    if no_side and overlap([x,y,r,b],pocket):
                        status='single' if contains(pocket,[x,y,r,b],v['margin_px']) else 'entering'
                        result['cargo_kind']=boxes[j]['kind']
                        boxes[j]['in_pocket']=True
                        result['cargo_xy']=positions[j]
                        # Only remove pixels matching the selected item, never a full box.
                        profile=self.profiles[boxes[j]['kind']]
                        tile=cut(img,[x,y,r,b])
                        mask=cv2.inRange(cv2.cvtColor(tile,cv2.COLOR_BGR2HSV),
                                         tuple(profile['hsv_low']),tuple(profile['hsv_high']))
                        occupied[y:b,x:r][mask>0]=0
        delta=cv2.absdiff(img,self.templates[key]).max(axis=2)
        residual=int(np.count_nonzero((delta>v['foreground_delta']) & (occupied>0)))
        if residual>v['max_residual_px'] and status!='conflict':
            status='unknown'
        result.update(pocket=status, residual=residual,entry_clear=status not in ('unknown','conflict'),
                      zones=locate_zones(img,boxes,self.cfg['zone']) if not hasattr(self,'field') else {})
        return result
