"""Demo 08 configuration and additional same-frame observations. Pi host only for OpenCV."""
import hashlib
import math
import json
from pathlib import Path

from .danger import blank_danger, validate_danger, detect, assess, number, overlaps
from .green_check import analyze, _ready
from .race_view import View, fingerprint, load
from .trip_zone import panels, observe_zone, occupied

KINDS=('green','black','orange')
POINTS={'green':5,'black':10,'orange':15}
STOCK={'green':8,'black':4,'orange':4}


def blank_full():
    return dict(danger=blank_danger(), position_tol=None, reserve_s=None, seconds_per_m=None,
                review_s=None, reposition_s=None,
                items={k:dict(enabled=(k=='green'),seconds=None,chance=None,slot_px=None)
                       for k in KINDS})


def validate_full(cfg):
    validate_danger(cfg['danger'])
    for k in ('position_tol','reserve_s','seconds_per_m','review_s','reposition_s'):
        if not number(cfg.get(k)) or cfg[k]<=0:
            raise ValueError('待实测 full.'+k)
    if not (cfg['review_s']<15 and cfg['reposition_s']<=5
            and cfg['position_tol']<1 and cfg['reserve_s']<180):
        raise ValueError('落区复核容差或余时越界')
    for k in KINDS:
        item=cfg['items'][k]
        if type(item['enabled']) is not bool or (k=='green' and not item['enabled']):
            raise ValueError(k+' enabled')
        if not item['enabled']:
            continue
        for name,bound in (('seconds',180),('chance',1),('slot_px',640)):
            if not number(item.get(name)) or not 0<item[name]<=bound:
                raise ValueError('待实测 '+k+'.'+name)


def full_fingerprint(cfg):
    digest=hashlib.sha256(fingerprint().encode())
    digest.update(json.dumps(cfg,sort_keys=True,allow_nan=False).encode())
    for k in ('black','orange'):
        if cfg['items'][k]['enabled']:
            digest.update(Path(k+'.json').read_bytes())
    return digest.hexdigest()


class MultiView(View):
    def __init__(self):
        super().__init__()
        self.full=load('finish.json')
        validate_full(self.full)
        self.digest=full_fingerprint(self.full)
        self.profiles={'green':self.green}
        for k in ('black','orange'):
            if not self.full['items'][k]['enabled']:
                continue
            profile=load(k+'.json')
            if not _ready(profile):
                raise ValueError(k+' 单件特征未完成标定')
            for key in self.templates:
                g,h=map(int,key.split('_'))
                if not any(q['h1']==g and q['h2']==h for q in profile['references']):
                    raise ValueError(f'{k} 缺少 {key} 标定')
            self.profiles[k]=profile

    def measurements(self,img,boxes,g,h):
        # The same connected-component analysis uses independent color/shape references.
        observations=[None]*len(boxes)
        for k,cal in self.profiles.items():
            tagged=[dict(b,kind='green' if b['kind']==k else 'other') for b in boxes]
            for i,obs in enumerate(analyze(img,tagged,cal,g,h)):
                if obs:
                    observations[i]=obs
        return observations

    def observe(self,img,boxes):
        self.field=panels(img,self.cfg['zone'])
        # Inspect every raw frame even if the moving gate invalidates pose matching.
        raw=detect(img,boxes,self.full['danger'])
        result=super().observe(img,boxes)
        result['safety']=dict(raw,valid=False)
        result['banks']={}
        if not result['pose']:
            # Keep an already moving servo alive only while the sensor is working.
            # Unrecognized geometry can never authorize driving.
            areas=[a for p in self.cfg['poses'].values() for a in [p['pocket'],*p['wings']]]
            result['safety']['transition_ok']=raw['valid'] and not any(
                overlaps(o['xyxy'],a) for a in areas for o in raw['objects'])
            result['safety']['raw_valid']=raw['valid']
            return result
        g,h=result['pose']
        pose=self.cfg['poses'][f'{g}_{h}']
        result['safety']=assess(raw,pose,self.floor[str(h)],self.v,self.full['danger'],h,
                                self.field.get('blue',{}).get('panels',[]))
        # A paired, close opposing zone bars the approach even if no block is detected.
        left=min(q[0] for q in [pose['pocket'],*pose['wings']])-self.v['margin_px']
        right=max(q[2] for q in [pose['pocket'],*pose['wings']])+self.v['margin_px']
        near=self.full['danger']['near_y_'+str(h)]
        result['safety']['zones']={team:(-1 if (p['material'][0]+p['injured'][2])<640 else 1)
            for team,p in self.field.items() if p['material'][0]<right and p['injured'][2]>left
            and max(p['material'][3],p['injured'][3])>=near}
        # HSV-only objects are absent from YOLO's neighbour list. Exclude them
        # from the planned diagonal pickup corridor as well as the current path.
        obstacles=[obj for obj in result['safety']['objects'] if not obj.get('panel')]
        def reachable(offer):
            _,x,y,_=offer
            length=math.hypot(x,y)
            for obj in obstacles:
                for u,w in obj.get('floor',[]):
                    along=(u*x+w*y)/length
                    if (0<along<=length+self.v['coast_m'] and
                            abs(u*y-w*x)/length<=self.v['sweep_m']+self.full['danger']['pad_m']):
                        return False
            return True
        result['offers']=[offer for offer in result['offers'] if reachable(offer)]
        result['targets']=[offer[1:] for offer in result['offers'] if offer[0]=='green']
        result['lane_clear']=not result['safety']['zones'] and not any(
            o['xyxy'][0]<right and o['xyxy'][2]>left for o in obstacles) and not any(
            not b.get('in_pocket') and b['xyxy'][0]<right and b['xyxy'][2]>left for b in boxes)
        # Do not rely on the detector alone when clearing an intended drop site.
        zone_boxes=boxes+[dict(kind='danger',xyxy=o['xyxy']) for o in obstacles if o['source']=='hsv']
        for team,pair in self.field.items():
            result['banks'][team]={k:observe_zone(pair,zone_boxes,self.cfg['zone'],k,
                                   self.full['items'][k]['slot_px']) for k in self.profiles}
        return result

    def eligible(self,box):
        return not occupied(box,self.field)
