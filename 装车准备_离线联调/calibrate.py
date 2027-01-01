"""Measurement tools. Never substitute the CAD nominal for a missing measured number."""
import math, json
from pathlib import Path
FILE=Path(__file__).with_name('calibration.json')
def number(x):
    return type(x) in (float,int) and math.isfinite(x)
def problems(cfg):
    ref=json.loads(Path(__file__).with_name("reference").joinpath('schema.json').read_text(encoding='utf8'))
    if not isinstance(cfg,dict) or cfg.get('version')!=1 or cfg.get('limits')!=ref['limits']:
        return ['version / limits']
    bad=[]
    for k in ref['measured']:
        x=cfg['measured'].get(k)
        if k in ('inbox','danger_roi'):
            ok=(isinstance(x,list) and len(x)==4 and all(number(v) for v in x)
                and 0<=x[0]<x[2]<=1 and 0<=x[1]<x[3]<=1)
        elif k=='material_side':ok=x in ('left','right')
        elif k.endswith('_sign'):ok=number(x) and x in (-1,1)
        else:
            bound={'full_mass_g':1500,'start_length_mm':300,'start_width_mm':300,'start_height_mm':200,
                   'pixel_deadband':150,'camera_latency_p95_ms':199,'start_exit_limit_ms':180000,
                   'stop_y_px':470,'lip_y_px':480,'encoder_max_count_per_s':190000}.get(k,1e7)
            ok=number(x) and 0<x<=bound and (k!='stop_y_px' or x>=60)
        if not ok:bad.append(k)
    return bad+[k for k in ref['review'] if cfg['review'].get(k) is not True]

def wrap16(a,b):return ((b-a+32768)&65535)-32768
def measurement(path_mm, turns, ticks, track_dist, angle_deg):
    if any(not number(x) or x<=0 for x in (path_mm,turns,abs(ticks),track_dist,abs(angle_deg))):
        raise ValueError("provide positive distances and magnitudes")
    return dict(diameter_mm=path_mm/math.pi/turns, counts_per_output_rev=abs(ticks)/turns,
                sign=1 if ticks>0 else -1, effective_track_mm=track_dist/math.radians(abs(angle_deg)))

class Odometry:
    def __init__(self,cfg):
        self.c=cfg['measured']; self.last=None; self.pose=(0.,0.,0.)
        for s in ('left','right'):
            if self.c[s+'_sign'] not in (-1,1) or not number(self.c[s+'_sign']):raise ValueError('sign')
        for k in ('left_diameter_mm','right_diameter_mm','left_counts_per_output_rev',
                  'right_counts_per_output_rev','effective_track_mm','encoder_max_count_per_s'):
            if not number(self.c[k]) or self.c[k]<=0:raise ValueError('missing '+k)
    def step(self,t,l,r):
        if not all(type(q)==int and 0<=q<=65535 for q in [l,r]) or type(t)!=int or t<0:
            raise ValueError('invalid sample')
        if self.last is None:self.last=(t,l,r);return self.pose
        ot,ol,orr=self.last
        dt=t-ot
        dl,dr=wrap16(ol,l),wrap16(orr,r)
        max_counts=self.c['encoder_max_count_per_s']*dt/1000+1
        if not 0<dt<160 or max_counts>=32768 or max(abs(dl),abs(dr))>max_counts:raise ValueError('encoder gap / jump')
        lmm,rmm=[n*self.c[s+'_sign']*math.pi*self.c[s+'_diameter_mm']/self.c[s+'_counts_per_output_rev']
                 for n,s in [(dl,'left'),(dr,'right')]]
        x,y,a=self.pose;da=(rmm-lmm)/self.c['effective_track_mm'];v=(lmm+rmm)/2
        factor=(math.sin(da/2)/(da/2)) if abs(da)>1e-9 else 1.
        self.last=t,l,r
        self.pose=(x+v*factor*math.cos(a+da/2),y+v*factor*math.sin(a+da/2),a+da)
        return self.pose
