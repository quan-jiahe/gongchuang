"""H1=120 H2=50, 640x480. Centimetres on the marked mat, right positive."""
import csv
from pathlib import Path
from statistics import median
from collections import deque
import numpy as np


def samples():
    with Path(__file__).with_suffix('.csv').open(encoding='utf8', newline='') as f:
        rows=list(csv.DictReader(f))
    if [r['id'] for r in rows]!=[f'G{i:03}' for i in range(1,21)]:
        raise ValueError('green50.csv: sample ids')
    for i,r in enumerate(rows):
        edge='C' if i<13 else 'R' if i<16 else 'L'
        if (r['h1'],r['h2'],r['edge'])!=('120','50',edge):
            raise ValueError(r['id'])
        for field in ('u','bottom_y'):
            values=list(map(int,r[field+'_7'].split()))
            if len(values)!=7 or median(values)!=int(r[field+'_px']):
                raise ValueError(r['id'])
    return (np.array([(float(r['bottom_y_px']),float(r['forward_cm'])) for r in rows[:13]]),
            np.array([(float(r['u_px']),float(r['right_cm'])) for r in rows[:1]+rows[13:]]))


def fit(data,forward):
    x,y=data.T
    design=np.column_stack((x,np.ones_like(x),y)) if forward else np.column_stack((x,np.ones_like(x)))
    coeff,_,rank,_=np.linalg.lstsq(design,x*y if forward else y,rcond=None)
    if rank!=design.shape[1]:
        raise ValueError('degenerate samples')
    if forward:
        a,b,c=coeff
        if c>=min(x) or a*c+b<=0:
            raise ValueError('invalid ground projection')
        return lambda v: float((a*v+b)/(v-c))
    slope,offset=coeff
    return lambda u: float(slope*u+offset)


def validate(data,forward):
    # Leave out all seven frames of a placement together.
    errors=[abs(fit(np.delete(data,i,axis=0),forward)(x)-y) for i,(x,y) in enumerate(data)]
    return float(np.mean(errors)),max(errors)


class Gauge:
    def __init__(self,mode):
        if mode not in ('forward','side15'):
            raise ValueError(mode)
        self.forward=mode=='forward'
        data=samples()[0 if self.forward else 1]
        self.predict=fit(data,self.forward)
        self.window=deque(maxlen=7)
        self.edge=None

    def read(self,p):
        result=self._point(p)
        if result is None:
            self.window.clear()
            return 'No valid green / outside calibration'
        edge,value=result
        if edge!=self.edge:
            self.window.clear()
            self.edge=edge
        self.window.append((value,p['pixel_status'] in ('MATCH','CLIPPED')))
        if len(self.window)<7:
            return f'{edge} {len(self.window)}/7'
        x=median(v for v,_ in self.window)
        if sum(ok for _,ok in self.window)<4:
            return 'Check green detection'
        if not (188<=x<=386 if self.forward else 49<=x<=620):
            return 'Outside calibration'
        tag='MAT FWD' if self.forward else 'RIGHT @15'
        return f'{tag} {self.predict(x):+.1f} cm  {edge}={x}px'

    def _point(self,p):
        if p.get('pixel_status') not in ('MATCH','HSV_ONLY','CLIPPED','CHECK'):
            return None
        l,c,r=p['L_u'],p['C_u'],p['R_u']
        if self.forward:
            v=p['bottom_y']
            if p['pixel_status']!='CLIPPED' and abs(c-298)<=12:
                return 'bottom',v
        # The operator places the near edge on the 15 cm line in side15 mode.
        elif r<296:
            return 'R',r
        elif l>296:
            return 'L',l
        elif abs(c-296)<=6:
            return 'C',c
        return None


if __name__=='__main__':
    for data,forward in zip(samples(),(True,False)):
        print('forward' if forward else 'right@15',len(data),'LOO mean/max cm',validate(data,forward))
