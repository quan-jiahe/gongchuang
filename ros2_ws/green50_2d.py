"""H1 120, H2 50. Convert an isolated green block's indicated edge to mat cm."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import tempfile
import zipfile

import cv2
import numpy as np

from green_samples import PLAN, BURST
from green50 import samples

ROOT=Path(__file__).resolve().parent
MODEL=ROOT/'green50_2d.json'
ROWS=ROOT/'green50_rows.csv'
# Fixed landmarks in G007 / ROW03: six mat marks, two centre-line ticks,
# then two background details. No green target coordinates used here.
OLD=np.array([[96,395],[196,392],[294,388],[390,388],[490,387],[587,384],
              [295,330],[296,296],[435,125],[451,16]],float)
NEW=np.array([[101,406],[203,406],[300,408],[397,411],[498,412],[590,409],
              [301,345],[302,310],[440,137],[459,31]],float)
ALIGN=np.linalg.lstsq(np.column_stack([OLD,np.ones(len(OLD))]),NEW,rcond=None)[0]
# 19:16:25, G002. Same six floor marks and two centre ticks as NEW.
# No target pixels or target distances are used to estimate the D -> B map.
D_MARKS=np.array([[97,389],[200,386],[299,383],[399,384],[501,384],[598,380],
                  [301,323],[302,291]],float)
D_ALIGN=np.linalg.lstsq(np.c_[D_MARKS,np.ones(len(D_MARKS))],NEW[:8],rcond=None)[0]
RIMS={'A':[416,426,434,435],'B':[440,450,459,459],'C':[447,458,466,467],
      'D':[406.5,417,424.5,425.5]}
RIM_ORDER=tuple(sorted(RIMS,key=lambda k:RIMS[k][0]))
RIM_REFS=np.array([RIMS[k] for k in RIM_ORDER],float)


def rim_profile(image,top=390):
    """Keep the raw rim heights for later replay, including unrecognised views."""
    if image.shape!=(480,640,3):
        return None
    dark=cv2.cvtColor(image[top:478,215:365],cv2.COLOR_BGR2GRAY)<65
    solid=dark[:-7]&dark[3:-4]&dark[7:]
    return np.where(solid.any(axis=0),solid.argmax(axis=0)+top,0).tolist()


def match_rim(profile):
    y=np.asarray(profile)
    if y.shape!=(150,) or np.count_nonzero(y)<135:
        return None
    y=np.where(y==0,390,y)
    signature=np.array([np.percentile(y,5),np.median(y),np.median(y[:20]),np.median(y[-20:])])
    best,second,*_=sorted((max(abs(signature-ref)),name) for name,ref in RIMS.items())
    if best[1]=='D':
        # Narrow tolerance for the new view. Check both slopes as well as height.
        expected=np.interp(np.arange(150),[0,68,149],[428,406,428])
        if best[0]>2 or np.mean(abs(y-expected)<=3)<.90:
            return None
    return best[1] if best[0]<=4 and best[0]<second[0] else None


def view_id(image):
    return match_rim(rim_profile(image))


def rim_height(profile):
    """Equivalent tip row from the four measured profile statistics, or None."""
    y=np.asarray(profile,dtype=float)
    if y.shape!=(150,) or not np.isfinite(y).all():
        return None
    valid=(y>=390)&(y<=470)
    if valid.sum()<135 or min(valid[:20].sum(),valid[-20:].sum())<16:
        return None
    s=np.array([np.percentile(y[valid],5),np.median(y[valid]),
                np.median(y[:20][valid[:20]]),np.median(y[-20:][valid[-20:]])])
    # Tip, full median and both ends move monotonically together. Allow one
    # pixel of quantisation at the extremes but never extrapolate a transform.
    levels=RIM_REFS.mean(axis=1)
    level=s.mean()
    if not levels[0]-1<=level<=levels[-1]+1:
        return None
    expected=np.array([np.interp(level,levels,col) for col in RIM_REFS.T])
    if max(abs(s-expected))>2.5:
        return None
    # Reject a horizontal band, broken V, misplaced apex or occluded wing.
    # The two wing medians represent x=9.5 and 139.5 in the 150-column ROI.
    tip=expected[0]
    x=np.arange(150)
    left=(68-x)*(expected[2]-tip+1)/58.5
    right=(x-68)*(expected[3]-tip+1)/71.5
    residual=abs(y-(tip-1+np.maximum(left,right)))
    inliers=valid & (residual<=3.5)
    if inliers.sum()<135 or inliers[58:79].sum()<16:
        return None
    return float(tip)


def interpolate_rim(height,transforms):
    """Interpolate raw pixel -> B maps. Never extrapolate a missing end view."""
    if not isinstance(height,(int,float)) or not np.isfinite(height):
        return None
    keys=[k for k in RIM_ORDER if k in transforms]
    for a,b in zip(keys,keys[1:]):
        lo,hi=RIMS[a][0],RIMS[b][0]
        if lo<=height<=hi:
            w=(height-lo)/(hi-lo)
            return (1-w)*transforms[a]+w*transforms[b]
    return None


# Repeat to B. Floor tick displacement ~5.5 px at v=300, ~7.1 px at 400.
REPEAT_ALIGN=np.array([[1.,0.],[0.,1/1.016],[.5,300-305.5/1.016]])



def read_rows(path):
    path=Path(path)
    if path.is_dir():
        path=path/'points.csv'
    if path.suffix.lower()=='.zip':
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if Path(n).name=='points.csv']
            if len(names)!=1:
                raise ValueError('ZIP 内应有一个 points.csv')
            raw=z.read(names[0])
            prefix=names[0][:-len('points.csv')]
            for i in range(1,4):
                name=prefix+f'ROW{i:02}.json'
                if name in z.namelist():
                    check_burst(json.loads(z.read(name)),raw,i)
    else:
        raw=path.read_bytes()
        for i in range(1,4):
            name=path.with_name(f'ROW{i:02}.json')
            if name.is_file():
                check_burst(json.loads(name.read_bytes()),raw,i)
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))),hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()


def check_burst(doc,raw,i):
    rows={r['id']:r for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))}
    indices=doc['stable_indices']
    if (doc['size']!=[640,480] or len(doc['frames'])!=BURST or
            not 5<=len(set(indices))==len(indices)<=BURST or
            not all(0<=k<BURST for k in indices)):
        raise ValueError(f'ROW{i} 帧不完整')
    for j,x in enumerate(PLAN[i-1][1]):
        row=rows[f'ROW{i:02}_{j+1}']
        pts=[doc['frames'][k]['points'][j] for k in indices]
        if (int(row['stable_frames'])!=len(indices) or
                any(p['right_cm']!=x or p['reference']!=row['reference'] for p in pts) or
                any(statistics.median(p[key] for p in pts)!=float(row[key]) for key in ('edge_u','bottom_y'))):
            raise ValueError(row['id']+' 与采集记录不一致')


def combine(extra):
    samples()  # also check the seven-frame medians of the original run
    base=ROOT/'green50.csv'
    with base.open(encoding='utf-8-sig') as f:
        points=[dict(id=r['id'],group=r['id'],u=float(r['u_px']),v=float(r['bottom_y_px']),
                     right=float(r['right_cm']),forward=float(r['forward_cm']),edge=r['edge'],
                     status=r['pixel_status'],use=r['id']!='G020') for r in csv.DictReader(f)]
    rows,digest=read_rows(extra)
    if digest!='40ce0ad160c4d390d2230c5eb03eaf15e6150d20016d24e8f5dc5690df16f35a':
        raise ValueError('本次画面对齐仅适用于 20261230-182920 三排数据，其他批次需重核参照点')
    expected=[(i,j,y,x) for i,(y,xs) in enumerate(PLAN,1) for j,x in enumerate(xs,1)]
    if len(rows)!=len(expected):
        raise ValueError('三排需要 4+2+4 共 10 个位置')
    for r,(i,j,y,x) in zip(rows,expected):
        tag=f'ROW{i:02}_{j}'
        ref='R' if x<0 else 'L'
        u,v=float(r['edge_u']),float(r['bottom_y'])
        if ((r['id'],int(r['h1']),int(r['h2']),float(r['forward_cm']),float(r['right_cm']),r['reference'])
                !=(tag,120,50,y,x,ref) or not 5<=int(r['stable_frames'])<=7 or
                not 0<=int(r['matched_frames'])<=int(r['stable_frames']) or
                not 0<u<639 or not 0<v<479 or (u-298)*x<=0 or (j>1 and u<=points[-1]['u'])):
            raise ValueError('检查 '+tag+' 的位置、顺序与基准边')
        points.append(dict(id=tag,group=tag.split('_')[0],u=u,v=v,right=x,forward=y,edge=ref,
                           status='MATCH' if int(r['matched_frames']) else 'HSV_ONLY',use=True))
    for p in points:
        p['raw_uv']=[p['u'],p['v']]
        if p['id'].startswith('G'):
            p['u'],p['v']=map(float,[p['u'],p['v'],1]@ALIGN)
    return points,digest


def matrix(points):
    pix=np.array([(p['u'],p['v']) for p in points],float)
    ground=np.array([(p['right'],p['forward']) for p in points],float)
    H,_=cv2.findHomography(pix,ground,0)
    if H is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H)!=3:
        raise ValueError('地面投影退化')
    denom=pix@H[2,:2]+H[2,2]
    if min(denom)*max(denom)<=0:
        raise ValueError('标定区跨越投影奇点')
    return H


def project(H,u,v):
    a,b,c=H@np.array([u,v,1.0])
    if abs(c)<1e-8:
        raise ValueError('投影奇点')
    return np.array([a/c,b/c])


def evaluate(points):
    train=[p for p in points if p['use']]
    H=matrix(train)
    hull=cv2.convexHull(np.array([(p['u'],p['v']) for p in train],np.float32))[:,0,:]
    for p in points:
        truth=np.array([p['right'],p['forward']])
        p['fit_error_cm']=(project(H,p['u'],p['v'])-truth).tolist()
        if p['use']:
            # All blocks in a photograph are held out together.
            fold=matrix([q for q in train if q['group']!=p['group']])
            p['held_out_error_cm']=(project(fold,p['u'],p['v'])-truth).tolist()
    def stats(subset):
        e=np.array([p['held_out_error_cm'] for p in subset])
        length=np.linalg.norm(e,axis=1)
        return dict(n=len(e),mae_right=float(abs(e[:,0]).mean()),mae_forward=float(abs(e[:,1]).mean()),
                    mean_2d=float(length.mean()),max_2d=float(length.max()),worst=subset[int(length.argmax())]['id'])
    return dict(h1=120,h2=50,size=[640,480],coordinates='right_cm,forward_cm',matrix=H.tolist(),
                hull=hull.tolist(),points=points,validation=stats(train),
                rows_only=stats([p for p in train if p['id'].startswith('ROW')]))


def repeat_check(H):
    rows,digest=read_rows(ROOT/'green50_repeat.csv')
    if digest!='95a9453068d2a29206b915a627e2c426e30fd93edad091f2f68db9c8d755db60':
        raise ValueError('复测表已改变，需重新核对视角')
    result=dict(csv_sha256=digest,align=REPEAT_ALIGN.tolist())
    for key in ('raw','aligned'):
        errors={}
        for row in rows:
            u,v=float(row['edge_u']),float(row['bottom_y'])
            if key=='aligned':
                u,v=[u,v,1]@REPEAT_ALIGN
            errors[row['id']]=(project(H,u,v)-[float(row['right_cm']),float(row['forward_cm'])]).tolist()
        e=np.array(list(errors.values()))
        lengths=np.linalg.norm(e,axis=1)
        result[key]=dict(mean_2d=float(lengths.mean()),max_2d=float(lengths.max()),
                         mae_xy=np.abs(e).mean(axis=0).tolist(),errors_cm=errors)
    return result


def calibrate(source=None,out=MODEL):
    path=Path(source) if source else ROWS
    points,digest=combine(path)
    result=evaluate(points)
    result['repeat']=repeat_check(np.array(result['matrix']))
    result.update(align=ALIGN.tolist(),row_csv_sha256=digest,base_sha256=hashlib.sha256((ROOT/'green50.csv').read_bytes()).hexdigest())
    print('SOURCE',path)
    for name in ('validation','rows_only'):
        print(name,{k:round(v,3) if isinstance(v,float) else v for k,v in result[name].items()})
    print('G020 clipped bottom: excluded, diagnostic only')
    content=json.dumps(result,indent=2,allow_nan=False)
    with tempfile.NamedTemporaryFile('w',encoding='utf8',dir=out.parent,delete=False) as tmp:
        tmp.write(content)
        tmp.flush()
        os.fsync(tmp.fileno())
    Path(tmp.name).replace(out)
    print('B3_GREEN50_2D',out)
    return result


class Gauge2D:
    def __init__(self,path=MODEL):
        data=json.loads(path.read_text(encoding='utf8'))
        if (data['h1'],data['h2'],data['size'],data['coordinates'])!=(120,50,[640,480],'right_cm,forward_cm'):
            raise ValueError('标定姿态不匹配')
        self.H=np.array(data['matrix'])
        self.align=np.array(data['align'])
        self.transforms={'A':self.align,'B':np.eye(3,2),'C':REPEAT_ALIGN,'D':D_ALIGN}
        self.view=None
        self.result=None
        self.hull=np.array(data['hull'],np.float32)
        from collections import deque
        self.window=deque(maxlen=BURST)

    def transform(self,view):
        if isinstance(view,str):
            return self.transforms.get(view)
        return interpolate_rim(view,self.transforms)

    def locate(self,u,v,view):
        transform=self.transform(view)
        if transform is None:
            return None
        u,v=[u,v,1]@transform
        if cv2.pointPolygonTest(self.hull,(float(u),float(v)),True)<-1.0:
            return None
        return project(self.H,u,v)

    def read(self,p,view,reference=None):
        self.result=None
        # Legacy surveys passed a fixed letter. Live surveys pass the measured
        # height and must remain stable across the entire same-frame burst.
        auto=isinstance(view,(int,float))
        mode='AUTO' if auto else view
        if mode!=self.view:
            self.window.clear()
            self.view=mode
        if self.transform(view) is None:
            self.window.clear()
            return 'Check H1/H2 and V rim'
        if p.get('pixel_status') not in ('MATCH','CHECK','HSV_ONLY'):
            self.window.clear()
            return 'Need one complete green block'
        self.window.append(dict(p,rim_y=view))
        if len(self.window)<BURST:
            return f'{len(self.window)}/{BURST}'
        if auto:
            heights=[q['rim_y'] for q in self.window]
            if max(heights)-min(heights)>2:
                return 'Hold still: V rim moving'
            view=statistics.median(heights)
        if sum(q['pixel_status']=='MATCH' for q in self.window)<4:
            return 'Check green detection'
        l,c,r,v=(statistics.median(q[k] for q in self.window) for k in ('L_u','C_u','R_u','bottom_y'))
        if (max(abs(q[k]-value) for q in self.window
                for k,value in (('L_u',l),('C_u',c),('R_u',r)))>6 or
                max(abs(q['bottom_y']-v) for q in self.window)>5):
            return 'Hold still'
        # Projected centreline: right_cm = 0.
        line=self.H[0]
        line=self.transform(view)@line[:2]+np.array([0,0,line[2]])
        centre=-(line[1]*v+line[2])/line[0]
        edge=reference or ('R' if r<centre else 'L' if l>centre else 'C')
        u={'L':l,'C':c,'R':r}[edge]
        xy=self.locate(u,v,view)
        if xy is None:
            return 'Outside calibration'
        x,y=xy
        self.result=dict(view=mode,edge=edge,edge_u=u,bottom_y=v,right_cm=float(x),forward_cm=float(y))
        if auto:
            self.result['rim_y']=view
        label=f'V {view:.1f}' if auto else f'View {view}'
        return f'{label} {edge} RIGHT {x:+.1f}  MAT FWD {y:.1f} cm'


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('source',nargs='?',help='three-row ZIP, directory or points.csv')
    calibrate(parser.parse_args().source)
