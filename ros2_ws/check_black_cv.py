"""Offline only. Use historical ARM detections, original JPEGs and separate training videos."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
from collections import Counter,defaultdict

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'装车准备_离线联调'))
from accuracy import DATA,ROOT,iou,THRESH,CLASSES
from summary09 import identify,band
from black_cv import BlackCV,features,proposals

OUT=HERE/'records'/'black_cv'
BASE=ROOT/'pi05/compare_20261213_224343_395322/matched.jsonl'


def dataset():
    records=[json.loads(r) for r in BASE.read_text(encoding='utf8').splitlines()]
    meta=[json.loads(r) for r in (ROOT/'list.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(meta)==len(records)==2560
    for row,m in zip(records,meta):
        assert row['path']==m['path'] and row['gt']==m['gt']
        row['hash']=m['hash']
    return records


def load(row):
    raw=(DATA/row['path']).read_bytes()
    if 'hash' in row and hashlib.sha256(raw).hexdigest()!=row['hash']:
        raise ValueError('Image changed: '+row['path'])
    return cv2.resize(cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR),(640,480))


def extract(row):
    img=load(row)
    gt=[]
    path=(DATA/row['path'].replace('images/','labels/')).with_suffix('.txt')
    for s in path.read_text(encoding='utf-8-sig').splitlines():
        k,x,y,w,h=map(float,s.split())
        if k==2:
            gt.append([(x-w/2)*640,(y-h/2)*480,(x+w/2)*640,(y+h/2)*480])
    boxes=proposals(img)
    labels=[max((iou(b,t) for t in gt),default=0) for b in boxes]
    return features(img,boxes),np.array(labels)


def prepare(records):
    train=[dict(path=Path(name).as_posix()) for name in
           (DATA/'b3_train.txt').read_text(encoding='utf-8-sig').splitlines()[::3]]
    assert not {Path(r['path']).stem.split('_Pro_')[0] for r in train} & {r['clip'] for r in records}
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(6) as pool:
        x,y=[np.concatenate(v) for v in zip(*pool.map(extract,train))]
    keep=(y<.32)|(y>=.54)
    return x[keep],(y[keep]>=.54).astype(np.float32)


def fit(records):
    import torch
    from torch import nn
    torch.manual_seed(50)
    torch.set_num_threads(3)
    x,y=map(torch.from_numpy,prepare(records))
    model=nn.Sequential(nn.Linear(144,32),nn.ReLU(),nn.Linear(32,12),nn.ReLU(),nn.Linear(12,1))
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    for epoch in range(18):
        for batch in torch.randperm(len(x)).split(512):
            xb=x[batch,:144]
            if torch.rand(1).item()<.5:
                xb=xb.reshape(-1,12,12).flip(2).flatten(1)
            xb=xb*(.6+.6*torch.rand(len(xb),1))+.09*torch.randn_like(xb)
            logits=model(xb).flatten()
            loss=nn.functional.binary_cross_entropy_with_logits(logits,y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    arrays={k:v.detach().numpy().T.astype('<f4') for k,v in model.named_parameters()}
    np.savez(HERE/'black_cv_weights.npz',**arrays)
    print('Fitted candidates:',len(x),'positives:',int(y.sum()))


def frame_boxes(r):
    strong,weak=[],[]
    for k,c,*b in r['pred']:
        if k not in CLASSES:
            continue
        box=dict(kind=CLASSES[k],confidence=c,xyxy=b)
        if c>=THRESH[k]:
            strong.append(box)
        elif k==2 and c>=.20:
            weak.append(box)
    return strong,weak


def evaluate(records,v2=False):
    if v2:
        from black_search import BlackSearch
        detector=BlackSearch()
        folder=OUT.with_name('black_cv_v2')
        weights=HERE/'black_cv_v2.npz'
    else:
        detector=BlackCV()
        folder=OUT
        weights=HERE/'black_cv_weights.npz'
    cv2.setNumThreads(1)
    folder.mkdir(exist_ok=True,parents=True)
    by_clip=defaultdict(list)
    for i,r in enumerate(records):
        by_clip[r['clip']].append(i)
    split={}
    for ids in by_clip.values():
        for j,i in enumerate(sorted(ids,key=lambda i:Path(records[i]['path']).name)):
            split[i]='dev' if j/len(ids)<.45 else 'hold' if j/len(ids)>=.55 else 'gap'
    stats=defaultdict(lambda:defaultdict(Counter))
    times=[]
    with (folder/'supplements.jsonl').open('w',encoding='utf8') as out:
        for i,r in enumerate(records):
            strong,weak=frame_boxes(r)
            image=load(r)
            start=time.perf_counter()
            extras=detector.detect(image,strong,weak)
            times.append(1000*(time.perf_counter()-start))
            base=[b['xyxy'] for b in sorted(strong,key=lambda b:-b['confidence']) if b['kind']=='black']
            low=[b['xyxy'] for b in sorted(weak,key=lambda b:-b['confidence'])]
            if extras:
                out.write(json.dumps(dict(path=r['path'],split=split[i],extra=extras))+'\n')
            for name,seq in [('yolo28',base),('yolo20',base+low),
                             ('hybrid',base+[b['xyxy'] for b in extras])]:
                # Preserve YOLO's order; supplementary scores are not YOLO confidences.
                gt={j:t for j,t in enumerate(r['gt']) if t[0]==2}
                n=len(gt)
                counts=Counter(frames=1,gt=n,tp=0,fp=0)
                for j,b in enumerate(seq):
                    best=max(gt,key=lambda k:iou(gt[k][1:],b),default=None)
                    ok=best is not None and iou(gt[best][1:],b)>=.5
                    key='tp' if ok else 'fp'
                    counts[key]+=1
                    if ok:
                        counts['hit_'+band(gt.pop(best))]+=1
                    if name=='hybrid' and j>=len(base):
                        counts[extras[j-len(base)]['source']+'_'+key]+=1
                if name=='yolo28':
                    hit,fp=identify(r['gt'],r['pred'],2)
                    assert len(hit)==counts['tp'] and fp==counts['fp']
                for part in ('all',split[i],r['clip']):
                    stats[part][name].update(counts)
    for part,methods in stats.items():
        for name,v in methods.items():
            v['recall']=round(100*v['tp']/max(1,v['gt']),2)
            v['precision']=round(100*v['tp']/max(1,v['tp']+v['fp']),2)
            if part in ('all','dev','hold'):
                print(part,name,dict(v))
    report=dict(metrics=stats,weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    if v2:
        report['training']='b3_train subset and dev. Only hold is used for comparison. Same clips, not blind.'
    if times:
        report['windows_cv_ms_p50_p95']=np.percentile(times,[50,95]).tolist()
        print('Windows CV ms P50 P95',report['windows_cv_ms_p50_p95'])
    (folder/'results.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    options=parser.add_mutually_exclusive_group()
    options.add_argument('--train',action='store_true')
    options.add_argument('--v2',action='store_true')
    args=parser.parse_args()
    records=dataset()
    if args.train:
        fit(records)
    evaluate(records,args.v2)
