"""Offline diagnostic: score low-confidence real boxes with strictly earlier confirmations.
No extrapolation, no ghost boxes, no modifications to detections or safety flags.
"""
import json,collections,re,itertools
from accuracy import ROOT,CLASSES,THRESH,iou
def stamp(path):
    m=re.search(r'(\d\d)-(\d\d)-(\d\d)-(\d\d\d)_\d+\.jpg$',path)
    if not m:raise ValueError('unknown clip timestamp')
    h,m,s,ms=map(int,m.groups())
    return 3600000*h+60000*m+s*1000+ms

def events(rows,cls):
    prior=collections.deque();out=[]
    for row in rows:
        t=stamp(row['path'])
        while prior and t-prior[0][0]>200:prior.popleft()
        truth=[v[1:] for v in row['gt'] if v[0]==cls]
        candidates=sorted((p for p in row['pred'] if p[0]==cls),key=lambda b:-b[1])
        low=[]
        for p in candidates:
            if p[1]<THRESH[cls]:
                hist=[(t-u,max((iou(p[2:],q[2:]) for q in boxes),default=0.)) for u,boxes in prior if u<t]
                low.append((p,hist));continue
            overlaps=[iou(p[2:],g) for g in truth]
            if overlaps and max(overlaps)>=.50:truth.pop(overlaps.index(max(overlaps)))
        if low:out.append((truth,low))
        prior.append((t,[p for p in candidates if p[1]>=THRESH[cls]]))
    return out

def measure(items,params):
    score,age,overlap,count=params
    tp=fp=0
    for truth,low in items:
        rest=truth[:]
        for p,hist in low:
            if p[1]<score or sum(dt<=age and v>=overlap for dt,v in hist)<count:continue
            ovs=[iou(p[2:],box) for box in rest]
            if ovs and max(ovs)>=.5:rest.pop(ovs.index(max(ovs)));tp+=1
            else:fp+=1
    return tp,fp

def run(where):
    clips=collections.defaultdict(list)
    for s in (where/'matched.jsonl').read_text(encoding='utf8').splitlines():
        r=json.loads(s);clips[r['clip']].append(r)
    stats={}
    for cls in (2,3,4):
        dev=[];hold=[];total=[]
        for rows in clips.values():
            rows.sort(key=lambda r:stamp(r['path']))
            dev.extend(events(rows[:int(.45*len(rows))],cls))
            hold.extend(events(rows[int(.55*len(rows))+1:],cls))
            total.extend(events(rows,cls))
        grid=itertools.product([.20,.23,.25,.27] if cls==2 else [.2,.28,.32,.36,.38],(80,120,200),(.25,.5,.65,.8),(1,2,3))
        best=max((tp,-age,cnt,overlap,score,(score,age,overlap,cnt)) for score,age,overlap,cnt in grid
                for tp,fp in [measure(dev,(score,age,overlap,cnt))] if not fp)
        param=best[-1]
        report=dict(params=param,dev=measure(dev,param),hold=measure(hold,param),all=measure(total,param))
        print(CLASSES[cls],report)
        stats[CLASSES[cls]]=report
    (where/'temporal_trial.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
if __name__=='__main__':run(ROOT/'pi05'/'compare_20261213_223224_196021')
