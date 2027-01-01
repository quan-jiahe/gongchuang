"""Two offline black-candidate trials. No production changes, no rule relaxation.
Only empty-scoop SEARCH is eligible in any future integration. Never modify the sensor
detections used for danger, in-box verification or first-trip restrictions.
"""
import collections, json, math
from accuracy import ROOT,iou
def prepare(path):
    by=collections.defaultdict(list)
    for s in path.read_text(encoding='utf8').splitlines():
        f=json.loads(s)
        by[f['clip']].append(f)
    groups=collections.defaultdict(list)
    for clip,v in by.items():
        hist=[]
        v.sort(key=lambda f:f['path'].rsplit('/',1)[1])
        prev_seg=None
        for i,f in enumerate(v):
            n=int(f['path'].rsplit('_',1)[-1].split('.')[0])
            seg='dev' if i/len(v)<.45 else 'hold' if i/len(v)>=.55 else 'gap'
            if seg!=prev_seg:hist=[]
            prev_seg=seg
            truth=[g[1:] for g in f['gt'] if g[0]==2]
            rows=[]
            for cls,p,*b in sorted(f['pred'],key=lambda q:-q[1]):
                if cls!=2:continue
                size=math.sqrt(max(0,(b[2]-b[0])*(b[3]-b[1])))
                prior=max((pr for t,h,pr in hist if 0<n-t<=4 and iou(b,h)>=.50),default=0.)
                rows.append((p,b,size,prior))
            hist=[r for r in hist if 0<n-r[0]<=4]+[(n,b,p) for p,b,_,_ in rows]
            if truth or rows:groups[seg].append((truth,rows))
    groups['all']=groups['dev']+groups['gap']+groups['hold']
    return groups
def measure(rows,rule):
    tp=fp=fn=0
    for gt,pred in rows:
        g=gt.copy()
        for p,b,size,prev in pred:
            if p<rule(size,prev):continue
            score=[iou(b,x) for x in g]
            if score and max(score)>=.50:tp+=1;g.pop(score.index(max(score)))
            else:fp+=1
        fn+=len(g)
    return dict(tp=tp,fp=fp,fn=fn)
def trial(source,output):
    r=prepare(source)
    reference={seg:measure(rows,lambda s,p:.28) for seg,rows in r.items()}
    out=dict(reference=reference)
    for kind,bounds in [('size_px',[16,24,32]),('prior_iou50',[.23,.28,.40])]:
        candidates=[]
        for k in bounds:
            for a in (.20,.23,.25,.28,.30,.32,.35,.4):
                for b in (.20,.23,.25,.28,.30,.32,.35,.4):
                    if kind=='size_px':
                        def rule(size,prev,k=k,a=a,b=b):return a if size<k else b
                    else:
                        def rule(size,prev,k=k,a=a,b=b):return a if prev<k else b
                    trial=measure(r['dev'],rule)
                    if trial['tp']>=reference['dev']['tp'] and trial['fp']<=reference['dev']['fp']:
                        candidates.append((trial['tp'],-trial['fp'],-abs(a-.28)-abs(b-.28),k,a,b,rule))
        _,_,_,k,a,b,rule=max(candidates,key=lambda c:c[:6])
        out[kind]=dict(split=k,below=a,above=b,metrics={seg:measure(rows,rule) for seg,rows in r.items()})
    output.write_text(json.dumps(out,indent=2),encoding='utf8')
    print(json.dumps(out))
if __name__=='__main__':trial(ROOT/'ncnn.jsonl',ROOT/'adaptive.json')
