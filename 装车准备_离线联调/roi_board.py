"""Score box-local HSV/contour candidates against GT; never modify model, labels or services."""
from accuracy import *
from roi_check import features,confirm
import cv2,numpy as np
def run(where):
    cv2.setNumThreads(1)
    frames=[json.loads(x) for x in (where/'matched.jsonl').read_text(encoding='utf8').splitlines()]
    seq=collections.defaultdict(list)
    for a in frames:seq[a['clip']].append(a['path'])
    for vals in seq.values():vals.sort(key=lambda p:p.rsplit('/',1)[-1])
    extra=[];badges=collections.defaultdict(list);tested=0
    for frame in frames:
        clip=seq[frame['clip']];rel=clip.index(frame['path'])/len(clip)
        segment='dev' if rel<.45 else 'hold' if rel>=.55 else 'gap'
        pending=[];truths={}
        for cls in (2,3,4):
            target=[q[1:] for q in frame['gt'] if q[0]==cls]
            for p in sorted((v for v in frame['pred'] if v[0]==cls),key=lambda u:-u[1]):
                if p[1]<THRESH[cls]:pending.append(p);continue
                scores=[iou(p[2:],t) for t in target]
                if scores and max(scores)>=.5:target.pop(scores.index(max(scores)))
            truths[cls]=target
        # Never reread images with no low-score proposals. The caller would already have the camera frame.
        if not pending:extra.append(0.);continue
        image=cv2.resize(cv2.imdecode(np.fromfile(DATA/frame['path'],np.uint8),cv2.IMREAD_COLOR),(640,480))
        times=[]
        for _ in range(3):
            t=time.perf_counter_ns();v=[features(image,p[0],p[2:]) for p in pending]
            times.append((time.perf_counter_ns()-t)*1e-6)
        extra.append(statistics.median(times));tested+=1
        for cls in (2,3,4):
            cand=[(p[1],features_one,p[2:]) for p,features_one in zip(pending,v) if p[0]==cls]
            if cand:badges[cls].append((segment,truths[cls],cand))
    out={'frames':len(frames),'frames_with_low_boxes':tested,'pc_overhead_ms':dict(median=float(np.median(extra)),p95=float(np.percentile(extra,95)),p95_active=float(np.percentile([v for v in extra if v],95)))}
    for k,rows in badges.items():
        def apply(rule,seg):
            tp=fp=0
            for split,truth,cand in rows:
                if seg!='all' and split!=seg:continue
                available=truth[:]
                for score,fts,box in cand:
                    if not confirm(score,fts,rule):continue
                    sc=[iou(box,v) for v in available]
                    if sc and max(sc)>=.50:tp+=1;available.pop(sc.index(max(sc)))
                    else:fp+=1
            return dict(add_tp=tp,add_fp=fp)
        low=(.20,.23,.25,.27) if k==2 else (.20,.28,.32,.36,.38)
        options=list(itertools.product(low,(.12,.25,.4,.60),(.10,.25,.40),(.0,.25,.50)))
        best=max(((x['add_tp']-4*x['add_fp'], -x['add_fp'],rule) for rule in options for x in (apply(rule,'dev'),)))
        out[CLASSES[k]]=dict(thresholds=best[2],**{s:apply(best[2],s) for s in ('dev','hold','all')})
    print(json.dumps(out))
    (where/'board_roi_trial.json').write_text(json.dumps(out,indent=2),encoding='utf8')
if __name__=='__main__':
    where=max((p for p in (ROOT/'pi05').glob('compare_*') if (p/'matched.jsonl').exists()),key=lambda p:p.stat().st_mtime_ns)
    run(where)
