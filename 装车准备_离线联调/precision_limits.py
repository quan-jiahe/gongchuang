"""Offline: how many misses can merely lowering the threshold recover? No model changes."""
from accuracy import CLASSES,THRESH,ROOT,metrics,matches,iou
import json,collections
from pathlib import Path

def audit(where):
    data=[json.loads(l) for l in (where/'matched.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(data)==2560
    all_stats={}
    for cls,name in CLASSES.items():
        gt=0;scored=[];by_size=collections.defaultdict(collections.Counter)
        for row in data:
            n,matched=matches(row['gt'],row['pred'],cls)
            gt+=n;scored.extend(matched)
            truth=[q[1:] for q in row['gt'] if q[0]==cls]
            def size(box):
                side=min(box[2]-box[0],box[3]-box[1])
                return '<16px' if side<16 else '16-31px' if side<32 else '32-63px' if side<64 else '>=64px'
            for box in truth:by_size[size(box)]['gt']+=1
            for p in sorted((q for q in row['pred'] if q[0]==cls),key=lambda x:-x[1]):
                ovs=[iou(p[2:],t) for t in truth]
                if not ovs or max(ovs)<.5:continue
                item=truth.pop(ovs.index(max(ovs)))
                by_size[size(item)]['can_match_at_020']+=1
                if p[1]>=THRESH[cls]:by_size[size(item)]['tp']+=1
        base=metrics(gt,scored,THRESH[cls]);floor=metrics(gt,scored,.20)
        assert sum(s['gt'] for s in by_size.values())==gt
        assert sum(s['tp'] for s in by_size.values())==base['tp']
        extra=floor['tp']-base['tp'];errors=floor['fp']-base['fp']
        all_stats[name]=dict(base=base,floor=floor,extra_tp=extra,extra_fp=errors,by_shorter_side=by_size)
        print(name,'extra_tp',extra,'extra_fp',errors,'still_missing',floor['fn'],'size',dict(by_size))
    (where/'candidate_limits.json').write_text(json.dumps(all_stats,indent=2),encoding='utf8')
if __name__=='__main__':audit(ROOT/'pi05'/'compare_20261213_223224_196021')
