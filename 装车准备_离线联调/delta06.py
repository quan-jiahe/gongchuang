"""Rebuild and audit board reports offline. No serial hardware, no writes outside the 06 report folder."""
import json,collections
from dataclasses import asdict
import cv2,numpy as np
import wire
from wire import Command,Team,Mode,encode_report
from rescue_perception import Detection,Block,assess
from heldout import DATA
from pi_summary import latest

def ds(rows):
    return [Detection({2:Block.BLACK,3:Block.GREEN,4:Block.ORANGE,5:Block.DANGER}[int(c)],*v) for c,*v in rows]

def main(where):
    cv2.setNumThreads(1)
    verification=json.loads((where/'compare.json').read_text(encoding='utf8'))['verification']
    result=collections.Counter();samples=[];retry=[];reorders=[]; maxshift=0.;changed=[]
    for n,line in enumerate((where/'matched.jsonl').read_text(encoding='utf8').splitlines()):
        row=json.loads(line);p=row['pred'];q=row['trial']
        f=[[a,b,*[float(np.float32(k)) for k in coords]] for a,b,*coords in q]
        result['boxes']+=len(p)
        if sorted(p)!=sorted(f):
            result['changed_sets_after_rounding']+=1;changed.append(n)
            result['same_class_score_after_pairing']+=int([r[:2] for r in sorted(p)]==[r[:2] for r in sorted(f)])
        if p!=f:
            result['not_order_identical_after_rounding']+=1
            if sorted(p)==sorted(f):
                reorders.append(dict(i=n,base=p,trial=f))
                result['equal_scores_swaps']+=int([r[1] for r in p]==[r[1] for r in f])
                result['class_order_only']+=int([r[0] for r in p]!=[r[0] for r in f])
        if p:
            maxshift=max(maxshift,float(np.abs(np.array(sorted(p))[:,2:]-np.array(sorted(q))[:,2:]).max()))
        im=cv2.resize(cv2.imdecode(np.fromfile(DATA/row['path'],np.uint8),cv2.IMREAD_COLOR),(640,480))
        pred=[ds(v) for v in (p,q,f)]
        for m in Mode:
            for t in Team:
                result['n']+=1
                reports=[assess(im,v,Command(m,t),m==Mode.FIRST_GREEN,black_target_confidence=.28) for v in pred]
                a,b,c=[encode_report(m,r) for r in reports]
                if a!=c:retry.append(dict(i=n,m=int(m),t=int(t)))
                if a==b:continue
                old,new=reports[:2]
                changed_fields=[key for key in asdict(old) if getattr(old,key)!=getattr(new,key)]
                result['diff']+=1;result['mode'+str(int(m))]+=1;result[' & '.join(changed_fields)]+=1
                result['abs_x_difference_'+str(abs(old.x_error-new.x_error))]+=1
                result['over_45_crossed']+=int((abs(old.x_error)>45)!=(abs(new.x_error)>45))
                result['sign_changed']+=int(np.sign(old.x_error)!=np.sign(new.x_error))
                result['target_changed']+=int(old.target!=new.target)
                result['in_box_changed']+=int(old.in_box!=new.in_box)
                result['danger_changed']+=int(old.danger!=new.danger)
                result['y_changed']+=int(old.y_pos!=new.y_pos)
                samples.append(dict(i=n,m=int(m),team=int(t),a=asdict(old),b=asdict(new)))
    assert verification['total_reports']==result['n'] and verification['unequal_reports']==result['diff'],result
    result['differing_frames']=len({q['i'] for q in samples})
    result['remaining_with_float32']=len(retry)
    result['max_delta_after_pairing']=maxshift
    print(dict(result));print('examples',samples[:1],flush=True)
    (where/'06_wire_audit.json').write_text(json.dumps(dict(result=result,rows=samples,remaining=retry,swaps=reorders,changed=changed),indent=2),encoding='utf8')
if __name__=='__main__':main(latest())
