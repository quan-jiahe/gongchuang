"""Summarize verified A/B metrics; reads only one explicit local log. No board access."""
from pathlib import Path
from collections import defaultdict
import json,statistics,datetime,math,sys
BASE=Path(__file__).resolve().parent/'reports'/'vision'/'pi05'
def parse(lines):
    cases=defaultdict(list);phase=None;done=False;cv=None
    for line in lines:
        if line.startswith('=== '):phase=line.strip('= ');continue
        if line.startswith('DONE |'):done=True
        if not line.startswith('{'):continue
        obj=json.loads(line)
        if 'env' in obj:cv=obj['env']['cv_threads'];continue
        if 'tag' not in obj:continue
        if len(obj['flags'])!=2 or any(int(x,16)&15 for x in obj['flags']):raise ValueError('throttle or power flags')
        if not all(isinstance(t,(int,float)) and 0<t<78 for t in obj['temp']):raise ValueError('temperature unverified')
        if obj['mode'][:2]!=[640,480]:raise ValueError('camera size changed')
        key=(phase,tuple(obj['mode']),cv,obj['tag'])
        cases[key].append(obj)
    return cases,done
def summary(cases):
    for (phase,mode,cv,name),rr in cases.items():
        med=statistics.median
        def metric(k,p=None):
            return round(med([r[k] if p is None else r[k][p] for r in rr]),3)
        yield dict(round=phase,mode=mode,cv_threads=cv,tag=name,n=len(rr),fps=metric('fps'),
            fps_range=[min(x['fps'] for x in rr),max(x['fps'] for x in rr)],
            read_begin_to_report_ms=[metric('read_begin_to_report_ms',k) for k in (0,1)],
            read_end_to_report_ms=[metric('received_to_report_ms',k) for k in (0,1)],
            inference_ms=[metric('infer_only_ms',k) for k in (0,1)],
            min_rolling_fps=min(x['min_rolling_1s'] or 0 for x in rr),maximum_temp=max(max(x['temp']) for x in rr),
            skip=sum(r['skipped'] for r in rr),samples=sum(r['frames'] for r in rr))
def main():
    name=sys.argv[1] if len(sys.argv)>1 else ''
    if not (name and Path(name).name==name and name.startswith('run_') and name.endswith('.log')):raise ValueError('supply run_*.log basename')
    f=BASE/name;cases,done=parse(f.read_text(encoding='utf8').splitlines())
    data=dict(completed=done,valid_rounds=list(summary(cases)))
    text=json.dumps(data,ensure_ascii=False,indent=2)
    print(text)
    if done:
        target=f.with_suffix('.summary.json')
        if not target.exists():target.write_text(text,encoding='utf8')
if __name__=='__main__':main()
