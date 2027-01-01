"""Audit the exported 180-second Demo 06 batch. No simulator required."""
import json
import math
from pathlib import Path
from collections import Counter

root=Path(__file__).resolve().parent
cases=json.loads((root/'match06.json').read_text(encoding='utf8'))
page=(root/'match06.html').read_text(encoding='utf8')
groups,_=json.JSONDecoder().raw_decode(page.split('const data=',1)[1])
assert len(cases)==len(groups)==2
for idx,group in enumerate(groups):
    assert cases[idx]==[r for r,_ in group]
    assert len(group)==8
    assert {(r['team'],r['spawn']) for r,_ in group}=={(t,i) for t in ('red','blue') for i in range(1,5)}
    for k,(r,frames) in enumerate(group):
        assert r['baseline']==bool(idx)
        assert all(r[key]==cases[0][k][key] for key in ('seed','team','spawn'))
        assert r['rival_travel']>.05 and r['bump_steps']>0
        assert frames[0][0]==0 and frames[-1][0]==r['elapsed']
        assert frames[-1][9:11]==[r['score'],r['other']]
        assert all(len(f[11])==20 and len(f)==12 for f in frames)
        assert all(b[0]>a[0] for a,b in zip(frames,frames[1:]))
        assert math.isclose(r['elapsed'],sum(r['states'].values())*.05)
        assert r['reason'] not in ('','limit')
        if r['reason']=='time':assert r['elapsed']==180
        assert all(f[8] not in range(12,16) for f in frames)
        if idx:assert frames[0][1:7]==groups[0][k][1][0][1:7]
    print('baseline' if idx else 'demo06',Counter(r['reason'] for r,_ in group))
print('B3_MATCH06_REPORT_OK')
