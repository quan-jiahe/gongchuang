"""Replay logged observations only, without opening a camera or a board."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import csv,json,zipfile,collections,itertools,io
z=zipfile.ZipFile(Path(__file__).with_name('pick-20261231-215100.zip'))
runs=sorted({p.split('/')[0] for p in z.namelist() if '-pick-' in p},reverse=True)
def get(run,f): return z.read(run+'/'+f).decode('utf-8-sig')
def rows(i,file='tuning.csv'):return list(csv.DictReader(io.StringIO(get(runs[i],file))))
def frames(i):return [json.loads(r) for p in z.namelist() if p.startswith(runs[i]+'/frames-') and p.endswith('.jsonl') for r in z.read(p).splitlines()]

ff=frames(0)
start=json.loads(get(runs[0],'run.json'))['start']
def at(t):
 return min(ff,key=lambda f:abs(f['packet']['stamp']-start-t))
def take(t):
 a=at(t)
 return z.read(runs[0]+'/frames/'+a['file'])

import cv2,numpy as np,pick_camera,pick_test
cv2.setNumThreads(1)
for a,b in [(24.15,57.7),(61,70.5),(71.6,71.74),(76.2,78.55)]:
 o=pick_camera.Observer()
 stats=collections.Counter()
 trial=pick_test.Trial(start+a,0,pick_test.DEFAULTS)
 trial.enter('FIND',start+a)
 decision=None
 for f in ff:
  p=f['packet']
  if not a<=p['stamp']-start<=b: continue
  im=cv2.imdecode(np.frombuffer(z.read(runs[0]+'/frames/'+f['file']),np.uint8),1)
  v=o.observe(p['mode'],im,p['boxes'],p['stamp'],p['stamp']+.04)
  if not decision and a<71:
   cmd=trial.step(p['stamp']+.04,0,v,{},None)
   if cmd!=('stop',) or trial.state!='FIND':
    decision=trial.state,trial.note,cmd,round(p['stamp']+.04-start,3)
  stats[(v.get('layout') or v.get('veto') or ('FLANK' if v.get('inspect') else 'SINGLE'),round(v.get('dx',0)/10)*10)]+=1
 print(a,b,stats.most_common(7),decision)
q=pick_test.Trial(start+18.53,0,pick_test.DEFAULTS)
q.enter('OPEN',start+71.77)
q.enter('TAKE',start+76.19)
data={r['packet']['frame_id']:r['packet'] for r in ff}
cmds=[]
for row in rows(0,'telemetry.csv'):
 if row['state']!='TAKE':continue
 t=float(row['stamp'])
 packet=data[row['frame_id']]
 cmd=q.step(t,float(row['yaw_deg']),packet,{},lambda *_:False)
 cmds.append((cmd,q.note,round(t-start,2),q.result))
for k,g in itertools.groupby(cmds,key=lambda a:(a[0][0],a[1])):
 g=list(g);print(k,len(g),g[0][2],g[-1][2],g[-1][-1])
print('remaining',q.deadline-t)
