"""Read-only 140117 pickup replay. Stop on the first proposed gate command."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import csv,json,zipfile,collections,itertools,io
z=zipfile.ZipFile(Path(__file__).with_name('pick-20261231-220316.zip'))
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

import cv2, numpy as np
import pick_camera,pick_test
cv2.setNumThreads(1)
obs=pick_camera.Observer()
rebuilt={}
stats=collections.Counter()
for f in ff:
 p=f['packet']
 if p['mode']!='NEAR': continue
 raw=z.read(runs[0]+'/frames/'+f['file'])
 im=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
 v=obs.observe('NEAR',im,p['boxes'],p['stamp'],p['stamp']+.04)
 rebuilt[p['frame_id']]=v
 stats[p.get('reason'),v.get('reason'),bool(v.get('locked')),'duplicate_green' in v]+=1
print(stats)
print('ready',sum(v.get('ready',False) for v in rebuilt.values()))
for t in [31.3,32,47,59]:
 print(t,rebuilt[at(t)['packet']['frame_id']])
q=pick_test.Trial(start+18.45,0,json.loads(get('current','pick-settings.json')))
q.enter('OPEN',start+25.25)
q.enter('TAKE',start+29.69)
last=None
for r in rows(0,'telemetry.csv'):
 if r['state']!='TAKE' or r['frame_id'] not in rebuilt:continue
 now=float(r['stamp'])
 f=rebuilt[r['frame_id']]
 imu=dict(gyro_stamp=now,gyro_xyz=[float(r['g'+s+'_dps']) for s in 'xyz'],
          accel_stamp=float(r['accel_stamp']),accel_xyz=[float(r['a'+s+'_g']) for s in 'xyz'])
 cmd=q.step(now,float(r['yaw_deg']),f,imu,lambda *_:False)
 key=(q.state,q.note,cmd)
 if key!=last:
  print(round(now-start,3),key,f.get('reason'))
  last=key
 if cmd==('servo','gate',120):break
else:raise AssertionError('No CLOSE intent')
