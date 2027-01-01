from pathlib import Path
import json,zipfile
import cv2,numpy as np
import pick_camera
cv2.setNumThreads(1)
for path,single,groups in [('B3-gate-20261231-215244-247925.zip',4,[6]),('B3-gate-20270101-130011-846306.zip',10,[1,2,3,4,5,6,7,8,12])]:
 with zipfile.ZipFile(Path('../..')/path) as z:
  total=bad=good=dupes=both=0
  for i,take in enumerate(json.loads(z.read('session.json'))['takes'],1):
   o=pick_camera.Observer()
   key=take['name']+'/'
   for f in json.loads(z.read(key+'take.json'))['frames']:
    im=cv2.imdecode(np.frombuffer(z.read(key+f['file']),np.uint8),1)
    stamp=f['read_ns']/1e9
    v=o.observe('NEAR',im,f['boxes'],stamp,stamp+f['inference_ms']/1000)
    total+=1
    both+=i in groups
    dupes+='duplicate_green' in v
    good+=bool(i==single and v.get('ready'))
    bad+=bool(i!=single and v.get('ready'))
  print(path,total,'two green samples',both,'dedup',dupes,'ready expected single',good,'unexpected ready',bad)
  assert bad==0 and good>0