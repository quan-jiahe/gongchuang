"""Static equivalence checks of postprocessing on synthetic raw outputs / real held-out images.
Does NOT claim to measure Pi throughput or Pi model accuracy.
"""
from pathlib import Path
import json,sys,os
import cv2,numpy as np
from wire import *
from rescue_perception import ArmDetector,assess
from fast_obs import Fast
P=Path(__file__).resolve().parent
class Mock:
    input_shape=(1,3,480,480)
    class_names=['bluequ','redqu','hexin','putong','shuangyuan','danger']+['unused_%02d'%j for j in range(6,80)]
    def execute(self,x):
        self.observed=x.copy()
        return self.raw.copy()
def main():
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)
    rng=np.random.default_rng(947)
    labels=['putong','hexin','shuangyuan','danger']
    s=Mock();det=ArmDetector(s,labels,480);fast=Fast(s,labels)
    rows=[json.loads(x) for x in (P/'reports'/'vision'/'list.jsonl').read_text(encoding='utf8').splitlines()]
    delta=0.;tensors=0;counts=0;packets=0;differ=0
    for n,i in enumerate(np.linspace(0,len(rows)-1,64,dtype=int)):
        im=cv2.resize(cv2.imdecode(np.fromfile(P.parent/'板端与视觉'/'Dataset'/rows[i]['path'],dtype=np.uint8),cv2.IMREAD_COLOR),(640,480))
        s.raw=np.zeros((1,84,4725),dtype=np.float32)
        for j in range(n%21):
            x,y=rng.uniform([10,65],[465,410])
            w,h=rng.uniform(10,75,2);k=int(rng.integers(0,6))
            a=[x,y,w,h]
            s.raw[0,:4,j]=a;s.raw[0,4+k,j]=rng.uniform(.185,.99)
            s.raw[0,:4,j+80]=np.array(a)+rng.uniform(-2,2,4);s.raw[0,4+k,j+80]=rng.uniform(.2,.5)
        left=det.detect(im);lt=s.observed.copy()
        right=fast.detect(im);rt=s.observed.copy()
        if not np.array_equal(lt,rt):raise AssertionError(('input mismatch',n,np.max(np.abs(lt-rt))))
        tensors+=1
        if len(left)!=len(right):raise AssertionError(('count',left,right))
        for a,b in zip(left,right):
            if a.block!=b.block:raise AssertionError(('class',a,b))
            delta=max(delta,max(abs(getattr(a,k)-getattr(b,k)) for k in ('x1','y1','x2','y2','confidence')))
            counts+=1
        for m in Mode:
            for team in Team:
                cmd=Command(m,team)
                a,b=[encode_report(m,assess(im,q,cmd,m==Mode.FIRST_GREEN,black_target_confidence=.28)) for q in (left,right)]
                packets+=1;differ+=a!=b
    data=dict(synthetic=True,input_frames=tensors,boxes=counts,max_pixel_difference=delta,packets=packets,unequal=differ)
    print(data)
    (P/'reports'/'vision'/'post_compare.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    assert delta<.001 and differ==0
if __name__=='__main__':main()
