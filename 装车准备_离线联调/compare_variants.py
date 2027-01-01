"""Local math checks, no hardware access."""
import cv2,numpy as np
import wire
from variants import Lookup,SplitLookup,Fast
from compare_post import Mock
from pathlib import Path
import json,unittest.mock as mock,sys,time,statistics
from types import SimpleNamespace

def main():
    p=Path(__file__).resolve().parent;labels=['putong','hexin','shuangyuan','danger']
    s=Mock();v=[Fast(s,labels),Lookup(s,labels),SplitLookup(s,labels)]
    cv2.setNumThreads(1)
    rows=[json.loads(x) for x in (p/'reports'/'vision'/'list.jsonl').read_text(encoding='utf8').splitlines()]
    stats=[[] for _ in v]
    for n in np.linspace(0,2559,64,dtype=int):
        b=cv2.resize(cv2.imdecode(np.fromfile(p.parent/'板端与视觉'/'Dataset'/rows[n]['path'],np.uint8),cv2.IMREAD_COLOR),(640,480))
        xy=[]
        for j,d in enumerate(v):
            t=time.perf_counter();x=d.prep(b);stats[j].append((time.perf_counter()-t)*1000);xy.append(x)
        assert np.array_equal(xy[0],xy[1]) and np.array_equal(xy[0],xy[2])
    result=dict(n_test=64,local_ms=[statistics.median(q) for q in stats],exact_inputs=True)
    with mock.patch.dict(sys.modules,{'arm_yolo26n':SimpleNamespace(Yolo26nTensorSession=object)}):
        import paired_board,io,zipfile,contextlib
        arr=np.zeros((1,84,4725),np.float32);arr[0,:4,0]=[240,220,20,22];arr[0,7,0]=.91
        s.raw=arr
        f=p.parent/'板端与视觉'/'Dataset'/rows[0]['path']
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w') as z:
            z.writestr('set.json',json.dumps([dict(hash=rows[0]['hash'])]));z.writestr('i/0.jpg',f.read_bytes())
        # Test one synthetic batch by providing the raw data directly; strict 2560-frame gate is tested in --check-only.
        with zipfile.ZipFile(buf) as z:
            c=paired_board.Cached if hasattr(paired_board,'Cached') else paired_board.Paired
            source=c(s);im=cv2.resize(cv2.imdecode(np.frombuffer(z.read('i/0.jpg'),np.uint8),cv2.IMREAD_COLOR),(640,480))
            old=paired_board.ArmDetector(source,labels,480).detect(im)
            assert all(np.array_equal(q.prep(im),source.x) for q in v)
            assert all(paired_board.messages(im,old)==paired_board.messages(im,q.post(source.y)) for q in v)
    print(result)
if __name__=='__main__':main()
