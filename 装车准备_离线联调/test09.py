"""Offline contract test. Mock raw tensors, never opens SSH, USB or UART."""
import wire,sys,contextlib,time,io,json,zipfile,types,numpy as np,cv2,torch
from unittest import mock
from pathlib import Path
from compare_post import Mock
from heldout import HERE
from compare09 import payload
from summary09 import aggregate

def main():
    torch.set_num_threads(1);cv2.setNumThreads(1)
    sys.modules['arm_yolo26n']=types.SimpleNamespace(Yolo26nTensorSession=object)
    import board09 as b,pi_bench as bench
    from exact07 import GuardedSplit
    from split320 import GuardedSplit as V320
    class Camera:
        def __init__(self,*a):self.mode=[640,480,120,1,'MJPG']
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def get(self,n):
            s=time.perf_counter();return n+1,s,s,np.zeros((480,640,3),np.uint8)
    def fake(size):
        s=Mock();s.input_shape=(1,3,size,size);s.class_names=Mock.class_names
        s.raw=np.zeros((1,84,2100 if size==320 else 4725),np.float32)
        s.raw[0,:4,0]=[144,120,11,14];s.raw[0,7,0]=.87
        return s
    def engine(runtime,model):return contextlib.nullcontext(fake(int(str(model))))
    app=types.SimpleNamespace(_b3_guard07=lambda s,a:GuardedSplit(s,b.LABELS))
    rng=np.random.default_rng(391)
    for size in (320,480):
        s=fake(size);ref=b.ArmDetector(s,b.LABELS,size);det=b.detector(size,s,{320:320,480:480},app)
        for n in range(40):
            im=rng.integers(0,256,(480,640,3),np.uint8)
            s.raw.fill(0)
            for k in range(n%16):
                x,y=rng.uniform([10,45],[size-10,size-45]);w,h=rng.uniform(10,75,2)
                s.raw[0,:4,k]=[x,y,w,h];s.raw[0,4+int(rng.integers(0,6)),k]=.8 if n%2 else rng.uniform(.19,.96)
            base=ref.detect(im);assert np.array_equal(s.observed,det.prep(im))
            assert det.post(s.raw)==base
        print('synthetic input & output exact',size,flush=True)
    rows,buf=payload()
    guard=lambda:(45.,'0x0')
    logs=io.StringIO()
    original=b.accuracy
    def check(size,engine,models,z,samples,app):
        original(size,engine,models,z,samples[:5],app)
    with zipfile.ZipFile(buf) as z,mock.patch.multiple(b,accuracy=check,capture_available=lambda:True,Capture=Camera,
            guard=guard,Yolo26nTensorSession=engine,time=types.SimpleNamespace(sleep=lambda _:None)),mock.patch.object(bench,'guard',guard),contextlib.redirect_stdout(logs):
        b.execute(z,{320:320,480:480},app)
    lines=logs.getvalue().splitlines()
    assert len([s for s in lines if '"tag"' in s])==6
    print('checked both models, mock image verification, 6 speed groups',flush=True)
    stored=[json.loads(s) for s in (HERE/'reports/vision/pi05/compare_20261213_224343_395322/matched.jsonl').read_text(encoding='utf8').splitlines()]
    old=[json.loads(s) for s in (HERE/'reports/vision/09_pc_historical.jsonl').read_text(encoding='utf8').splitlines()]
    raw=mock.MagicMock();dst=mock.MagicMock()
    buf=[json.dumps(dict(weights=dict(identical_weight_slots=208)))]
    for size,group in ((320,old),(480,stored)):
        buf.extend(json.dumps(dict(sample=i,size=size,p=x['pred'],danger=False)) for i,x in enumerate(group))
    buf.extend(line for line in lines if not line.startswith('{"sample"'));buf.append('DONE | synthesized')
    raw.read_text.return_value='\n'.join(buf)
    out=io.StringIO()
    with contextlib.redirect_stdout(out):ok=aggregate(raw,rows,dst,0)
    assert ok and '765/161/776' in out.getvalue() and '558/108/983' in out.getvalue()
    print('summary verified against old PC and previous 480 records; no new board measurements')
if __name__=='__main__':main()