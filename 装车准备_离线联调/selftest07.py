"""Entirely synthetic engine + mock camera regression. Does not use SSH or access any device."""
import contextlib,io,json,sys,time,zipfile
from unittest import mock
from types import SimpleNamespace
import numpy as np,cv2
import wire
from compare_post import Mock
from resume07 import payload,aggregate
def main():
    cv2.setNumThreads(1)
    with mock.patch.dict(sys.modules,{'arm_yolo26n':SimpleNamespace(Yolo26nTensorSession=object)}):
        import probe07 as b,pi_bench as p,torch
        torch.set_num_threads(1)
        class Camera:
            def __init__(self,*a):self.mode=[640,480,120,1,'MJPG']
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def get(self,n):
                s=time.perf_counter()
                return n+1,s,s,np.zeros((480,640,3),np.uint8)
        s=Mock();s.raw=np.zeros((1,84,4725),np.float32)
        variants=b.variants(s);base=variants.pop('base');rng=np.random.default_rng(947)
        im=np.zeros((480,640,3),np.uint8)
        for i in range(160):
            s.raw.fill(0)
            for j in range(i%21):
                x,y=rng.uniform([10,65],[465,410])
                w,h=rng.uniform(10,75,2);k=int(rng.integers(0,6))
                coords=[x,y,w,h];score=rng.uniform(.185,.99)
                s.raw[0,:4,j]=coords;s.raw[0,4+k,j]=score
                s.raw[0,:4,j+80]=np.array(coords)+rng.uniform(-2,2,4)
                s.raw[0,4+k,j+80]=score if i%3==0 else rng.uniform(.2,.5)
            left=base.detect(im)
            for name,det in variants.items():
                right=det.post(s.raw)
                assert left==right,(i,name,left,right)
        assert variants['guard_lut'].tie_frames>0
        print('160 synthetic cases x 3 new decoders, incl ties: exact')
        rows,stream=payload()
        s.raw.fill(0)
        s.raw[0,:4,7]=[240,220,20,22];s.raw[0,7,7]=.9
        s.raw[0,:4,8]=[241,220,20,22];s.raw[0,7,8]=.9
        log=io.StringIO()
        with mock.patch.multiple(b,preflight=lambda:None,usb=lambda:None,
            guard=lambda:(40.,'0x0'),Capture=Camera,time=SimpleNamespace(sleep=lambda _:None),
            Yolo26nTensorSession=lambda **kw:contextlib.nullcontext(s)),mock.patch.object(p,'guard',lambda:(40.,'0x0')),zipfile.ZipFile(stream) as z,contextlib.redirect_stdout(log):
            b.main(z)
        value=log.getvalue()
        assert value.count('"tag"')==12 and 'DONE |' in value
        raw=mock.MagicMock();raw.read_text.return_value=value
        with contextlib.redirect_stdout(io.StringIO()):
            assert aggregate(raw,rows,mock.MagicMock(),0)
            assert not aggregate(raw,rows,mock.MagicMock(),1)
        print('Synthetic speed rows: 12/12. Failure codes rejected.')
if __name__=='__main__':main()