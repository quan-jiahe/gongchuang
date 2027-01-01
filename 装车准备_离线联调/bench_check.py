"""Offline A/B control-flow and bundle validation. NO hardware throughput is inferred."""
from pathlib import Path
from types import SimpleNamespace
import sys,unittest.mock as mock,zipfile,contextlib,io,json
import wire
import numpy as np
ROOT=Path(__file__).resolve().parent
fake=SimpleNamespace(Yolo26nTensorSession=object)
with mock.patch.dict(sys.modules,{'arm_yolo26n':fake}):
    import pi_bench as pb
    import arm_validate as pv
from compare_post import Mock
class TestFrames:
    mode=['fixture']
    def get(self,k):
        t=pb.time.perf_counter()
        return k+1,t,t,np.zeros((480,640,3),np.uint8)

def main():
    import torch
    torch.set_num_threads(1)
    session=Mock();session.raw=np.zeros((1,84,4725),dtype=np.float32)
    session.raw[0,:4,0]=[240,220,20,22];session.raw[0,7,0]=.91
    cap=TestFrames();s=pb.Timed(session)
    base=pb.ArmDetector(s,pb.LABELS,480);trial=pb.Fast(s,pb.LABELS)
    src=cap.get(0)[-1]
    assert pv.reports(src,base.detect(src))==pv.reports(src,trial.detect(src))
    with mock.patch.object(pb,'thermal',return_value=(38.,'0x0')):
        for desc,d in [('base',base),('fast',trial)]:
            with contextlib.redirect_stdout(io.StringIO()) as capture:pb.run(s,d,cap,10,3,desc)
            rec=json.loads(capture.getvalue())
            assert rec['frames']==10 and rec['skipped']==0 and rec['mean_instances']==1 and rec['tag']==desc
    for status in ((80.,'0x0'),(55.,'0x1')):
        with mock.patch.object(pb,'thermal',return_value=status):
            try:pb.guard()
            except RuntimeError:pass
            else:raise AssertionError('guard failed')
    with mock.patch.object(pb.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout=b'123')),mock.patch.object(pb.cv2,'VideoCapture') as open_cam:
        try:
            with pb.Capture(0,'default',0,False):pass
        except RuntimeError:pass
        else:raise AssertionError('busy camera not rejected')
        open_cam.assert_not_called()
    for path in ROOT.glob('0*_Pi*.zip'):
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            for name in z.namelist():
                if name.endswith('.py'):compile(z.read(name),name,'exec')
                if name in ('arm_validate.py','pi_bench.py','fast_obs.py'):assert z.read(name)==(ROOT/name).read_bytes()
    print('PASS: synthetic A/B metrics, identical commands, high temperature, undervoltage, camera busy, local ZIP CRC + code checks. NO BOARD.')
if __name__=='__main__':main()
