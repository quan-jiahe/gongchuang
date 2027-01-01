"""Offline only. No real ssh, camera, serial, ARM library or hardware."""
import io,sys,contextlib,shutil,tempfile,types,json,hashlib
from unittest import mock
from pathlib import Path
import numpy as np, cv2
import wire
import deploy08 as d, dryrun08, install08
from guard08_build import make,HERE
from compare_post import Mock
from exact07 import GuardedSplit

def main():
    f=make();assert install08.payload()
    journal=[]
    with tempfile.TemporaryDirectory(prefix='test08_',dir=HERE/'reports') as td:
        root=Path(td).resolve()/'vision_final';root.mkdir()
        for name in d.FILES:(root/name).write_bytes(f['ref/'+name])
        entry=root/'rescue_vision.py'
        entry.write_bytes(f['ref/pre_demo01.py'])
        old=entry.read_bytes()
        assert len(old)==14425 and d.sha(old)=='83390a283b5f99588691761ad7344ca48d4c8ddd9601065fff774c61305a4e5b'
        entry.write_bytes(old+b'\n# unexpected manual edit\n')
        try:d.work(root,f,'Y',lambda *a:None,lambda *a:None)
        except RuntimeError:pass
        else:raise RuntimeError('unknown source not rejected')
        entry.write_bytes(old)
        (root/'demo01.sh').write_text('# placeholder, never executed')
        model=root/'b3_arm_yolo26n_480';model.mkdir()
        shutil.copyfile(HERE.parent/'板端与视觉'/'runs'/model.name/'model.bin',model/'model.bin')
        (model/'manifest.json').write_text('{}')
        lib=root/'arm-runtime/lib/libarm-yolo26n.so.0';lib.parent.mkdir(parents=True);lib.write_bytes(b'')
        new=d.change(old,f['fragment.txt'])
        def gate(root,camera):journal.append('idle')
        def blocked(root,camera):raise RuntimeError('busy')
        def verify(path,root):
            assert path.read_bytes()==new
            journal.append('verify')
        def fail(path,root):
            verify(path,root)
            if path==entry:raise RuntimeError('simulated failure after swap')
        def fake(action,check,test):
            with contextlib.redirect_stdout(io.StringIO()):d.work(root,f,action,check,test)
        for check,test in [(blocked,verify),(gate,fail)]:
            try:fake('Y',check,test)
            except RuntimeError as e:assert str(e) in ('busy','simulated failure after swap')
            else:raise AssertionError('did not stop on failure')
            assert entry.read_bytes()==old
        fake('Y',gate,verify);fake('Y',gate,verify)
        assert entry.read_bytes()==new
        print('Busy camera rejected, backup and automatic rollback verified, install and repeat OK.',flush=True)
        import torch
        torch.set_num_threads(1)
        labels=['putong','hexin','shuangyuan','danger']
        src=Mock();src.raw=np.zeros((1,84,4725),np.float32)
        src.raw[0,:4,0]=[200,200,15,20];src.raw[0,7,0]=.8
        class Camera:
            def __init__(self,*args):pass
            def isOpened(self):return True
            def set(self,*args):return True
            def read(self):return True,np.zeros((480,640,3),np.uint8)
            def release(self):pass
        with mock.patch.dict(sys.modules,{'arm_yolo26n':types.SimpleNamespace(Yolo26nTensorSession=lambda **kw:contextlib.nullcontext(src))}),mock.patch.object(cv2,'VideoCapture',Camera):
            out=io.StringIO()
            with contextlib.redirect_stdout(out):dryrun08.run(entry,root,'GuardedSplit')
            print(out.getvalue().strip(),flush=True)
            rec=json.loads(out.getvalue().strip()[14:])
            assert rec['entry_path']=='reviewed_pre_demo01_memory_only' and rec['packets']==270 and rec['frames']==45 and rec['uart']=='disabled'
            app=sys.modules['b3_guard08_smoke']
            obj=app._b3_guard07(src,types.SimpleNamespace(model=model,imgsz=480,arm_runtime=lib,labels=labels))
            ref=GuardedSplit(src,labels)
            rnd=np.random.default_rng(4012)
            for n in range(64):
                im=rnd.integers(0,256,(480,640,3),np.uint8)
                src.raw.fill(0)
                for k in range(n%12):
                    x,y=rnd.uniform([10,65],[465,410]);w,h=rnd.uniform(10,75,2)
                    c=int(rnd.integers(0,6));src.raw[0,:4,k]=[x,y,w,h];src.raw[0,4+c,k]=.8 if n%2 else rnd.uniform(.19,.96)
                assert obj.detect(im)==ref.detect(im)
                assert np.array_equal(obj.input,ref.input)
        fake('R',gate,verify);fake('R',gate,verify)
        assert entry.read_bytes()==old
        print('Formal entry synthetic 45 frames, 270 packets, 64 split/tie checks, manual restore twice OK.')
if __name__=='__main__':main()
