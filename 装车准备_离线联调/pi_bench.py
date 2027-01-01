"""Board-only A/B. No UART/GPIO, no recording or transmission of raw camera media."""
import argparse,time,subprocess,sys,os,statistics,json,threading,bisect,contextlib
from pathlib import Path
import numpy as np,cv2
ROOT=Path.home()/'b3_rescue'/'vision_final'
sys.path[:0]=[str(ROOT),str(ROOT/'arm-runtime'/'py')]
from rescue_perception import assess,ArmDetector
from rescue_uart import Command,Team,Mode,encode_report
from fast_obs import Fast
from arm_yolo26n import Yolo26nTensorSession
LABELS=['putong','hexin','shuangyuan','danger']
def thermal():
    p=Path('/sys/class/thermal/thermal_zone0/temp')
    t=float(p.read_text())/1000 if p.exists() else None
    z=subprocess.check_output(['vcgencmd','get_throttled'],text=True).strip().split('=')[-1]
    return t,z
def guard():
    t,z=thermal()
    if (t and t>=78) or int(z,16)&15:raise RuntimeError(f'Stop: thermal or supply {t}, {z}')
    return t,z
def q(v,k):return round(float(np.percentile(v,k)),3)
class Timed:
    def __init__(self,session):self.source=session;self.ms=0
    def __getattr__(self,x):return getattr(self.source,x)
    def execute(self,tensor):
        t=time.perf_counter();out=self.source.execute(tensor);self.ms=(time.perf_counter()-t)*1000;return out

class Capture:
    def __init__(self,idx,codec,hz,threaded):
        self.idx=idx;self.codec=codec;self.hz=hz;self.threaded=threaded;self.quit=threading.Event()
        self.n=0;self.latest=None;self.cond=threading.Condition()
    def __enter__(self):
        status=subprocess.run(['fuser',f'/dev/video{self.idx}'],capture_output=True)
        if status.returncode!=1 or status.stdout.strip():raise RuntimeError('Camera in use or inaccessible; not opening')
        self.c=cv2.VideoCapture(self.idx,cv2.CAP_V4L2)
        if not self.c.isOpened():raise RuntimeError('Camera not available')
        if self.codec!='default':self.c.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*self.codec))
        self.c.set(cv2.CAP_PROP_FRAME_WIDTH,640);self.c.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        if self.hz:self.c.set(cv2.CAP_PROP_FPS,self.hz)
        self.c.set(cv2.CAP_PROP_BUFFERSIZE,1)
        self.mode=[self.c.get(x) for x in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FPS,cv2.CAP_PROP_BUFFERSIZE)]
        self.mode.append(int(self.c.get(cv2.CAP_PROP_FOURCC)).to_bytes(4,'little').decode('ascii','replace'))
        if self.threaded:self.th=threading.Thread(target=self.spin,daemon=True);self.th.start()
        return self
    def __exit__(self,*exc):
        self.quit.set()
        if self.threaded:
            self.th.join(2)
            if self.th.is_alive():raise RuntimeError('Capture did not stop')
        self.c.release()
    def read(self):
        t=time.perf_counter();ok,img=self.c.read();end=time.perf_counter()
        if not ok or img is None:raise IOError('Camera dropped frame')
        self.n+=1
        return self.n,t,end,img
    def spin(self):
        try:
            while not self.quit.is_set():
                data=self.read()
                with self.cond:self.latest=data;self.cond.notify_all()
        finally:self.quit.set()
    def get(self,last):
        if not self.threaded:return self.read()
        with self.cond:
            if not self.cond.wait_for(lambda:self.quit.is_set() or self.latest and self.latest[0]>last,timeout=2):
                raise TimeoutError('USB timeout')
            if self.quit.is_set():raise RuntimeError('USB read stopped')
            return self.latest
def run(session,det,cap,n,warmup,tag):
    t0,z=guard()
    cmd=Command(Mode.SEARCH,Team.RED)
    logs=[];id=0
    for j in range(n+warmup):
        id,start,cap_at,img=cap.get(id)
        if img.shape[:2]!=(480,640):raise ValueError('Actual size mismatch')
        use=time.perf_counter()
        ds=det.detect(img);r=assess(img,ds,cmd,False,black_target_confidence=.28)
        payload=encode_report(cmd.mode,r)
        end=time.perf_counter()
        if j>=warmup:logs.append((id,start,cap_at,use,end,session.ms,len(ds),r.danger))
        if j>0 and j%120==0:guard()
    t1,z1=guard()
    end=[x[4] for x in logs]
    elapsed=end[-1]-end[0]
    fps=(n-1)/elapsed
    metrics=dict(tag=tag,mode=cap.mode,frames=n,elapsed=round(elapsed,3),fps=round(fps,3),skipped=logs[-1][0]-logs[0][0]+1-n,
                 min_rolling_1s=min((i-bisect.bisect_left(end,t-1) for i,t in enumerate(end) if t-end[0]>=1),default=None),
                 temp=[t0,t1],flags=[z,z1],mean_instances=round(statistics.mean(x[6] for x in logs),2))
    for k,seq in dict(read_begin_to_report_ms=[(x[4]-x[1])*1000 for x in logs],
        received_to_report_ms=[(x[4]-x[2])*1000 for x in logs],infer_only_ms=[x[5] for x in logs],
        frame_wait_ms=[(x[2]-x[1])*1000 for x in logs],process_ms=[(x[4]-x[3])*1000 for x in logs],
        output_gap_ms=[(b-a)*1000 for a,b in zip(end,end[1:])]).items():
        metrics[k]=[q(seq,50),q(seq,95)]
    metrics['infer_only_equiv_fps']=round(1000/statistics.mean(x[5] for x in logs),3)
    print(json.dumps(metrics),flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--profiles',nargs='+',choices=('base','fast','latest','base-latest'),default=['base'])
    p.add_argument('--frames',type=int,default=128);p.add_argument('--warmup',type=int,default=25)
    p.add_argument('--camera',type=int,default=0);p.add_argument('--cv-threads',type=int)
    p.add_argument('--codec',choices=['default','MJPG','YUYV'],default='default');p.add_argument('--hz',type=int,default=0)
    a=p.parse_args()
    if a.cv_threads is not None:cv2.setNumThreads(a.cv_threads)
    if not 40<=a.frames<=700 or not 8<=a.warmup<=100 or len(a.profiles)>12:raise ValueError('Bounded benchmark only')
    print(json.dumps(dict(env=dict(cv_threads=cv2.getNumThreads(),OMP=os.environ.get('OMP_WAIT_POLICY')),start=guard())),flush=True)
    with Yolo26nTensorSession(runtime=ROOT/'arm-runtime/lib/libarm-yolo26n.so.0',model=ROOT/'b3_arm_yolo26n_480') as s:
        session=Timed(s);old=ArmDetector(session,LABELS,480);new=Fast(session,LABELS)
        for name in a.profiles:
            with Capture(a.camera,a.codec,a.hz,'latest' in name) as cap:
                run(session,old if name.startswith('base') else new,cap,a.frames,a.warmup,name)
if __name__=='__main__':main()
