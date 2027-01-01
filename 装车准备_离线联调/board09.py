"""Matched ARM runtime comparison, Pi only. No serial worker, GPIO or production edits."""
import os,sys,shutil,subprocess,time,json,hashlib,contextlib,gc
from pathlib import Path
from types import SimpleNamespace
from model09 import derive,sha,REF
from pi_bench import ROOT,Timed,ArmDetector,guard,run,Capture,cv2,np,Command,Mode,Team,assess,encode_report,LABELS,Yolo26nTensorSession
from paired_board import Paired,predictions,jprint
from split320 import GuardedSplit
ENTRY='d0dfeb3d6448b2bef4fedbfde18141c729d3ecdf590ad7e7ccddad9b0431001a'
SMALL='e2a6127ba0f127e0c54eb4039468d660902a00656595ae7da23cff47a72a0558'
LIB=ROOT/'arm-runtime/lib/libarm-yolo26n.so.0'
def detector(size,engine,models,app):
    name=tuple(engine.class_names)
    if tuple(engine.input_shape)!=(1,3,size,size) or len(name)!=80 or name[:6]!=('bluequ','redqu','hexin','putong','shuangyuan','danger'):
        raise RuntimeError('runtime shape or class mismatch')
    if size==480:
        obj=app._b3_guard07(engine,SimpleNamespace(labels=LABELS,imgsz=480,model=models[480],arm_runtime=LIB))
        if type(obj).__name__!='GuardedSplit':raise RuntimeError('not the deployed guard_split')
        return obj
    if size!=320:raise ValueError('wrong size')
    return GuardedSplit(engine,LABELS)

def accuracy(size,engine,models,z,rows,app):
    cached=Paired(engine);ref=ArmDetector(cached,LABELS,size)
    alt=detector(size,engine,models,app)
    diff=dict(inputs=0,ordered_boxes=0,count=0)
    for i,r in enumerate(rows):
        b=z.read('i/%d.jpg'%i)
        if sha(b)!=r['hash']:raise RuntimeError('different image')
        im=cv2.resize(cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR),(640,480))
        base=ref.detect(im)
        if not np.array_equal(alt.prep(im),cached.x):raise RuntimeError('letterbox differs')
        shape=(1,84,sum((size//s)**2 for s in (8,16,32)))
        if cached.y.shape!=shape or not np.isfinite(cached.y).all():raise RuntimeError('invalid output')
        cand=alt.post(cached.y)
        if base!=cand:diff['ordered_boxes']+=1
        diff['count']+=1
        report=assess(im,cand,Command(Mode.SEARCH,Team.RED),False,black_target_confidence=.28)
        jprint(dict(sample=i,size=size,p=predictions(cand),danger=bool(report.danger),reference=predictions(base) if base!=cand else None))
        if (i+1)%256==0:jprint(dict(stage='validation',size=size,n=i+1,thermal=guard()))
    jprint(dict(agreement=diff,size=size,guarded=alt.guarded))
def capture_available():
    if not Path('/dev/video0').is_char_device():return False
    if not all(shutil.which(k) for k in ('fuser','v4l2-ctl')):return False
    if subprocess.run(['fuser','/dev/video0'],capture_output=True,timeout=5).returncode!=1:return False
    p=subprocess.run(['v4l2-ctl','-d','/dev/video0','--all'],text=True,capture_output=True,timeout=5)
    return p.returncode==0 and 'uvcvideo' in p.stdout.lower()
def execute(z,models,app):
    rows=json.loads(z.read('set.json'))
    if len(rows)!=2560 or len({x['hash'] for x in rows})!=2560:raise RuntimeError('incorrect validation set')
    # One context at a time. Identical source order, model input mapping, post threshold and CPU budget.
    for size in (320,480):
        jprint(dict(stage='load',size=size,thermal=guard(),threads=cv2.getNumThreads()))
        with Yolo26nTensorSession(runtime=LIB,model=models[size]) as engine:
            accuracy(size,engine,models,z,rows,app)
        gc.collect()
    jprint(dict(stage='accuracy_done',thermal=guard()))
    if not capture_available():
        jprint(dict(stage='no_usb_speed',reason='USB absent, busy or not UVC. No service stopped.'));return
    for trial,order in enumerate(((480,320),(320,480),(480,320)),1):
        for size in order:
            jprint(dict(stage='camera',trial=trial,size=size,thermal=guard()))
            with Yolo26nTensorSession(runtime=LIB,model=models[size]) as engine:
                t=Timed(engine);obj=detector(size,t,models,app)
                # The same warm-up image initializes the torch fallback on both sizes.
                warm=np.zeros((1,84,sum((size//s)**2 for s in (8,16,32))),np.float32)
                warm[0,:4,:2]=np.array([[120,121],[120,120],[20,20],[22,22]],np.float32);warm[0,7,:2]=.9
                if len(obj.post(warm))!=1:raise RuntimeError('warmup failed')
                with Capture(0,'default',0,False) as cap:
                    if cap.mode[:2]!=[640,480] or cap.mode[-1]!='MJPG':raise RuntimeError('unexpected camera mode')
                    run(t,obj,cap,180,30,'arm'+str(size))
                del obj,t
            gc.collect();time.sleep(.35)
def main(z):
    entry=ROOT/'rescue_vision.py';base=ROOT/'b3_arm_yolo26n_480'
    if sha(entry.read_bytes())!=ENTRY:raise RuntimeError('production version changed')
    if subprocess.run(['pgrep','-f',r'(^|[[:space:]/])(rescue_vision\.py|demo01\.sh|preview_b3(_416)?_web\.py)([[:space:]]|$)'],capture_output=True,timeout=5).returncode!=1:
        raise RuntimeError('existing vision job; no process stopped')
    sys.modules['serial']=None
    import rescue_vision as app
    if Path(app.__file__).resolve()!=entry.resolve():raise RuntimeError('wrong vision module')
    blob,manifest,evidence=derive(base)
    if evidence['arm320']!=SMALL:raise RuntimeError('different static serialization')
    local=Path(__file__).resolve().parent/'b3_arm_yolo26n_320'
    if local.parent==ROOT or local.exists():raise RuntimeError('unexpected destination')
    local.mkdir()
    (local/'model.bin').write_bytes(blob);(local/'manifest.json').write_bytes(manifest)
    del blob
    jprint(dict(weights=evidence,cv_version=cv2.__version__,start=guard()))
    execute(z,{480:base,320:local},app)
    if sha(entry.read_bytes())!=ENTRY or sha((base/'model.bin').read_bytes())!=REF:raise RuntimeError('source externally changed')
    print('DONE | same weights, USB if available, production unchanged',flush=True)
