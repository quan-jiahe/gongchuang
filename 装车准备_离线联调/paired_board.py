"""Temporary, RAM-only paired Pi validation, with no code or model changes to the vehicle."""
import hashlib,time,sys,json,subprocess,statistics,os
from pathlib import Path
from pi_bench import (guard,ROOT,ArmDetector,Yolo26nTensorSession,Fast,Timed,Capture,run,
                      Command,Team,Mode,assess,encode_report,cv2,np,LABELS)
from variants import Lookup,SplitLookup

class Paired:
    def __init__(self,src):
        self.raw=src;self.input_shape=src.input_shape;self.class_names=src.class_names
    def execute(self,x):
        self.x=x
        self.y=self.raw.execute(x).copy()
        return self.y.copy()
def predictions(ds):
    codes=dict(black=2,green=3,orange=4,danger=5)
    return [[codes[d.block.value],float(d.confidence),float(d.x1),float(d.y1),float(d.x2),float(d.y2)] for d in ds]
def messages(im,ds):
    return tuple(encode_report(m,assess(im,ds,Command(m,t),m==Mode.FIRST_GREEN,black_target_confidence=.28)) for m in Mode for t in Team)
def jprint(q):
    print(json.dumps(q,separators=(',',':')),flush=True)
def paired(s,z):
    cached=Paired(s);base=ArmDetector(cached,LABELS,480)
    alt=[Fast(s,LABELS),Lookup(s,LABELS),SplitLookup(s,LABELS)]
    rows=json.loads(z.read('set.json'))
    if len(rows)!=2560:raise ValueError('expected full validation list')
    stats=dict(images=0,unequal_inputs=[0,0,0],total_reports=0,unequal_reports=0,box_delta=0.,count_changed=0,class_changed=0,
               danger_flag_delta=0)
    for n,row in enumerate(rows):
        b=z.read(f'i/{n}.jpg')
        if hashlib.sha256(b).hexdigest()!=row['hash']:raise ValueError('frame mismatch')
        im=cv2.resize(cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR),(640,480))
        if im.shape!=(480,640,3):raise ValueError('bad JPEG')
        detections=base.detect(im)
        for index,test in enumerate(alt):
            if not np.array_equal(test.prep(im),cached.x):stats['unequal_inputs'][index]+=1
        trial=alt[0].post(cached.y)
        p,q=predictions(detections),predictions(trial)
        if len(p)!=len(q):stats['count_changed']+=1
        elif p:
            a,b=np.asarray(p),np.asarray(q)
            if not np.array_equal(a[:,0],b[:,0]):stats['class_changed']+=1
            else:stats['box_delta']=max(stats['box_delta'],float(np.max(np.abs(a[:,2:]-b[:,2:]))))
        a,b=messages(im,detections),messages(im,trial)
        stats['total_reports']+=len(a)
        stats['unequal_reports']+=sum(x!=y for x,y in zip(a,b))
        stats['danger_flag_delta']+=sum(x[8]!=y[8] for x,y in zip(a,b))
        stats['images']+=1
        # Send predictions and indexes only; neither pictures nor original filenames are saved.
        jprint(dict(sample=n,p=p,q=q))
        if (n+1)%256==0:jprint(dict(progress=n+1,thermal=guard()))
    jprint(dict(verification=stats))
    return stats

def main(z):
    model=ROOT/'b3_arm_yolo26n_480'
    if hashlib.sha256((model/'model.bin').read_bytes()).hexdigest()!='3de148fbc2a8256463336f8602a9fb9ba1b8c339b92222b625ae43b61d5d6fa2':
        raise SystemExit('Model hash mismatch')
    jprint(dict(preflight=guard(),cv_threads=cv2.getNumThreads(),version=cv2.__version__))
    with Yolo26nTensorSession(runtime=ROOT/'arm-runtime/lib/libarm-yolo26n.so.0',model=model) as engine:
        check=paired(engine,z)
        if any(check['unequal_inputs']):raise SystemExit('Input differences; no promotion.')
        if check['danger_flag_delta']:raise SystemExit('Danger changed; no promotion.')
        session=Timed(engine)
        candidates=dict(base=ArmDetector(session,LABELS,480),fast=Fast(session,LABELS),
                        lut=Lookup(session,LABELS),split=SplitLookup(session,LABELS))
        trials=[('base','fast','lut','split'),('split','lut','fast','base'),('lut','base','split','fast')]
        for i,order in enumerate(trials):
            for name in order:
                guard()
                jprint(dict(stage='camera',trial=i,profile=name))
                with Capture(0,'default',0,False) as cap:
                    run(session,candidates[name],cap,180,32,name)
                time.sleep(.35)
        print('DONE | validation + three speed trials; production unchanged',flush=True)
