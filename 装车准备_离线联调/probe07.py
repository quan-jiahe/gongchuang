"""Short USB and real ARM benchmark. No UART/GPIO. Called only by an interactive PC launcher."""
import os,sys,hashlib,time,subprocess,json,shutil
from paired_board import Paired,predictions,messages,jprint
from pi_bench import ROOT,Timed,ArmDetector,Fast,Yolo26nTensorSession,guard,Capture,run,LABELS,cv2,np
from exact07 import OriginalLookup,GuardedLookup,GuardedSplit
from pathlib import Path

def variants(s):
    return {'base':ArmDetector(s,LABELS,480),'original_lut':OriginalLookup(s,LABELS),
            'guard_lut':GuardedLookup(s,LABELS),'guard_split':GuardedSplit(s,LABELS)}

def verify(engine,z):
    rows=json.loads(z.read('manifest.json'))
    if not 1<=len(rows)<=2560:raise ValueError('invalid subset size')
    saved=Paired(engine)
    detectors=variants(saved)
    ref=detectors.pop('base')
    old=Fast(saved,LABELS)
    stats={key:dict(input_delta=0,box_delta_frames=0,packet_delta=0,danger_delta=0) for key in detectors}
    old_delta=0;old_count=0;old_order=0;old_ties=0;count=0;danger=0
    for i,row in enumerate(rows):
        b=z.read('i/%d.jpg'%i)
        if hashlib.sha256(b).hexdigest()!=row['hash']:raise ValueError('hash mismatch')
        im=cv2.resize(cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR),(640,480))
        true=ref.detect(im)
        original=messages(im,true);count+=len(original)
        before=old.post(saved.y)
        old_count+=int(len(before)!=len(true))
        old_order+=int([d.block for d in before]!=[d.block for d in true])
        old_delta+=sum(x!=y for x,y in zip(original,messages(im,before)))
        for tag,det in detectors.items():
            s=stats[tag]
            if not np.array_equal(det.prep(im),saved.x):
                s['input_delta']+=1
                continue
            now=det.post(saved.y)
            packet=messages(im,now)
            if now!=true:s['box_delta_frames']+=1
            s['packet_delta']+=sum(x!=y for x,y in zip(original,packet))
            s['danger_delta']+=sum(x[8]!=y[8] for x,y in zip(original,packet))
        if (i+1)%128==0:jprint(dict(progress=i+1,thermal=guard()))
    record=dict(n=len(rows),reports=count,old_packet_delta=old_delta,old_count=old_count,old_order=old_order,
                tie_frames=detectors['guard_lut'].tie_frames,variants=stats)
    jprint(dict(validation=record))
    return ['base']+[name for name,data in stats.items() if not any(data.values())]

def preflight():
    model=ROOT/'b3_arm_yolo26n_480'
    if hashlib.sha256((model/'model.bin').read_bytes()).hexdigest()!='3de148fbc2a8256463336f8602a9fb9ba1b8c339b92222b625ae43b61d5d6fa2':
        raise RuntimeError('model hash mismatch')
    if not all(shutil.which(x) for x in ('vcgencmd','fuser','v4l2-ctl')):raise RuntimeError('missing board tools')
    jprint(dict(stage='model',cv_threads=cv2.getNumThreads(),cv_version=cv2.__version__,thermal=guard()))
    return model

def usb():
    dev='/dev/video0'
    if not Path(dev).is_char_device():raise RuntimeError('No USB device /dev/video0')
    if subprocess.run(['fuser',dev],capture_output=True).returncode!=1:raise RuntimeError('Camera busy or inaccessible; no service stopped')
    r=subprocess.run(['v4l2-ctl','-d',dev,'--all'],capture_output=True,text=True,timeout=8)
    if r.returncode or 'uvcvideo' not in r.stdout.lower():raise RuntimeError('Not a UVC capture device')

def main(z):
    model=preflight()
    with Yolo26nTensorSession(runtime=ROOT/'arm-runtime/lib/libarm-yolo26n.so.0',model=model) as engine:
        session=Timed(engine)
        candidates=variants(session)
        jprint(dict(stage='recheck'))
        passed=verify(engine,z)
        jprint(dict(stage='camera check',eligible=passed))
        if len(passed)<2:raise RuntimeError('no equivalent candidates, speed comparison withheld')
        usb()
        trials=[('base','original_lut','guard_lut','guard_split'),('guard_split','guard_lut','original_lut','base'),
                ('original_lut','guard_split','base','guard_lut')]
        for i,order in enumerate(trials):
            for tag in order:
                if tag not in passed:continue
                t=guard()
                jprint(dict(stage='capture',trial=i+1,profile=tag,thermal=t))
                with Capture(0,'default',0,False) as cap:
                    if cap.mode[:2]!=[640,480] or cap.mode[-1]!='MJPG':raise RuntimeError('camera configuration changed')
                    run(session,candidates[tag],cap,180,30,tag)
                time.sleep(.35)
    print('DONE | A/B only. Original service and weights unchanged.',flush=True)
