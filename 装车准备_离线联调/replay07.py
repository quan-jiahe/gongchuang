"""PC mathematical regression over 2560 original validation images. No pickle, camera, UART, Pi or training.
The local NCNN 480x320 detector is NOT the ARM model. Its scored boxes exercise the 480x480
decoder after coordinate transformation and zero padding. Never treat this as Pi accuracy/timing.
"""
import wire,cv2,ncnn,numpy as np,torch
from rescue_perception import ArmDetector,assess
from wire import Team,Command,Mode,encode_report
from exact07 import OriginalLookup,GuardedLookup,GuardedSplit
from compare_post import Mock
from heldout import HERE,DATA
from pathlib import Path
import json,hashlib,os
BASE=HERE/'reports'/'vision'
LABELS=['putong','hexin','shuangyuan','danger']
def packets(im,ds):
    return [encode_report(m,assess(im,ds,Command(m,t),m==Mode.FIRST_GREEN,black_target_confidence=.28)) for m in Mode for t in Team]

def decoder_raw(im,net):
    short=cv2.resize(im,(480,320))
    mat=ncnn.Mat.from_pixels(np.ascontiguousarray(short),ncnn.Mat.PixelType.PIXEL_BGR2RGB,480,320)
    mat.substract_mean_normalize([],[1/255]*3)
    with net.create_extractor() as ex:
        if ex.input('in0',mat)!=0:raise RuntimeError('NCNN input')
        rc,res=ex.extract('out0')
        if rc:raise RuntimeError('NCNN output')
        src=np.array(res,dtype=np.float32,copy=True)
    assert src.shape==(10,3150) and np.isfinite(src).all()
    buf=np.zeros((1,10,4725),dtype=np.float32)
    buf[0,:,:3150]=src
    buf[0,1,:3150]=src[1]*np.float32(360/320)+np.float32(60)
    buf[0,3,:3150]=src[3]*np.float32(360/320)
    return buf

def run():
    cv2.setNumThreads(1);torch.set_num_threads(1)
    rows=[json.loads(k) for k in (BASE/'list.jsonl').read_text(encoding='utf8').splitlines()]
    valid={(DATA/l).resolve() for l in (DATA/'b3_val.txt').read_text(encoding='utf-8-sig').splitlines() if l.strip()}
    assert len(rows)==len(valid)==len(set(r['hash'] for r in rows))==2560
    folder=DATA.parent/'runs'/'b3_480x320_fp16_ncnn_model'
    source=Mock();ref=ArmDetector(source,LABELS,480)
    variants={'original_lut':OriginalLookup(source,LABELS),'guard_lut':GuardedLookup(source,LABELS),'guard_split':GuardedSplit(source,LABELS)}
    stats={name:dict(frames=0,boxes=0,reports=0,variants={k:dict(input_delta=0,box_order_delta_frames=0,packet_delta=0,danger_delta=0,tied_fallback=0) for k in variants}) for name in ['ncnn_mapped','half_stress']}
    result=dict(not_a_pi_run=True,source='NCNN 480x320 remapped, then artificial FP16 stress. No Pi inference, no performance claim.',
                model_sha256=hashlib.sha256((folder/'model.ncnn.bin').read_bytes()).hexdigest(),stats=stats,examples=[])
    os.chdir(folder)
    with ncnn.Net() as net:
        net.opt.num_threads=2
        if net.load_param('model.ncnn.param') or net.load_model('model.ncnn.bin'):raise RuntimeError('NCNN')
        for i,r in enumerate(rows):
            path=(DATA/r['path']).resolve()
            if path not in valid or not path.is_relative_to(DATA/'images'):raise ValueError('path mismatch')
            b=path.read_bytes()
            if hashlib.sha256(b).hexdigest()!=r['hash']:raise ValueError('bad hash')
            im=cv2.resize(cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR),(640,480))
            x=decoder_raw(im,net)
            for task,data in stats.items():
                source.raw=x if task=='ncnn_mapped' else x.astype(np.float16).astype(np.float32)
                base=ref.detect(im)
                a=packets(im,base)
                data['frames']+=1;data['boxes']+=len(base);data['reports']+=len(a)
                for name,v in variants.items():
                    sub=data['variants'][name]
                    if not np.array_equal(source.observed,v.prep(im)):sub['input_delta']+=1
                    before=getattr(v,'tie_frames',0)
                    cur=v.post(source.raw)
                    sub['tied_fallback']+=getattr(v,'tie_frames',0)-before
                    if cur!=base:
                        sub['box_order_delta_frames']+=1
                        if len(result['examples'])<12:result['examples'].append(dict(case=task,frame=i,variant=name))
                    q=packets(im,cur)
                    sub['packet_delta']+=sum(m!=n for m,n in zip(a,q))
                    sub['danger_delta']+=sum(m[8]!=n[8] for m,n in zip(a,q))
            if (i+1)%512==0:print('PC decoder regression',i+1,flush=True)
    (BASE/'07_pc_math.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result))
if __name__=='__main__':run()
