"""Local validation of the existing 480x320 NCNN export. Never load pickle weights."""
from pathlib import Path
from time import perf_counter
import json
import wire
from rescue_perception import Detection,Block,assess
from rescue_uart import Command,Mode,Team,encode_report
import cv2, numpy as np, ncnn
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'板端与视觉'
def decode(img,net):
    image=cv2.resize(img,(480,320))
    mat=ncnn.Mat.from_pixels(np.ascontiguousarray(image),ncnn.Mat.PixelType.PIXEL_BGR2RGB,480,320)
    mat.substract_mean_normalize([],[1/255]*3)
    with net.create_extractor() as ex:
        if ex.input("in0",mat)!=0:raise RuntimeError("NCNN input")
        ret,obj=ex.extract("out0")
        if ret!=0:raise RuntimeError("NCNN output")
        raw=np.array(obj,dtype=np.float32,copy=True)
    if raw.shape!=(10,3150) or not np.isfinite(raw).all(): raise ValueError(str(raw.shape))
    det=[]
    for i,k in enumerate((Block.BLACK,Block.GREEN,Block.ORANGE,Block.DANGER)):
        candidates=np.where((raw[6+i]>=.2)&(np.argmax(raw[4:],axis=0)==i+2))[0]
        if not len(candidates):continue
        boxes=raw[:4,candidates].T.copy();boxes[:,:2]-=boxes[:,2:]*.5
        scores=raw[6+i,candidates]
        keep=cv2.dnn.NMSBoxes(boxes.tolist(),scores.tolist(),.2,.45)
        for j in np.asarray(keep,dtype=int).ravel():
            x,y,w,h=boxes[j];x1,x2=np.clip(np.array([x,x+w])*640/480,0,640);y1,y2=np.clip(np.array([y,y+h])*480/320,0,480)
            if x2>x1 and y2>y1:det.append(Detection(k,float(scores[j]),*map(float,(x1,y1,x2,y2))))
    return det
def run():
    folder=SOURCE/'runs'/'b3_480x320_fp16_ncnn_model'
    meta=(folder/'metadata.yaml').read_text(encoding='utf8')
    if any(s not in meta for s in ('2: hexin','3: putong','4: shuangyuan','5: danger','- 320','- 480')):
        raise ValueError('Wrong export metadata')
    files=sorted(p for p in (SOURCE/'Dataset'/'images'/'val').glob('*.jpg'))
    lines=[];groups={};count={};times=[]
    with ncnn.Net() as net:
        net.opt.num_threads=2
        for method,src in ((net.load_param,'model.ncnn.param'),(net.load_model,'model.ncnn.bin')):
            # Some NCNN Windows bindings require a simple relative file path.
            if method(src)!=0:raise RuntimeError('Could not open '+src)
        for index in np.linspace(0,len(files)-1,48,dtype=int):
            p=files[index];img=cv2.imdecode(np.fromfile(p,dtype='uint8'),cv2.IMREAD_COLOR)
            img=cv2.resize(img,(640,480))
            tm=perf_counter();ds=decode(img,net);times.append((perf_counter()-tm)*1000)
            cmd=Command(Mode.FIRST_GREEN,Team.RED)
            r=assess(img,ds,cmd,True);raw=encode_report(cmd.mode,r)
            assert wire.report(raw)==(cmd.mode,r)
            groups[("danger" if r.danger else r.target.name)]=groups.get("danger" if r.danger else r.target.name,0)+1
            for d in ds:count[d.block.value]=count.get(d.block.value,0)+1
            lines.append(dict(file=p.name,detections=[[d.block.value,*[float(v) for v in (d.confidence,d.x1,d.y1,d.x2,d.y2)]] for d in ds],hex=raw.hex()))
    (BASE/'inputs'/'validation_stills.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in lines),encoding='utf8')
    data=dict(export='NCNN 480x320 (not Pi ARM)',images=len(lines),reports=groups,detections=count,p50_ms=round(float(np.median(times)),2),p95_ms=round(float(np.percentile(times,95)),2))
    (BASE/'reports'/'vision_sample.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    print(data)
if __name__=='__main__':
    import os
    os.chdir(SOURCE/'runs'/'b3_480x320_fp16_ncnn_model')
    run()
