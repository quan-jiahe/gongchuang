"""Local x86 check only. The 320x320 NCNN FP32 model is the actual surviving v2 artifact.
No .pt loading or training. Do not interpret x86 timing as Pi speed."""
import json,hashlib,os
import wire,cv2,torch,numpy as np,ncnn
from rescue_perception import ArmDetector
from heldout import HERE,DATA
from accuracy import ROOT,evalrows
from model09 import sha
class Local:
    input_shape=(1,3,320,320)
    class_names=['bluequ','redqu','hexin','putong','shuangyuan','danger']
    def __init__(self,net):self.net=net
    def execute(self,x):
        mat=ncnn.Mat(x[0])
        with self.net.create_extractor() as ex:
            if ex.input('in0',mat):raise RuntimeError('NCNN input')
            rc,obj=ex.extract('out0')
            if rc:raise RuntimeError('NCNN result')
            raw=np.array(obj,dtype=np.float32,copy=True)
        if raw.shape!=(10,2100) or not np.isfinite(raw).all():raise ValueError(str(raw.shape))
        return raw[None]

def main():
    cv2.setNumThreads(1);torch.set_num_threads(1)
    path=DATA.parent/'runs/b3_yolo26n_320_v2/weights/best_ncnn_model'
    if sha((path/'model.ncnn.bin').read_bytes())!='06145577cffbbf369e1ad2b759273e8c07a43f588b4d24fabe4df1b4b30f1de4':raise ValueError('wrong 320')
    if sha((path/'metadata.yaml').read_bytes())!='9fa1465104af58c86e523710c72e59a91b7a1a479979cc83217b8ddd83afed7d':raise ValueError('wrong 320 metadata')
    os.chdir(path)
    rows=[json.loads(k) for k in (ROOT/'list.jsonl').read_text(encoding='utf8').splitlines()]
    val={(DATA/l).resolve() for l in (DATA/'b3_val.txt').read_text(encoding='utf-8-sig').splitlines() if l.strip()}
    if len(rows)!=2560 or len(val)!=2560 or len({r['hash'] for r in rows})!=2560:raise ValueError('wrong list')
    with ncnn.Net() as net:
        net.opt.num_threads=2
        if net.load_param('model.ncnn.param') or net.load_model('model.ncnn.bin'):raise RuntimeError('load failed')
        det=ArmDetector(Local(net),['putong','hexin','shuangyuan','danger'],320)
        for i,row in enumerate(rows):
            p=(DATA/row['path']).resolve()
            if p not in val or not p.is_relative_to(DATA/'images'):raise ValueError('not validation')
            b=p.read_bytes()
            if sha(b)!=row['hash']:raise ValueError('wrong data')
            im=cv2.resize(cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR),(640,480))
            row['pred']=[[dict(black=2,green=3,orange=4,danger=5)[d.block.value],d.confidence,d.x1,d.y1,d.x2,d.y2] for d in det.detect(im)]
            if (i+1)%512==0:print('NCNN PC',i+1,flush=True)
    (ROOT/'09_pc_historical.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows),encoding='utf8')
    score=evalrows(rows)
    (ROOT/'09_pc_historical_metrics.json').write_text(json.dumps(score,indent=2),encoding='utf8')
    for r in score:print(r['label'],r['all']['base'])
if __name__=='__main__':main()
