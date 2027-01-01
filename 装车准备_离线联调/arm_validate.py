"""No camera or serial. Compare both pipelines on identical tagged validation JPEGs.
Input zip is generated locally by stage_images.py from the unchanged list and lives only on owner systems.
"""
import argparse,zipfile,json,time,hashlib
from pi_bench import ROOT,cv2,np,Fast,ArmDetector,LABELS,Command,Team,Mode,assess,encode_report,Yolo26nTensorSession,guard
from pathlib import Path
class Cached:
    def __init__(self,src):
        self.src=src;self.input_shape=src.input_shape;self.class_names=src.class_names
    def execute(self,x):
        self.x=x;self.y=self.src.execute(x).copy()
        return self.y.copy()
def objects(ds):
    keys=dict(black=2,green=3,orange=4,danger=5)
    return [[keys[d.block.value],*map(float,(d.confidence,d.x1,d.y1,d.x2,d.y2))] for d in ds]
def reports(im,ds):
    return [encode_report(m,assess(im,ds,Command(m,t),m==Mode.FIRST_GREEN,black_target_confidence=.28)) for m in Mode for t in Team]
def main():
    p=argparse.ArgumentParser();p.add_argument('bundle',type=Path);p.add_argument('results',type=Path)
    args=p.parse_args();start=guard();stats=dict(images=0,tensor_mismatch=0,box_count_mismatch=0,packet_mismatch=0,packets=0,max_delta=0.)
    with zipfile.ZipFile(args.bundle) as z,args.results.open('x',encoding='utf8') as file,Yolo26nTensorSession(runtime=ROOT/'arm-runtime/lib/libarm-yolo26n.so.0',model=ROOT/'b3_arm_yolo26n_480') as s:
        source=Cached(s);a=ArmDetector(source,LABELS,480);b=Fast(s,LABELS)
        for line in z.read('list.jsonl').decode().splitlines():
            row=json.loads(line)
            data=z.read(row['hash']+'.jpg')
            if hashlib.sha256(data).hexdigest()!=row['hash']:raise ValueError('corrupt frame')
            im=cv2.resize(cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR),(640,480))
            first=a.detect(im)
            if not np.array_equal(b.prep(im),source.x):stats['tensor_mismatch']+=1;second=b.detect(im)
            else:second=b.post(source.y)
            one,two=objects(first),objects(second)
            if len(one)!=len(two):stats['box_count_mismatch']+=1
            elif one:stats['max_delta']=max(float(np.abs(np.asarray(one)-np.asarray(two)).max()),stats['max_delta'])
            la=reports(im,first);lb=reports(im,second)
            stats['packets']+=len(la);stats['packet_mismatch']+=sum(x!=y for x,y in zip(la,lb))
            row.update(pred=one,trial=two)
            file.write(json.dumps(row,separators=(',',':'))+'\n')
            stats['images']+=1
            if stats['images']%240==0:guard();print(json.dumps(stats),flush=True)
    print(json.dumps(dict(summary=stats,start=start,end=guard())))
if __name__=='__main__':main()
