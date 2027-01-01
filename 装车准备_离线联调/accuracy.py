"""One-to-one IoU >= .50; threshold candidates selected only using development frames."""
from pathlib import Path
import json,itertools,time,statistics,os,sys,collections,csv
from heldout import DATA,HERE
ROOT=HERE/'reports'/'vision'
CLASSES={2:'black',3:'green',4:'orange',5:'danger'}
THRESH={2:.28,3:.40,4:.40,5:.20}

def iou(a,b):
    i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return i/max(1e-10,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)

def matches(gt,pred,cls):
    g=[q[1:] for q in gt if q[0]==cls]
    found=len(g);rows=[]
    for p in sorted((q for q in pred if q[0]==cls),key=lambda x:-x[1]):
        scored=[iou(p[2:],truth) for truth in g]
        ok=bool(scored and max(scored)>=.50)
        if ok:g.pop(scored.index(max(scored)))
        rows.append((p[1],ok))
    return found,rows

def metrics(total,items,th):
    tp=sum(ok and s>=th for s,ok in items);fp=sum(not ok and s>=th for s,ok in items)
    return dict(threshold=th,gt=total,tp=tp,fp=fp,fn=total-tp,
                prec_pct=round(100*tp/max(1,tp+fp),2),rec_pct=round(100*tp/max(1,total),2))

def evalrows(lines):
    # Reserve a middle guard band in each video; calibration is temporal, not a fresh venue.
    times=collections.defaultdict(list)
    for x in lines:times[x['clip']].append(x['path'])
    for pool in times.values():pool.sort(key=lambda f:f.rsplit("/",1)[1])
    groups=collections.defaultdict(list)
    for x in lines:
        frames=times[x['clip']]
        rank=frames.index(x['path'])/len(frames)
        groups['all'].append(x)
        if rank<.45:groups['dev'].append(x)
        elif rank>=.55:groups['hold'].append(x)
    res=[]
    for cls,k in CLASSES.items():
        trials={}
        for split,rows in groups.items():
            num=0;items=[]
            for x in rows:
                n,det=matches(x['gt'],x['pred'],cls);num+=n;items.extend(det)
            trials[split]={th:metrics(num,items,th) for th in [x/100 for x in range(20,56,1)]}
        orig=THRESH[cls];baseline=trials['dev'][orig]
        options=[v for v in trials['dev'].values() if v['tp']>=baseline['tp'] and v['fp']<=baseline['fp']]
        new=max(options,key=lambda v:(v['tp'],-v['fp'],-abs(v['threshold']-orig)))['threshold']
        # Danger cannot be made less sensitive without independent evidence.
        if cls==5:new=orig
        def compare(split):
            origmet=trials[split][orig];newmet=trials[split][new]
            return dict(base=origmet,trial=newmet,
                better=(newmet['tp']>=origmet['tp'] and newmet['fp']<=origmet['fp']
                        and (newmet['tp']>origmet['tp'] or newmet['fp']<origmet['fp'])))
        res.append(dict(label=k,base=orig,trial=new,dev=compare('dev'),hold=compare('hold'),all=compare('all')))
    return res

def run():
    import cv2,numpy as np,ncnn
    from ncnn_read import decode
    folder=DATA.parent/'runs'/'b3_480x320_fp16_ncnn_model'
    lines=[json.loads(x) for x in (ROOT/'list.jsonl').read_text(encoding='utf8').splitlines()]
    os.chdir(folder)
    cv2.setNumThreads(1)
    with ncnn.Net() as net:
        net.opt.num_threads=2
        if net.load_param('model.ncnn.param') or net.load_model('model.ncnn.bin'):raise RuntimeError('NCNN')
        with (ROOT/'ncnn.jsonl').open('w',encoding='utf8') as f:
            for j,row in enumerate(lines):
                img=cv2.resize(cv2.imdecode(np.fromfile(DATA/row['path'],dtype='uint8'),cv2.IMREAD_COLOR),(640,480))
                row['pred']=[[next(k for k in CLASSES if CLASSES[k]==d.block.value),d.confidence,d.x1,d.y1,d.x2,d.y2] for d in decode(img,net)]
                f.write(json.dumps(row,separators=(',',':'))+'\n')
                if j%256==0:print(f'{j}/{len(lines)}',flush=True)
    report=evalrows(lines)
    (ROOT/'ncnn_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    for r in report:print(r['label'],r['all']['base'],r['trial'],r['hold']['better'])
if __name__=='__main__':run()
