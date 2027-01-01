"""Local one-to-one IoU>=.50, fixed operating thresholds, identical labeled images only."""
from pathlib import Path
from collections import defaultdict,Counter
from statistics import median
import json
from accuracy import CLASSES,THRESH,iou,ROOT
NAMES={2:'黑块',3:'绿块',4:'橙块',5:'危险块'}
def divide(a,b):return round(100*a/b,2) if b else None
def identify(gt,preds,k):
    slots={j:box[1:] for j,box in enumerate(gt) if box[0]==k}
    hit=set();fp=0
    for p in sorted((p for p in preds if p[0]==k and p[1]>=THRESH[k]),key=lambda r:-r[1]):
        best=max(slots,key=lambda i:iou(slots[i],p[2:]),default=None)
        if best is not None and iou(slots[best],p[2:])>=.5:
            hit.add(best);del slots[best]
        else:fp+=1
    return hit,fp
def band(box):
    _,x,y,u,v=box
    edge=min(u-x,v-y)
    return '<16' if edge<16 else '16-31' if edge<32 else '>=32'
def score(rows,out):
    results={}
    for k,name in CLASSES.items():
        n=0;both=small=large=miss=0;fp={s:0 for s in (320,480)}
        counts=defaultdict(Counter);clips=set()
        for row,a,b in zip(rows,out[320],out[480]):
            gt=row['gt'];x,fx=identify(gt,a['p'],k);y,fy=identify(gt,b['p'],k)
            fp[320]+=fx;fp[480]+=fy
            for j,box in enumerate(gt):
                if box[0]!=k:continue
                clips.add(row['clip']);n+=1
                q=counts[band(box)]
                q['gt']+=1;q['tp320']+=j in x;q['tp480']+=j in y
                if j in x and j in y:both+=1
                elif j in x:small+=1
                elif j in y:large+=1
                else:miss+=1
        item=dict(cls=k,label=NAMES[k],threshold=THRESH[k],gt=n,clips=len(clips),tp_both=both,only_320=small,only_480=large,miss_both=miss,short_edge=counts)
        for s,tp in ((320,both+small),(480,both+large)):
            item[str(s)]=dict(tp=tp,fp=fp[s],fn=n-tp,precision=divide(tp,tp+fp[s]),recall=divide(tp,n))
        results[name]=item
    return results
def aggregate(log,rows,where,rc):
    out={320:[],480:[]};perf=defaultdict(list);agreement={};done=False;weights=None;temps=[]
    for line in log.read_text(encoding='utf8').splitlines():
        if line.startswith('DONE |'):done=True
        if not line.startswith('{'):continue
        r=json.loads(line)
        if 'sample' in r:
            dst=out[r['size']]
            if r['sample']!=len(dst):raise ValueError('order mismatch')
            dst.append(r)
        if 'tag' in r:perf[r['tag']].append(r);temps+=r['temp']
        if 'agreement' in r:agreement[r['size']]=r['agreement']
        if 'weights' in r:weights=r['weights']
        if 'thermal' in r:temps.append(r['thermal'][0])
    validaccuracy=bool(len(rows)==len(out[320])==len(out[480])==2560 and len(agreement)==2 and weights and weights['identical_weight_slots']==208)
    validperf=bool(done and rc==0 and validaccuracy and set(perf)=={'arm320','arm480'} and all(len(g)==3 for g in perf.values()))
    lines=['B3｜09 同机 320×320 与 480×480｜只读测试，无部署',
           f'退出码 {rc}；320/480 完成张数 {len(out[320])}/{len(out[480])}；USB 计时分组 {sum(len(x) for x in perf.values())}/6。']
    metrics={};flags={};prev_match=None
    if validaccuracy:
        metrics=score(rows,out)
        lines+=['两端使用同一 ARM 运行时、208 组权重相同。640×480 等比缩放补边，NMS .45，同类 IoU≥.50 一对一。各类格式：TP/FP/FN、P/R（%）。']
        for k,m in metrics.items():
            def desc(size):
                q=m[str(size)]
                return f'{q["tp"]}/{q["fp"]}/{q["fn"]}，{q["precision"]}/{q["recall"]}'
            lines.append(f'{m["label"]}（{m["gt"]} 个，阈值 {m["threshold"]}）：320 {desc(320)}；480 {desc(480)}。只被 320/480 命中的真值 {m["only_320"]}/{m["only_480"]}。')
            for label in ('<16','16-31','>=32'):
                q=m['short_edge'].get(label)
                if q:lines.append(f'  短边 {label}px：共 {q["gt"]}，320 命中 {q["tp320"]}，480 命中 {q["tp480"]}。')
        flags=Counter(f'{int(a["danger"])}{int(b["danger"])}' for a,b in zip(out[320],out[480]))
        lines.append(f'危险区域标志（非真值）：仅 320 触发 {flags["10"]} 帧，仅 480 触发 {flags["01"]} 帧。')
        previous=ROOT/'pi05/compare_20261213_224343_395322/matched.jsonl'
        if previous.is_file():
            old=[json.loads(l) for l in previous.read_text(encoding='utf8').splitlines()]
            prev_match=sum(o['path']==r['path'] and o['pred']==d['p'] for o,r,d in zip(old,rows,out[480]))
            lines.append(f'480 与 06 旧基线检测输出逐帧一致：{prev_match}/2560。')
        lines+=['像素短边只是小目标分组，不是实测距离。五段录像不代表新场地；无整车驱动、无真实串口。']
        if any(g['ordered_boxes'] for g in agreement.values()):lines.append('警告：加速路径与尺寸对应的原计算路径部分框不同；细节见 results.json 与 board.log。')
    else:lines.append('准确率样本不齐，不给出半程排名。')
    if validperf:
        groups=sum(perf.values(),[])
        validperf=all(g['mode']==groups[0]['mode'] and g['frames']==180 and g['flags']==['0x0','0x0'] for g in groups)
    if validperf:
        lines+=['USB 按顺序实时采集，顺序交叉；各轮 180 计时帧，以下为 3 轮中位。P50/P95 为应用开始取帧到组包，不含曝光和实际串口。']
        for tag,g in sorted(perf.items()):
            p50,p95=[median(v['read_begin_to_report_ms'][i] for v in g) for i in range(2)]
            lines.append(f'{tag}：{median(v["fps"] for v in g):.2f} FPS，P50/P95 {p50:.2f}/{p95:.2f} ms，纯推理P50 {median(v["infer_only_ms"][0] for v in g):.2f} ms，最慢滚动秒 {min((v["min_rolling_1s"] for v in g if v["min_rolling_1s"] is not None),default="不足1s")}；三轮 FPS '+', '.join(str(v['fps']) for v in g))
        lines.append(f'最高采样 {max(temps):.2f}℃，瞬时节流标志均正常。')
    else:lines.append('本轮速度样本不齐或相机/供电条件变化，不能据此判定提速。')
    doc=dict(accuracy_complete=validaccuracy,speed_complete=validperf,done=done,rc=rc,weights=weights,agreement=agreement,score=metrics,danger=flags,
             prior_480_match=prev_match,perf=perf,peak_temperature=max(temps,default=None))
    (where/'results.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf8')
    text='\n'.join(lines);(where/'09 对照结果.txt').write_text(text,encoding='utf-8-sig')
    print(text);return validaccuracy and validperf
