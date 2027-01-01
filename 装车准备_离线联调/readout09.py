"""Secondary *offline* audit. Recalculate from local annotation boxes, never change thresholds."""
import json,collections
from pathlib import Path
from statistics import median
from accuracy import ROOT,CLASSES,THRESH,matches,metrics
import wire
from rescue_perception import DANGER_ROI

def danger(gt):
    x,y,u,v=DANGER_ROI
    return any(k==5 and right>640*x and left<640*u and bottom>480*y and top<480*v for k,left,top,right,bottom in gt)

def audit(where):
    rows=[json.loads(k) for k in (ROOT/'list.jsonl').read_text(encoding='utf8').splitlines()]
    arms={320:[],480:[]};agreement={}
    for s in (where/'board.log').read_text(encoding='utf8').splitlines():
        if not s.startswith('{'):continue
        r=json.loads(s)
        if 'sample' in r:
            group=arms[r['size']]
            if r['sample']!=len(group):raise ValueError('sample index')
            group.append(r)
        if 'agreement' in r:agreement[r['size']]=r['agreement']
    result={};lines=['09｜独立复算：危险区标志、黑块阈值下限、按视频分组','危险区只按标注框与固定危险 ROI 相交作为代理真值，非实车避险成功率。']
    for side,group in arms.items():
        if len(group)!=2560 or side not in agreement:continue
        flags=collections.Counter();actual={}
        for row,p in zip(rows,group):
            truth=danger(row['gt']);saw=p['danger']
            flags['tp' if truth and saw else 'fn' if truth else 'fp' if saw else 'tn']+=1
        print(side,'ROI proxy flags',dict(flags))
        lines.append(f'{side} 危险区帧数：TP/FP/FN/TN={flags["tp"]}/{flags["fp"]}/{flags["fn"]}/{flags["tn"]}。')
        for cls,label in CLASSES.items():
            total=0;observed=[];clip_gt=collections.Counter()
            for row,p in zip(rows,group):
                n,items=matches(row['gt'],p['p'],cls)
                total+=n;observed.extend(items)
                if n:clip_gt[row['clip']]+=n
            base=metrics(total,observed,THRESH[cls]);floor=metrics(total,observed,.2)
            actual[label]=dict(base=base,floor_020=floor,clip_gt_counts=sorted(clip_gt.values(),reverse=True))
            print(side,label,base['tp'],base['fp'],base['fn'],base['prec_pct'],base['rec_pct'],'floor',floor['tp'],floor['fp'],'clips',actual[label]['clip_gt_counts'])
            if cls==2:
                lines.append(f'{side} 黑块：按原 0.28 阈值，TP/FP/FN={base["tp"]}/{base["fp"]}/{base["fn"]}。即使使用所有 0.20 以上候选也只到 {floor["tp"]}/{floor["fp"]}/{floor["fn"]}；仅探索，不改阈值。')
                lines.append(f'黑块标注依各视频数量（降序）：{actual[label]["clip_gt_counts"]}，不能视作独立多场地验证。')
        result[side]=dict(flags=flags,metrics=actual)
    if len(result)==2 and (where/'results.json').exists():
        main=json.loads((where/'results.json').read_text(encoding='utf8'))
        for side,record in result.items():
            for name,m in record['metrics'].items():
                a=main['score'][name][str(side)];b=m['base']
                assert all(a[k]==b[k] for k in ('tp','fp','fn')) and a['precision']==b['prec_pct'] and a['recall']==b['rec_pct']
        lines.append('两套匹配计数完全一致。')
        (where/'09 分组复核.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
        (where/'09 分组复核.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
    return result
if __name__=='__main__':
    folder=max((ROOT/'pi05').glob('sizes09_*'),key=lambda p:p.name,default=None)
    if folder:audit(folder)
