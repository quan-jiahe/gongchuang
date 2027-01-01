"""All output is on the user's Windows computer, not the Pi. Median repeated trials."""
from pathlib import Path
from statistics import median
import json,sys
from accuracy import ROOT
def latest():
    return max((p for p in (ROOT/'pi05').glob('compare_*') if (p/'compare.json').exists()),key=lambda p:p.stat().st_mtime_ns)
def summarize(d):
    doc=json.loads((d/'compare.json').read_text(encoding='utf8'))
    v=doc['verification'];perf=doc['perf']
    eq=not any(v['unequal_inputs']) and not any(v[k] for k in ('count_changed','class_changed','danger_flag_delta','unequal_reports'))
    lines=['Pi 5｜06 现场摄像头 × 原验证集｜只对比，未改正式服务',
          f'完整结束：{doc["completed"]}；三种候选与原输入逐元素不同帧数：{v["unequal_inputs"]}。',
          f'实际模型 {v["images"]} 张，框数变化 {v["count_changed"]} 帧、类别顺序变化 {v["class_changed"]} 帧、按数组顺序最大坐标差 {v["box_delta"]:.7f}px。',
          f'双队×三模式：{v["total_reports"]} 对报告，{v["unequal_reports"]} 对不同，危险位差异 {v["danger_flag_delta"]}。',
          '一对一 IoU ≥ 0.50。下表是检测层面，非送达率；P 精确率，R 召回率。']
    for a,b in zip(doc['p'],doc['q']):
        name={'green':'普通','black':'核心','orange':'伤员','danger':'危险'}[a['label']]
        q=a['all']['base'];w=b['all']['base'];eq &= q==w
        lines.append(f'{name} 阈值{q["threshold"]}：原版 TP/FP/FN={q["tp"]}/{q["fp"]}/{q["fn"]}，P/R={q["prec_pct"]}%/{q["rec_pct"]}%；候选 {w["tp"]}/{w["fp"]}/{w["fn"]}。')
    if not perf:lines+=['本次未返回速度行，不能把 05 的数值当作 06 的结果。按数组序号比较坐标会受并列分数排序影响，须查 06_wire_audit.json。']
    else:lines+=['速度：固定 640×480 MJPG，测从开始读帧到报文完成，不含曝光或实际串口；各项取 3 轮中位。']
    metrics={}
    for k,rows in perf.items():
        if not rows:continue
        fps=median(r['fps'] for r in rows)
        ps=[median(r['read_begin_to_report_ms'][x] for r in rows) for x in range(2)]
        rec=[median(r['received_to_report_ms'][x] for r in rows) for x in range(2)]
        infer=median(r['infer_only_ms'][0] for r in rows)
        metrics[k]=(fps,ps[1])
        eq &= len(rows)==3 and all(r['mode']==rows[0]['mode'] and r['frames']==180 and r['flags']==['0x0','0x0'] for r in rows)
        lines.append(f'{k}：{fps:.2f} FPS；最慢滚动秒 {min(r["min_rolling_1s"] for r in rows)}；应用 P50/P95 {ps[0]:.2f}/{ps[1]:.2f} ms；收到图后 {rec[0]:.2f}/{rec[1]:.2f}；纯推理中位 {infer:.2f} ms；三轮 FPS '+', '.join(str(r['fps']) for r in rows))
    if metrics:
        best=max(metrics,key=lambda k:metrics[k][0]);original=metrics['base'][0]
        eq &= best!='base' and metrics[best][0]>=1.02*original and metrics[best][1]<=metrics['base'][1] and len(metrics)==4 and doc['completed']
        lines.append(f'中位 FPS 最高为 {best}，较本次原版 {100*(metrics[best][0]/original-1):+.2f}%。')
        lines.append('满足试用门槛。仍需新场景、多目标与上车观测。' if eq else '未通过无差异试用门槛，不替换。')
    lines+=['5 段验证录像中黑块高度集中，不足以证明现场泛化。报告只证明已测工况；结果不意味着准确率提高、车可直接启动或不存在其他优化。']
    summary='\n'.join(lines)
    (d/'06 结果摘要.txt').write_text(summary,encoding='utf-8-sig');print(summary)
if __name__=='__main__':summarize(latest())
