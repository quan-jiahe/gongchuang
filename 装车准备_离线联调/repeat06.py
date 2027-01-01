"""Audit the repeated board run separately: same images, same predictions, same telemetry?"""
from pathlib import Path
import hashlib,json,statistics
from accuracy import ROOT
from pi_summary import summarize
def check(folder):
    first=ROOT/'pi05'/'compare_20261213_223224_196021'
    assert first!=folder
    doc=json.loads((folder/'compare.json').read_text(encoding='utf8'))
    assert doc['completed'] and int((folder/'ssh_exit.txt').read_text())==0
    p=doc['perf'];assert set(p)=={'base','fast','lut','split'} and all(len(rows)==3 for rows in p.values())
    allrows=sum(p.values(),[])
    ok=all(x['mode']==[640.,480.,120.,1.,'MJPG'] and x['flags']==['0x0','0x0'] and x['frames']==180 and not x['skipped'] for x in allrows)
    n=max(x['mean_instances'] for x in allrows);peak=max(t for x in allrows for t in x['temp'])
    def hashfile(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    same=hashfile(first/'matched.jsonl')==hashfile(folder/'matched.jsonl')
    print('same predictions and metadata',same,'matched observation conditions',ok,'max mean instances',n,'max temp',peak)
    summarize(folder)
    out=folder/'06 结果摘要.txt'
    fresh=out.read_text(encoding='utf-8-sig')
    if same:
        audit=json.loads((first/'06_wire_audit.json').read_text(encoding='utf8'))
        assert audit['result']['diff']==doc['verification']['unequal_reports']
        (folder/'06_wire_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
        fresh+='\n与首轮 2,560 张标注和两种实测检测框的本地记录逐字节一致；报文差异明细也适用。24 帧中 54 对仅 X，6 对仅 Y，各差 1 像素。按同类同分配对后最大坐标差 6.33 px，按原数组顺序相减的 261.33 px 不代表定位偏差。'
    fresh+=f'\n十二个计时组相机模式与监控条件一致：{ok}；各组平均实例数最高 {n}，最高板温 {peak}℃。'
    if n==0:fresh+='该轮为空场基线，不能代表密集物块或实车；勿与 05 场景绝对速度直接相减。'
    out.write_text(fresh,encoding='utf-8-sig')
if __name__=='__main__':check(ROOT/'pi05'/'compare_20261213_224343_395322')
