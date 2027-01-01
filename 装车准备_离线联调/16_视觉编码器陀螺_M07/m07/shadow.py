"""Replay strictly typed offline sensor packets. No hardware transport."""
from dataclasses import asdict
from pathlib import Path
from collections import Counter
import argparse,json
from .configuration import load,TEMPLATE,missing
from .contracts import Output
from .sensors import record
from .fsm import Review

def replay(lines,log,cfg):
    engine=Review(cfg);counts=Counter()
    for n,line in enumerate(lines,1):
        try:
            obs=record(json.loads(line))
            verdict=engine.tick(obs)
        except (ValueError,TypeError,KeyError,AttributeError) as exc:
            verdict=engine.halt("输入格式："+str(exc))
        if verdict.output!=Output():raise RuntimeError("离线端禁止任何控制输出")
        counts[verdict.stage]+=1
        log.write(json.dumps({"row":n,**asdict(verdict)},ensure_ascii=False,allow_nan=False)+"\n")
        if verdict.stage=="STOPPED":break
    return counts

def main():
    p=argparse.ArgumentParser(description="仅离线评估。输入为留档多框与传感器时间戳，不是串口。")
    p.add_argument("input",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("--config",type=Path,default=TEMPLATE)
    args=p.parse_args()
    cfg=load(args.config)
    print("标定空项：",list(missing(cfg)))
    with args.input.open("r",encoding="utf-8-sig")as f,args.report.open("x",encoding="utf8")as out:
        counts=replay(f,out,cfg)
    print("已处理：",dict(counts),"；物理命令：0。")
    if counts["STOPPED"] or not counts:return 2
    return 0
if __name__=="__main__":raise SystemExit(main())
