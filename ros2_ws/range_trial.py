"""Stationary, two-object front/back test. Never send motor or servo commands."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import zipfile

from range_order import KINDS

WARMUP=2.
DURATION=10.


def classify(order, boxes, expected, kinds):
    """Identify two separated objects by image side, independently of rank."""
    if order['status'] in ('stale','unsupported'):
        return order['status']
    if len(boxes)!=2:
        return 'missing' if len(boxes)<2 else 'extra'
    if len(order['items'])!=2:
        return 'skipped'
    left,right=sorted(order['items'],key=lambda p:p['offset_px'])
    if left['offset_px']>=-12 or right['offset_px']<=12:
        return 'ambiguous'
    if (left['kind'],right['kind'])!=kinds:
        return 'class_mismatch'
    if left['rank']==right['rank']:
        return 'tied'
    nearer='left' if left['rank']<right['rank'] else 'right'
    if expected=='same':
        return 'split'
    return 'correct' if nearer==expected else 'reversed'


class Trial:
    def __init__(self,expected,preset,kinds):
        self.expected=expected
        self.preset=preset
        self.kinds=tuple(kinds)
        self.start=None
        self.rows=[]
        self.samples={}
        self.counts=Counter()
        self.complete=False

    def add(self,now,image,packet):
        if self.start is None:
            self.start=now+WARMUP
        elapsed=now-self.start
        if elapsed<0:
            return f'Warmup {-elapsed:.1f} s'
        if elapsed>=DURATION:
            self.complete=True
            return None
        order=packet['range_order']
        boxes=packet['boxes']
        status=classify(order,boxes,self.expected,self.kinds)
        self.counts[status]+=1
        row=dict(frame=len(self.rows),elapsed_s=round(elapsed,4),status=status,
                 boxes=boxes,order=order,detector_fps=packet['detector_fps'],
                 age_ms=packet['read_to_result_ms'])
        if 'local_map50' in packet:
            row['map_status']=packet['local_map50']['status']
            row['rim_y']=packet['local_map50']['rim_y']
            row['black_cv_ms']=packet['black_cv_ms']
        if self.counts[status]==1:
            # Bounded sample set. Defer JPEG encoding and all disk I/O until exit.
            row['sample']=f"{status}-{len(self.rows):04}.jpg"
            self.samples[row['sample']]=image.copy()
        self.rows.append(row)
        return f"Test {self.expected}   {DURATION-elapsed:.1f} s   {status}"

    def save(self,destination):
        import cv2
        duration=DURATION if self.complete else None
        hits=self.counts['tied' if self.expected=='same' else 'correct']
        report=dict(expected=self.expected,left_to_right=self.kinds,preset=self.preset,
                    complete=self.complete,seconds=duration,frames=len(self.rows),
                    preview_fps=round(len(self.rows)/duration,2) if duration else None,
                    counts=dict(self.counts),all_frame_hit_fraction=round(hits/len(self.rows),4)
                    if self.rows else None)
        path=destination/datetime.now().strftime('B3-range-%Y%m%d-%H%M%S-%f.zip')
        with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as out:
            out.writestr('summary.json',json.dumps(report,indent=2,allow_nan=False))
            out.writestr('frames.jsonl',''.join(json.dumps(r,allow_nan=False)+'\n' for r in self.rows))
            for name,image in self.samples.items():
                ok,jpg=cv2.imencode('.jpg',image)
                if not ok:
                    raise RuntimeError('样本图编码失败')
                out.writestr(name,jpg.tobytes())
        print('B3_RANGE_TEST',json.dumps(report),path,flush=True)
        return path


def parse(args):
    parser=argparse.ArgumentParser(prog='bash b3 range-test')
    parser.add_argument('nearer',choices=['left','right','same'])
    parser.add_argument('preset',nargs='?',default='scan',choices=['scan','20','50','90'])
    parser.add_argument('kinds',nargs='*',help='left and right kinds, default green green')
    options=parser.parse_args(args)
    pair=options.kinds or ['green','green']
    if len(pair)!=2 or not all(k in KINDS for k in pair):
        parser.error('请按画面左、右顺序给出两种类别，支持 green、black、orange、danger')
    return Trial(options.nearer,options.preset,pair)
