"""Recombine recorded green bottom rows within each 50-degree return pose.

The logs have no simultaneous multi-depth ground truth. Synthetic boxes only
test bottom-row ordering, not detection, occlusion or moving-camera accuracy.
"""
import csv
from itertools import combinations
from pathlib import Path
from collections import Counter

from range_order import estimate

ROOT=Path(__file__).resolve().parent


def samples():
    for file,depth,pixel in (
        ('green50.csv','forward_cm','bottom_y_px'),
        ('green50_rows.csv','forward_cm','bottom_y'),
        ('green50_repeat.csv','forward_cm','bottom_y'),
        ('records/green50-191625/diagnostic.csv','truth_forward_cm','bottom_y')
    ):
        with (ROOT/file).open(encoding='utf-8-sig') as stream:
            yield [(int(float(r[depth])),int(float(r[pixel]))) for r in csv.DictReader(stream)
                   if r.get('pixel_status')!='CLIPPED']


def replay():
    pairs,bands=Counter(),Counter()
    for rows in samples():
        for distance,y in rows:
            box=dict(kind='green',xyxy=[100,y-32,132,y])
            bands[distance,estimate([box],640,480,50,1.,1.04)['items'][0]['band']]+=1
        for (d1,y1),(d2,y2) in combinations(rows,2):
            boxes=[dict(kind='green',xyxy=[x,y-32,x+32,y]) for x,y in ((100,y1),(320,y2))]
            groups=estimate(boxes,640,480,None,1.,1.04)['search_groups']
            if d1==d2:
                pairs['same_tied' if len(groups)==1 else 'same_split']+=1
            elif len(groups)==1:
                pairs['tied']+=1
            elif groups[0]==[int(d1>d2)]:
                pairs['correct']+=1
            else:
                pairs['reversed']+=1
    print('50 deg green rows, recombined pairs only',dict(pairs))
    print('bands by true mat cm',sorted(bands.items()))
    if pairs['reversed'] or not pairs['correct']:
        raise SystemExit('Check forward order')


if __name__=='__main__':
    replay()
