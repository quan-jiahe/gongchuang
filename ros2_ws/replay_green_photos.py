"""Recheck original PNGs and replay archived Pi boxes without camera or servo I/O."""
import argparse
import base64
from collections import Counter
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

import green_samples as gs
from range_order import estimate, tied

ROOT=Path(__file__).resolve().parent
PACKS={'A':'green_calibration.zip','C':'green-H2-50-20261230-183658-362709.zip',
       'D':'green-H2-50-20261230-191625-510892.zip'}


def truth(key):
    path={'A':'green50.csv','C':'green50_repeat.csv','D':'records/green50-191625/truth.csv'}[key]
    with (ROOT/path).open(encoding='utf-8-sig') as f:
        return {r['id']:r for r in csv.DictReader(f)}


def verify(key,tag,doc,reference):
    """Single-block archives have blank truth cells. Check the matched batch first."""
    frames=doc['frames']
    if doc['size']!=[640,480] or len(frames)!=7 or not 0<=doc['selected_index']<7:
        raise ValueError(tag+' invalid burst')
    samples=doc['samples'] if key=='C' else [doc['sample']]
    if any((p['h1'],p['h2'])!=(120,50) for p in samples):
        raise ValueError(tag+' pose')
    for p in samples:
        ref=reference[p['id']]
        if key=='A':
            for field,saved in (('bottom_y','bottom_y_7'),(ref['edge']+'_u','u_7')):
                if [f['pixels'][field] for f in frames]!=list(map(int,ref[saved].split())):
                    raise ValueError(tag+' mismatched seven-frame pixels')
        if key=='C' and any(str(p[k])!=v for k,v in ref.items()):
            raise ValueError(tag+' mismatched row')
    return [int(reference[p['id']]['forward_cm']) for p in samples]


def selected_points(image,frame,doc):
    if 'samples' in doc:
        points=gs.row_points(image,frame,[r['right_cm'] for r in doc['samples']])
        recorded=frame['points']
    else:
        points=[gs.pixels(image,frame)[0]]
        recorded=[frame['pixels']]
    if len(points)!=len(recorded) or any(
        a[k]!=b[k] for a,b in zip(points,recorded) for k in ('L_u','R_u','bottom_y')):
        raise ValueError('Saved PNG and selected contour do not match')
    return points


def replay(frame):
    boxes=[b for b in frame['boxes']
           if b['confidence']>={'danger':.2,'black':.28}.get(b['kind'],.4)]
    info=estimate(boxes,640,480,50,0,.04)
    scan=estimate(boxes,640,480,None,0,.04)
    return dict(boxes=boxes,order=info,scan=scan)


def compare_photos(observations):
    # Each tuple represents one real contour. Never mix different camera returns.
    counts=Counter()
    for a,b in combinations(observations,2):
        if a['pack']!=b['pack'] or a['depth']==b['depth']:
            continue
        near,far=sorted((a,b),key=lambda p:p['depth'])
        delta=near['bottom']-far['bottom']
        counts['tie' if tied(delta,near['height'],far['height']) else
               'correct' if delta>0 else 'reversed']+=1
    return dict(counts)


def run(source,out):
    out.mkdir(parents=True,exist_ok=True)
    gallery,rows,contacts,detected=[],[],[],[]
    frame_counts,same,groups,hints=Counter(),Counter(),Counter(),Counter()
    hashes={}
    for key,name in PACKS.items():
        reference=truth(key)
        path=source/name
        hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        with zipfile.ZipFile(path) as archive:
            tags=sorted({k.split('_')[0] for k in reference})
            for tag in tags:
                doc=json.loads(archive.read(tag+'.json'))
                depths=verify(key,tag,doc,reference)
                if len(set(depths))!=1:
                    raise ValueError('Expected one depth per exposure')
                depth=depths[0]
                raw=archive.read(tag+'.png')
                if key=='D' and raw!=(ROOT/'records/green50-191625'/(tag+'.png')).read_bytes():
                    raise ValueError(tag+' 19:16 image mismatch')
                image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                if image.shape!=(480,640,3):
                    raise ValueError('Wrong camera format')
                pick=doc['selected_index']
                chosen=doc['frames'][pick]
                points=selected_points(image,chosen,doc)
                curves=[p['contour'] for p in points] if key=='C' else [chosen['contour']]
                clipped=any(p['pixel_status']=='CLIPPED' for p in points)
                for p,c in zip(points,curves):
                    if p['pixel_status']!='CLIPPED':
                        contacts.append(dict(pack=key,tag=tag,depth=depth,bottom=p['bottom_y'],
                                             height=cv2.boundingRect(np.array(c,np.int32))[3]))
                verdicts=Counter()
                for i,frame in enumerate(doc['frames']):
                    result=replay(frame)
                    order=result['order']
                    items=order['items']
                    greens=[q for q in items if q['kind']=='green']
                    alarms=sum(b['kind']=='danger' for b in result['boxes'])
                    conflict=any(s['reason']=='danger_conflict' for s in order['skipped'])
                    if clipped:
                        status='edge' if not items else 'edge_leak'
                    elif alarms:
                        status='conflict' if conflict else 'danger'
                    elif len(greens)!=len(points):
                        status='missing'
                    elif len({q['rank'] for q in greens})>1:
                        status='split'
                    elif any(q['band']!=('near' if depth<=30 else 'mid' if depth==35 else 'far')
                             for q in greens):
                        status='band_error'
                    else:
                        status='ok'
                    if i==pick and not clipped:
                        for q in greens:
                            _,top,_,bottom=result['boxes'][q['box_index']]['xyxy']
                            detected.append(dict(pack=key,tag=tag,depth=depth,bottom=bottom,height=bottom-top))
                    if len(points)>1:
                        same[status]+=1
                    if alarms and order['search_groups']:
                        raise ValueError('Unexpected search target with co-located danger')
                    if not clipped:
                        for q in greens:
                            groups[depth,q['band']]+=1
                        if len(points)==1:
                            scan=result['scan']['items']
                            hint=scan[0]['size_hint'] if status=='ok' else status
                            hints[depth,hint or 'unknown']+=1
                    frame_counts[status]+=1
                    verdicts[status]+=1
                    rows.append(dict(pack=key,tag=tag,index=i,photo=i==pick,truth_cm=depth,
                                     status=status,**result))
                gallery.append(dict(pack=key,tag=tag,truth=depth,pick=pick,counts=verdicts,
                                    states=[r['status'] for r in rows[-len(doc['frames']):]],
                                    points=[[p['C_u'],p['bottom_y']] for p in points],
                                    frame=rows[-len(doc['frames'])+pick],
                                    png=base64.b64encode(raw).decode('ascii')))
    stats=dict(photos=len(gallery),frames=len(rows),frame_status=frame_counts,same_depth_frames=same,
               detected_contacts=len(detected),selected_yolo_pairs=compare_photos(detected),
               contours=len(contacts),cross_photo_pairs=compare_photos(contacts),
               green_bands=sorted([d,k,v] for (d,k),v in groups.items()),
               isolated_scan=sorted([d,k,v] for (d,k),v in hints.items()),sha256=hashes)
    (out/'summary.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    (out/'frames.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows),encoding='utf8')
    template=(ROOT/'green_photos.html.in').read_text(encoding='utf8')
    (out/'index.html').write_text(template.replace('__GALLERY__',json.dumps(gallery).replace('</','<\\/'))
                                 .replace('__STATS__',json.dumps(stats)),encoding='utf8')
    print(json.dumps(stats,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=Path.home()/'Desktop')
    parser.add_argument('--out',type=Path,default=ROOT/'records/green-photos')
    args=parser.parse_args()
    run(args.source,args.out)
