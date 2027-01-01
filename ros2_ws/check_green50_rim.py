"""Windows offline check of interpolated rim alignment. Does not write calibration."""
import csv
import json
import cv2
import numpy as np

from green50_2d import (Gauge2D, MODEL, ROOT, RIMS, interpolate_rim, matrix,
                        project, rim_height, rim_profile)


def main():
    gauge=Gauge2D()
    data={key:[] for key in RIMS}
    for p in json.loads(MODEL.read_text(encoding='utf8'))['points']:
        if p['use'] and p['status']!='CLIPPED':
            key='A' if p['id'].startswith('G') else 'B'
            data[key].append((p['id'],*p['raw_uv'],p['right'],p['forward']))
    folder=ROOT/'records/green50-191625'
    for key,path,columns in [
        ('C',ROOT/'green50_repeat.csv',('right_cm','forward_cm')),
        ('D',folder/'diagnostic.csv',('truth_right_cm','truth_forward_cm'))]:
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                data[key].append((r['id'],*[float(r[k]) for k in ('edge_u','bottom_y',*columns)]))
    for tag,u,v,x,y in data['D']:
        raw=(folder/(tag+'.png')).read_bytes()
        image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        height=rim_height(rim_profile(image))
        xy=gauge.locate(u,v,height)
        print(f'{tag} one PNG only, V={height:.2f}, xy={xy.round(2)}')

    # A and B are the only interior anchors. Exclude their pixel/ground
    # pairs from each respective homography, and their own alignment from
    # interpolation. Other alignments still use the original B image axes.
    errors=[]
    total=0
    for omitted in ('A','B'):
        remaining={k:t for k,t in gauge.transforms.items() if k!=omitted}
        transform=interpolate_rim(RIMS[omitted][0],remaining)
        train=[]
        for key,t in remaining.items():
            for _,u,v,x,y in data[key]:
                a,b=[u,v,1]@t
                train.append(dict(u=a,v=b,right=x,forward=y))
        H=matrix(train)
        hull=cv2.convexHull(np.array([(p['u'],p['v']) for p in train],np.float32))
        fold=[]
        for tag,u,v,x,y in data[omitted]:
            if not 15<=y<=50:
                continue
            total+=1
            uv=[u,v,1]@transform
            if cv2.pointPolygonTest(hull,tuple(uv),True)<-1:
                print(omitted,tag,'outside training hull')
                continue
            error=np.linalg.norm(project(H,*uv)-[x,y])
            fold.append(error)
            print(omitted,tag,f'{error:.3f} cm')
        print(f'Hold out {omitted}: n={len(fold)}, mean={np.mean(fold):.3f} cm')
        errors.extend(fold)
    print(f'In hull {len(errors)}/{total}, mean={np.mean(errors):.3f} cm, max={max(errors):.3f} cm')


if __name__=='__main__':
    main()
