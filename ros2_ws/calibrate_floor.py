"""Windows offline fit. CSV columns pose,u,v,forward_m,left_m,split."""
import csv
import json
from pathlib import Path
import sys
import cv2
import numpy as np


def fit(rows):
    out={'source':'measured','size':[640,480]}
    for pose in ('90','0'):
        def group(name):
            return np.array([[float(r[k]) for k in ('u','v','forward_m','left_m')]
                             for r in rows if r['pose']==pose and r['split']==name],dtype=float)
        train,test=group('fit'),group('check')
        if len(train)<6 or len(test)<3:
            raise ValueError(f'H2 {pose}° 至少 6 个拟合点和 3 个独立验证点')
        pts=np.vstack((train,test))
        if (not np.isfinite(pts).all() or np.any(pts[:,:2]<0) or np.any(pts[:,:2]>=[640,480])
                or np.any(pts[:,2]<=0) or len(np.unique(pts[:,:2],axis=0))!=len(pts)):
            raise ValueError('重复或无效标定点')
        matrix,_=cv2.findHomography(train[:,:2],train[:,2:],0)
        hull=cv2.convexHull(train[:,:2].astype('float32'))
        if matrix is None or np.linalg.matrix_rank(matrix)<3 or any(
                cv2.pointPolygonTest(hull,tuple(map(float,p)),False)<0 for p in test[:,:2]):
            raise ValueError('标定退化或验证点在拟合区域外')
        pred=cv2.perspectiveTransform(pts[:,:2].copy().reshape(-1,1,2),matrix)[:,0,:]
        err=np.linalg.norm(pred-pts[:,2:],axis=1)
        if not np.isfinite(err).all() or max(err)>.04:
            raise ValueError(f'H2 {pose}° 地面投影误差超过 4 cm')
        out[pose]=dict(matrix=matrix.flatten().tolist(),hull=hull[:,0,:].tolist(),
                       check_max_m=float(max(err[len(train):])))
    return out


if __name__=='__main__':
    with open(sys.argv[1],encoding='utf-8-sig') as f:
        result=fit(list(csv.DictReader(f)))
    Path('floor.json').write_text(json.dumps(result,indent=2),encoding='utf8')
