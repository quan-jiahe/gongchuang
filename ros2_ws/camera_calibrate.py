"""Calibrate the same 640x480 MJPG camera used by the detector. No serial I/O."""
from datetime import datetime
import json
from pathlib import Path
import sys

import cv2
import numpy as np

SIZE=(640,480)
PATTERN=(9,6)
SQUARE_MM=20.
MIN_VIEWS=16
OBJECT=np.zeros((PATTERN[0]*PATTERN[1],3),np.float32)
OBJECT[:,:2]=np.mgrid[:9,:6].T.reshape(-1,2)*SQUARE_MM


def corners(image):
    if image is None or image.shape!=(480,640,3):
        raise ValueError('需要原始 640x480 图像')
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    ok,pts=cv2.findChessboardCorners(gray,PATTERN,
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
    if not ok:
        return None
    pts=cv2.cornerSubPix(gray,pts.reshape(-1,1,2),(4,4),(-1,-1),
                         (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,.01))
    return pts.reshape(-1,2)


def accept(pts,views):
    if pts is None:
        return 'Show full board'
    if np.any(pts<6) or np.any(pts>np.array(SIZE)-7):
        return 'Move away from edge'
    if cv2.contourArea(cv2.convexHull(pts))<.04*np.prod(SIZE):
        return 'Move closer'
    for old in views:
        if min(np.linalg.norm(pts-q,axis=1).mean() for q in (old,old[::-1]))<12:
            return 'Move or tilt board'
    return 'Ready'


def fit(views):
    """Reserve every fourth view to check K,D with separately estimated poses."""
    if len(views)<MIN_VIEWS:
        raise ValueError(f'至少需要 {MIN_VIEWS} 张有效照片，当前 {len(views)} 张')
    train=[p for i,p in enumerate(views) if i%4!=3]
    check=views[3::4]
    all_pts=np.vstack(train)
    if np.any(np.ptp(all_pts,axis=0)<np.array(SIZE)*.65):
        raise ValueError('覆盖范围不足，请移动棋盘到画面四周再补拍')
    rms,K,D,rotations,_=cv2.calibrateCamera([OBJECT]*len(train),train,SIZE,None,None)
    if (not np.isfinite(K).all() or not np.isfinite(D).all() or not np.isfinite(rms)
            or not (0<K[0,2]<640 and 0<K[1,2]<480 and 0<K[0,0] and 0<K[1,1])):
        raise ValueError('内参异常，请补拍不同倾角的照片')
    normals=np.array([cv2.Rodrigues(r)[0][:,2] for r in rotations])
    if min(np.ptp(normals[:,:2],axis=0))<.25:
        raise ValueError('请分别左右倾斜、前后倾斜棋盘，再补拍')
    errors=[]
    for points in check:
        ok,r,t=cv2.solvePnP(OBJECT,points,K,D)
        if not ok:
            raise ValueError('验证图无法估计姿态')
        xy=cv2.projectPoints(OBJECT,r,t,K,D)[0].reshape(-1,2)
        errors.append(float(np.sqrt(np.mean(np.sum((xy-points)**2,axis=1)))))
    # Pixel quality gates for preview use, not guarantees of ground accuracy.
    if rms>1 or not np.isfinite(errors).all() or max(errors)>1.5:
        raise ValueError(f'重投影偏差较大，拟合 RMS {rms:.2f}，验证最大 RMS {max(errors):.2f} px')
    return dict(size=list(SIZE),pattern=list(PATTERN),square_mm=SQUARE_MM,
                K=K.tolist(),D=D.ravel().tolist(),fit_count=len(train),
                fit_rms_px=rms,check_rms_px=errors)


def capture(folder):
    import fcntl
    sys.path.insert(0,str(Path.home()/'.local/share/b3-480-window'))
    import b3_480_window as adapter
    with (adapter.HERE/'camera.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('请先退出其他相机窗口')
        cam=adapter.camera()
        try:
            folder.mkdir(parents=True)
            views=[]
            print('采集目录',folder,'回车保存，Q 结束并计算。建议拍 20 至 24 张。',flush=True)
            while True:
                ok,im=cam.read()
                if not ok:
                    raise RuntimeError('相机读取失败')
                pts=corners(im)
                state=accept(pts,views)
                preview=im.copy()
                if pts is not None:
                    cv2.drawChessboardCorners(preview,PATTERN,pts.reshape(-1,1,2),True)
                cv2.rectangle(preview,(0,0),(639,27),(32,32,32),-1)
                cv2.putText(preview,f'{len(views)} saved   {state}    Enter: save   Q: fit',
                            (7,19),0,.51,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow('B3 camera calibration',preview)
                key=cv2.waitKey(10)&255
                if key in (27,81,113):
                    return views
                if key in (10,13,32) and state=='Ready':
                    path=folder/f'board-{len(views)+1:03}.png'
                    if not cv2.imwrite(str(path),im):
                        raise RuntimeError('原图保存失败')
                    views.append(pts)
                    print(path.name,flush=True)
        finally:
            cam.release()
            cv2.destroyAllWindows()


def main():
    if len(sys.argv)>2:
        raise SystemExit('bash b3 camera-calibrate [图片目录]')
    if len(sys.argv)==2:
        folder=Path(sys.argv[1]).resolve()
        views=[]
        for path in sorted(folder.glob('board-*.png')):
            pts=corners(cv2.imdecode(np.fromfile(path,np.uint8),1))
            if accept(pts,views)=='Ready':
                views.append(pts)
    else:
        folder=Path(__file__).resolve().parent/'camera_samples'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        views=capture(folder)
    result=fit(views)
    path=folder/'camera_intrinsics.json'
    if path.exists():
        path=folder/datetime.now().strftime('camera_intrinsics-%Y%m%d-%H%M%S-%f.json')
    with path.open('x',encoding='utf8') as output:
        json.dump(result,output,indent=2,allow_nan=False)
    print('B3_INTRINSICS_OK',path,'fit RMS',result['fit_rms_px'],'check RMS',result['check_rms_px'])
    print(f'B3_INTRINSICS="{path}" bash b3 vision scan')


if __name__=='__main__':
    try:
        main()
    except (ValueError,cv2.error) as exc:
        raise SystemExit(str(exc))
