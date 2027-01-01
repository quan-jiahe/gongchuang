"""Stationary green-block survey. Camera only, no serial access."""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import zipfile

BURST = 7
FIELDS = ('id', 'time', 'h1', 'h2', 'status', 'single_frames', 'confidence',
          'u', 'v', 'width_px', 'height_px', 'pixel_status','area_px','bottom_y',
          'L_u','L_v','C_u','C_v','R_u','R_v','reference','forward_cm','left_cm','phone_photo')
HSV=((34,45,30),(92,255,255))
PLAN=((30,(-15,-5,5,15)),(30,(-10,10)),(50,(-15,-5,5,15)))


def pixels(image,frame):
    import cv2
    import numpy as np
    mask=cv2.inRange(cv2.cvtColor(image,cv2.COLOR_BGR2HSV),*HSV)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    ids=[i for i in range(1,len(stats)) if stats[i,4]>=30]
    if not ids:
        return dict(pixel_status='MISS'),None
    targets=green(frame)
    if len(targets)==1:
        l,t,r,b=targets[0]['xyxy']
        def overlap(i):
            x,y,w,h,_=map(int,stats[i])
            area=max(0,min(x+w,r)-max(x,l))*max(0,min(y+h,b)-max(y,t))
            return area/max(1,w*h+(r-l)*(b-t)-area)
        i=max(ids,key=overlap)
        status='MATCH' if overlap(i)>=.25 else 'CHECK'
    else:
        i=max(ids,key=lambda j:stats[j,4])
        status='HSV_ONLY' if not targets and len(ids)==1 else 'CHECK'
    return component(image,labels,stats,i,status)


def component(image,labels,stats,i,status):
    import cv2
    import numpy as np
    x,y,w,h,area=map(int,stats[i])
    if x==0 or y==0 or x+w==image.shape[1] or y+h==image.shape[0]:
        status='CLIPPED'
    crop=np.uint8(labels[y:y+h,x:x+w]==i)
    contours=cv2.findContours(crop,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
    contour=max(contours,key=cv2.contourArea)+np.array([x,y],np.int32)
    bottom=y+h-1-np.argmax(crop[::-1],axis=0)
    values=dict(pixel_status=status,area_px=area,bottom_y=y+h-1)
    for name,j in [('L',0),('C',(w-1)//2),('R',w-1)]:
        values[name+'_u']=x+j
        values[name+'_v']=int(bottom[j])
    return values,contour


def row_points(image,frame,offsets):
    """Require the entire isolated row before assigning measured coordinates."""
    import cv2
    import numpy as np
    mask=cv2.inRange(cv2.cvtColor(image,cv2.COLOR_BGR2HSV),*HSV)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    ids=sorted((i for i in range(1,len(stats)) if stats[i,4]>=60),
               key=lambda i:stats[i,0])
    if len(ids)!=len(offsets):
        return []
    points=[]
    for i,offset in zip(ids,offsets):
        x,y,w,h,_=map(int,stats[i])
        if (w<7 or h<7 or not .4<=w/h<=2 or
                (points and x-points[-1]['R_u']<3)):
            return []
        match=any(x<=(b['xyxy'][0]+b['xyxy'][2])/2<x+w and
                  y<=(b['xyxy'][1]+b['xyxy'][3])/2<y+h for b in green(frame))
        point,c=component(image,labels,stats,i,'MATCH' if match else 'HSV_ONLY')
        if point['pixel_status']=='CLIPPED':
            return []
        ref='R' if offset<0 else 'L'
        point.update(reference=ref,right_cm=offset,edge_u=point[ref+'_u'],
                     contour=c.reshape(-1,2).tolist())
        points.append(point)
    if not points[len(points)//2-1]['R_u']<298<points[len(points)//2]['L_u']:
        return []
    if max(p['bottom_y'] for p in points)-min(p['bottom_y'] for p in points)>24:
        return []
    return points


def save_row(folder,number,images,frames):
    import cv2
    forward,offsets=PLAN[number-1]
    good=[i for i,f in enumerate(frames) if len(f['points'])==len(offsets)]
    if len(good)<5:
        return False
    def coords(i):
        return [v for p in frames[i]['points'] for v in (p['edge_u'],p['bottom_y'])]
    middle=[statistics.median(values) for values in zip(*(coords(i) for i in good))]
    def error(i):
        return max(abs(a-b) for a,b in zip(coords(i),middle))
    stable=[i for i in good if error(i)<=5]
    if len(stable)<5:
        return False
    selected=min(stable,key=error)
    tag=f'ROW{number:02d}'
    rows=[]
    for j,offset in enumerate(offsets):
        rows.append(dict(id=f'{tag}_{j+1}',h1=120,h2=50,forward_cm=forward,right_cm=offset,
                         reference='R' if offset<0 else 'L',
                         edge_u=statistics.median(frames[i]['points'][j]['edge_u'] for i in stable),
                         bottom_y=statistics.median(frames[i]['points'][j]['bottom_y'] for i in stable),
                         stable_frames=len(stable),
                         matched_frames=sum(frames[i]['points'][j]['pixel_status']=='MATCH' for i in stable)))
    ok,png=cv2.imencode('.png',images[selected])
    if not ok:
        raise RuntimeError('PNG 编码失败')
    with (folder/(tag+'.png')).open('xb') as out:
        out.write(png.tobytes())
    with (folder/(tag+'.json')).open('x',encoding='utf8') as out:
        json.dump(dict(samples=rows,selected_index=selected,stable_indices=stable,
                       size=[640,480],hsv=HSV,frames=frames),out,allow_nan=False)
    with (folder/'points.csv').open('a',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        if number==1:
            writer.writeheader()
        writer.writerows(rows)
    return True


def multi_collect(cam,det,adapter,folder):
    import cv2
    title='B3 Green Row | Enter: save   Q: finish'
    cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
    for number,(forward,offsets) in enumerate(PLAN,1):
        prompt=f'ROW {number}/3   Y={forward} cm   X='+' '.join(f'{x:+}' for x in offsets)
        print(prompt,flush=True)
        pending=False
        images,frames=[],[]
        previous=time.monotonic()
        while True:
            ok,image=cam.read()
            if not ok or image.shape!=(480,640,3):
                raise RuntimeError('需要 640x480 相机画面')
            now=time.monotonic()
            boxes=list(det.detect(image))
            frame=dict(time=timestamp(),boxes=[dict(kind=b.block.value,confidence=float(b.confidence),
                xyxy=list(map(float,(b.x1,b.y1,b.x2,b.y2)))) for b in boxes])
            points=frame['points']=row_points(image,frame,offsets)
            if pending:
                images.append(image.copy())
                frames.append(frame)
                if len(frames)==BURST:
                    if save_row(folder,number,images,frames):
                        print(f'SAVED ROW{number:02d}',flush=True)
                        break
                    print('RETRY 同一排重新采集，检查绿块数量、间距和稳定性',flush=True)
                    images.clear()
                    frames.clear()
                    pending=False
            adapter.paint(image,boxes,1/max(.001,now-previous),(time.monotonic()-now)*1000)
            previous=now
            for p in points:
                x,y=p['edge_u'],p['bottom_y']
                cv2.drawMarker(image,(x,y),(255,0,255),cv2.MARKER_CROSS,12,2)
                cv2.putText(image,str(p['right_cm']),(x-12,y+20),0,.55,(0,0,255),2)
            status='HOLD' if pending else 'ENTER' if points else 'CHECK ROW'
            for color,width in [((0,0,0),4),((0,255,255),1)]:
                cv2.putText(image,prompt+'  '+status,(8,460),0,.56,color,width)
            cv2.imshow(title,image)
            key=keypress(cv2)
            if key=='quit' or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)==0:
                return
            if key=='take' and points:
                pending=True


def mark(image,values,c):
    import cv2
    if c is None:
        return
    cv2.drawContours(image,[c],0,(255,255,0),1)
    for k in 'LCR':
        u,v=values[k+'_u'],values[k+'_v']
        cv2.drawMarker(image,(u,v),(255,0,255),cv2.MARKER_CROSS,9,1)
        cv2.putText(image,k,(u-4,v+16),0,.45,(0,255,255),1)


def timestamp():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')


def green(frame):
    return [b for b in frame['boxes'] if b['kind']=='green' and b['confidence']>=.4]


def select_frame(frames):
    candidates=[(i,green(f)[0]) for i,f in enumerate(frames) if len(green(f))==1]
    if not candidates:
        return len(frames)//2, 'MULTIPLE' if any(map(green,frames)) else 'MISS', 0
    center=[statistics.median(col) for col in zip(*(b['xyxy'] for _,b in candidates))]
    def distance(pair):
        box=pair[1]
        return (sum(abs(a-b) for a,b in zip(box['xyxy'],center)), -box['confidence'])
    index=min(candidates,key=distance)[0]
    stable=sum(distance(pair)[0]<=24 for pair in candidates)
    status='OK' if stable>=5 and all(len(green(f))<=1 for f in frames) else 'CHECK'
    return index,status,len(candidates)


def save(folder,number,h1,h2,images,frames):
    import cv2
    tag=f'G{number:03d}'
    index,status,n=select_frame(frames)
    frame=frames[index]
    row=dict(id=tag,time=frame['time'],h1=h1,h2=h2,status=status,single_frames=n,
             forward_cm=None,left_cm=None,phone_photo=None)
    if n:
        box=green(frame)[0]
        l,t,r,b=box['xyxy']
        row.update(confidence=round(box['confidence'],4),u=round((l+r)/2,2),
                   v=round(b,2),width_px=round(r-l,2),height_px=round(b-t,2))
    row.update(frame['pixels'])
    ok,png=cv2.imencode('.png',images[index])
    if not ok:
        raise RuntimeError('PNG 编码失败')
    with (folder/(tag+'.png')).open('xb') as out:
        out.write(png.tobytes())
    with (folder/(tag+'.json')).open('x',encoding='utf8') as out:
        json.dump(dict(sample=row,size=[640,480],selected_index=index,frames=frames,hsv=HSV),
                  out,ensure_ascii=False,indent=2,allow_nan=False)
    with (folder/'points.csv').open('a',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=FIELDS)
        if number==1:
            writer.writeheader()
        writer.writerow(row)
    return row


def pack(folder,destination):
    path=destination/(folder.name+'.zip')
    with zipfile.ZipFile(path,'x') as archive:
        for file in sorted(folder.iterdir()):
            if file.is_file():
                archive.write(file,file.name)
    return path


def keypress(cv2):
    import select
    key=cv2.waitKey(1)&255
    if key in (27,81,113):
        return 'quit'
    if key in (10,13):
        return 'take'
    if chr(key).upper() in ('L','C','R','A'):
        return chr(key).upper()
    if sys.stdin.isatty() and select.select([sys.stdin],[],[],0)[0]:
        line=sys.stdin.readline()
        if not line or line.strip().lower()=='q':
            return 'quit'
        if not line.strip():
            return 'take'


def collect(cam,det,adapter,folder,h1,h2,gauge=None):
    import cv2
    title='B3 Green | Enter: save   Q: end'
    two_d=hasattr(gauge,'locate')
    reference=None
    if two_d:
        from green50_2d import rim_profile,rim_height
        print('50° 自动校正已开启。保持 H1 放平，等待 V 框稳定。V 表示框尖等效像素行。')
        print('预览按 R 取右边，L 取左边，C 取中点，A 恢复自动。')
    cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
    number=1
    last='---'
    pending=False
    frames,images=[],[]
    start=time.monotonic()
    previous=start
    print('相机预热后放好绿块，按回车，等 SAVED 再移动。Q 退出。',flush=True)
    while True:
        ok,image=cam.read()
        if not ok or image.shape!=(480,640,3):
            raise RuntimeError('需要 640x480 相机画面')
        now=time.monotonic()
        stamp=timestamp()
        boxes=list(det.detect(image))
        frame=dict(time=stamp,boxes=[
            dict(kind=b.block.value,confidence=float(b.confidence),
                 xyxy=list(map(float,(b.x1,b.y1,b.x2,b.y2)))) for b in boxes])
        frame['pixels'],c=pixels(image,frame)
        if gauge is not None:
            if two_d:
                frame['rim_profile']=rim_profile(image)
                height=frame['rim_y']=rim_height(frame['rim_profile'])
                frame['view']='AUTO' if height is not None else None
                frame['reference']=reference
                text=gauge.read(frame['pixels'] if len(green(frame))<=1 else {},height,reference)
                frame['result']=gauge.result
                if height is not None and not gauge.result:
                    text=f'V {height:.1f}  {text}'
            else:
                text=gauge.read(frame['pixels'])
            frame['measurement']=text
        if pending:
            images.append(image.copy())
            frame['contour']=c.reshape(-1,2).tolist() if c is not None else []
            frames.append(frame)
            if len(frames)==BURST:
                row=save(folder,number,h1,h2,images,frames)
                last=f"{row['id']} {row['status']} {row['pixel_status']}"
                if two_d:
                    print('本组七帧测距',frames[-1]['measurement'],flush=True)
                print(f"SAVED {last} 单绿 {row['single_frames']}/{BURST} "
                      + ' '.join(f"{k}=({row.get(k+'_u')},{row.get(k+'_v')})" for k in 'LCR')
                      + f"  下一张 G{number+1:03d}",flush=True)
                number+=1
                frames.clear()
                images.clear()
                pending=False
        adapter.paint(image,boxes,1/max(.001,now-previous),(time.monotonic()-now)*1000)
        mark(image,frame['pixels'],c)
        if gauge is not None:
            for color,thick in [((0,0,0),4),((255,255,255),1)]:
                cv2.putText(image,text,(8,50),0,.65,color,thick)
                if two_d:
                    cv2.putText(image,'REF '+(reference or 'AUTO')+'  [L/C/R/A]',(8,75),0,.55,color,thick)
        previous=now
        ready=now-start>=1
        prompt=f'G{number:03d} HOLD {len(frames)}/{BURST}' if pending else (
            f'G{number:03d} ENTER' if ready else 'WARMUP')
        label=f'H1 {h1} H2 {h2}   {prompt}   LAST {last}'
        for color,thick in [((0,0,0),4),((0,255,255),1)]:
            cv2.putText(image,label,(8,466),0,.61,color,thick)
        cv2.imshow(title,image)
        key=keypress(cv2)
        if key=='quit' or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)==0:
            return
        if two_d and not pending and key in ('A','L','C','R'):
            reference=None if key=='A' else key
        if key=='take' and ready and not pending:
            pending=True


@contextmanager
def open_camera():
    """Share the same exclusive 480 camera and verified model for surveys."""
    import fcntl
    sys.path.insert(0,str(Path.home()/'.local/share/b3-480-window'))
    import b3_480_window as adapter
    with (adapter.HERE/'camera.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('先退出小车识别和其他相机窗口')
        model=adapter.MODEL/'model.bin'
        if hashlib.sha256(model.read_bytes()).hexdigest()!='3de148fbc2a8256463336f8602a9fb9ba1b8c339b92222b625ae43b61d5d6fa2':
            raise SystemExit('480 模型校验不符')
        with adapter.Yolo26nTensorSession(runtime=adapter.LIB,model=adapter.MODEL) as session:
            det=adapter._b3_guard07(session,adapter.args)
            if type(det).__name__!='GuardedSplit':
                raise SystemExit('480 加速器未就绪')
            cam=adapter.camera()
            try:
                yield cam,det,adapter
            finally:
                cam.release()
                adapter.cv2.destroyAllWindows()


def main():
    parser=argparse.ArgumentParser(description='绿块采集，角度仅记入文件，不驱动舵机')
    parser.add_argument('h2',type=int,nargs='?',default=50,choices=range(0,91),metavar='H2')
    parser.add_argument('h1',type=int,nargs='?',default=120,choices=range(120,211),metavar='H1')
    parser.add_argument('--measure',choices=['forward','side15','2d'])
    parser.add_argument('--multi',action='store_true',help='按 4、2、4 块分三排采集')
    args=parser.parse_args()
    if args.multi and (args.measure or (args.h1,args.h2)!=(120,50)):
        parser.error('多块标定只支持 H1=120、H2=50，不能同时测距')
    gauge=None
    if args.measure:
        if (args.h1,args.h2)!=(120,50):
            parser.error('测距只支持 H1=120 H2=50')
        if args.measure=='2d':
            from green50_2d import Gauge2D,MODEL,calibrate
            if not MODEL.exists():
                calibrate()
            gauge=Gauge2D()
            print('地面刻度 cm，右正左负。单块静止复测，L 左边、R 右边、C 中线附近取中点。')
        else:
            from green50 import Gauge
            gauge=Gauge(args.measure)
            print('地面刻度 cm，横向右正左负。' + ('保持绿块在中心线。' if args.measure=='forward'
                  else '底边必须放在 15 cm 线上，读数对应靠中线的边。'))
    folder=Path.home()/'b3_ros2_ws'/'green_samples'/datetime.now().strftime(
        f'green-H2-{args.h2}-%Y%m%d-%H%M%S-%f')
    with open_camera() as (cam,det,adapter):
        try:
            folder.mkdir(parents=True)
            print('记录目录',folder,'手动角度 H1',args.h1,'H2',args.h2,flush=True)
            if args.multi:
                multi_collect(cam,det,adapter,folder)
            else:
                collect(cam,det,adapter,folder,args.h1,args.h2,gauge)
        except KeyboardInterrupt:
            pass
        finally:
            if (folder/'points.csv').exists():
                desktop=Path.home()/'Desktop'
                print('采集包',pack(folder,desktop if desktop.is_dir() else folder.parent))


if __name__=='__main__':
    main()
