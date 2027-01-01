"""Pi-side adapter for the existing 480 detector, with its own Python environment."""
import json,os,socket,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"src/b3_robot"))
from b3_robot.recording import CameraLog
from b3_robot.race import PILE_ROIS, PILE_TIPS, pile_view
from range_order import describe, estimate, paint_order

def main(view=None,capture=None,trial=None):
    root=Path.home()/'.local/share/b3-480-window'
    sys.path.insert(0,str(root))
    import b3_480_window as detector
    paint=detector.paint
    preview=view is None and capture is None
    if preview and trial is None and os.environ.get('B3_PILE_H2')=='gate':
        # Standalone near view. No runtime socket, recording or race observer.
        from gate_preview import run
        return run(detector)
    planner=None
    if preview and trial is None and getattr(detector,'cv2',None) is not None:
        from pick_plan import Preview,paint_plan
        planner=Preview()
        print('B3_PICK  * preferred  PEEL-L/R = neighbour side  red + = gap  preview only',flush=True)
    preset=os.environ.get('B3_PILE_H2','90') if preview else '90'
    if trial:
        if not preview:
            raise ValueError('range-test requires preview mode')
        preset=trial.preset
    h2=None if preset=='scan' else int(preset)
    roi=PILE_ROIS[h2] if h2 is not None else None
    mapper=None
    camera=None
    if preview and os.environ.get('B3_INTRINSICS'):
        from ray_projection import Camera
        camera=Camera.load(os.environ['B3_INTRINSICS'])
        print('B3_RANGE_ORDER  calibrated point undistortion enabled',flush=True)
    if h2==50 and capture is None and view is None:
        from local_map50 import LocalMap50,paint_map
        from black_cv import BlackCV,paint_candidates
        from black_search import BlackSearch
        mapper=LocalMap50()
        version=os.environ.get('B3_BLACK_CV','v2')
        black={'v1':BlackCV,'v2':BlackSearch}[version]()
        print('B3_LOCAL_MAP50  H1=120 H2=50  MAT cm  preview only',flush=True)
        print(f'B3_BLACK_CV {version}  black? = supplementary search candidate',flush=True)
    if preview:
        print('B3_RANGE_ORDER  1=nearest forward group  N/M/F=50 deg only  preview only',flush=True)
    if trial:
        print('B3_RANGE_TEST  左右物块',trial.kinds,'靠近车的一侧',trial.expected,
              '预热 2 秒，统计 10 秒。请让左右物块分居画面中线两侧。',flush=True)
    if capture is None and roi is not None:
        print(f'B3_PILE_V3  MANUAL H2={h2}  PILE / NEAR',flush=True)
    archive=client=None
    if capture is None and trial is None:
        archive=CameraLog()
        client=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
        client.setblocking(False)
        path=os.environ['B3_RUNTIME']+'/vision.sock'
    started=time.monotonic()
    last_report=started
    cv_times=[]
    def publish(image,boxes,fps,age):
        nonlocal last_report
        # The preview draws green rectangles into image. All measurements precede it.
        stamp=time.monotonic()-age/1000
        boxes=list(boxes)
        result=[]
        weak=[]
        for d in boxes:
            kind=d.block.value
            filtered=view is None and capture is None and d.confidence<{'danger':.2,'black':.28}.get(kind,.4)
            if filtered and not (mapper is not None and kind=='black' and d.confidence>=.2):
                continue
            (weak if filtered else result).append(dict(kind=kind,confidence=float(d.confidence),
                                                       xyxy=list(map(float,(d.x1,d.y1,d.x2,d.y2)))))
        data=dict(stamp=stamp,width=image.shape[1],height=image.shape[0],boxes=result)
        if capture is not None:
            if stamp-started>=1:
                capture(image,data)
                raise KeyboardInterrupt
            return paint(image,boxes,fps,age)
        data.update(detector_fps=float(fps),read_to_result_ms=float(age))
        if mapper is not None:
            t0=time.monotonic()
            extras=data['black_candidates']=black.detect(image,result,weak)
            data['black_cv_ms']=round((time.monotonic()-t0)*1000,3)
            cv_times.append(data['black_cv_ms'])
            data['local_map50']=mapper.observe(image,result,stamp,time.monotonic(),extras)
        if preview:
            order=data['range_order']=estimate(result,data['width'],data['height'],h2,stamp,time.monotonic(),camera)
        if roi is not None:
            pile=data['pile']=pile_view(result,data['width'],data['height'],h2)
        if archive is not None:
            dest=archive.tag(data)
        if view is not None:
            try:
                data['race']=view.observe(image,result)
            except Exception as exc:
                data['camera_error']=repr(exc)
                archive.offer(dest,image,data,False)
                raise
            if stamp-last_report>=1:
                last_report=stamp
                o=data['race']
                risk=o.get('safety',{})
                print('pose',o['pose'],'pocket',o['pocket'],'targets',len(o.get('offers',o['targets'])),
                      'zones',list(o.get('banks',o['zones'])),'age_ms',round((time.monotonic()-stamp)*1000),
                      'danger',risk.get('sources',[]) if risk.get('valid') else 'unknown')
        data['publish_stamp']=time.monotonic()
        if trial:
            progress=trial.add(data['publish_stamp'],image,data)
            if progress is None:
                raise KeyboardInterrupt
        if client is not None:
            sent=False
            try:
                client.sendto(json.dumps(data,allow_nan=False).encode(),path)
                sent=True
            except (OSError,ValueError):
                pass
            archive.offer(dest,image,data,sent)
        # Local overlay only. Never add planning hints to the vision socket.
        if planner:
            start=time.monotonic()
            if start>order['valid_until']:
                order=dict(order,status='stale',items=[])
            rows,best=planner.update(detector.cv2,image,result,order,data.get('black_candidates',()))
            plan_ms=1000*(time.monotonic()-start)
        painted=paint(image,boxes,fps,age)
        cv2=getattr(detector,"cv2",None)
        if cv2 is None:
            return painted
        if preview:
            paint_order(cv2,image,result,order,skip_green=bool(planner))
            if planner and roi is None:
                paint_plan(cv2,image,result,rows,best,plan_ms)
            if trial:
                cv2.line(image,(320,52),(320,478),(220,220,220),1)
                cv2.rectangle(image,(0,27),(360,51),(30,30,30),-1)
                cv2.putText(image,progress,(10,44),0,.48,(255,255,255),1,cv2.LINE_AA)
            if data['publish_stamp']-last_report>=1:
                print(describe(order),flush=True)
                if roi is None:
                    last_report=data['publish_stamp']
        if roi is None:
            return painted
        h,w=image.shape[:2]
        x,y,r,b=(round(v*n) for v,n in zip(roi,(w,h,w,h)))
        color=(40,240,50) if pile['hit'] else (0,200,255)
        cv2.rectangle(image,(x,y),(r,b),color,1)
        if h2 in PILE_TIPS:
            left,right,line=PILE_TIPS[h2]
            line=round(line*h)
            cv2.line(image,(round(left*w),line),(round(right*w),line),
                     (40,240,50) if pile['tip'] else (255,255,255),2)
        if view is None and data['publish_stamp']-last_report>=1:
            elapsed=data['publish_stamp']-last_report
            last_report=data['publish_stamp']
            print('PILE_V2',pile,flush=True)
            if mapper is not None:
                m=data['local_map50']
                p95=sorted(cv_times)[(95*len(cv_times)-1)//100]
                print(f"MAP50 {m['status']} V={m['rim_y']} mapped={len(m['objects'])}/{len(result)} "
                      f"black?={len(m['black_hints'])}/{len(extras)} "
                      f"preview={len(cv_times)/elapsed:.1f}fps CV_p95={p95:.1f}ms",flush=True)
                cv_times.clear()
        tip=f"TIP {int(pile['tip'])}" if h2 in PILE_TIPS else ''
        label=f"H2:{h2} PILE {pile['fill']:.0%} NEAR {pile['near']:.0%} {tip} {'HIT' if pile['hit'] else '---'}"
        cv2.putText(image,label,(x,y-5),0,.55,(0,0,0),3)
        cv2.putText(image,label,(x,y-5),0,.55,color,1)
        if mapper is not None:
            paint_candidates(image,extras)
            paint_map(image,data['local_map50'],result)
        if planner:
            paint_plan(cv2,image,result,rows,best,plan_ms)
        return painted
    detector.paint=publish
    try:
        detector.main()
    finally:
        detector.paint=paint
        if client is not None:
            client.close()
        if archive:
            archive.close()
        if trial and trial.start is not None:
            desktop=Path.home()/'Desktop'
            trial.save(desktop if desktop.is_dir() else Path.home())

if __name__=='__main__':
    trial=None
    if sys.argv[1:2]==['range-test']:
        from range_trial import parse
        trial=parse(sys.argv[2:])
    try:main(trial=trial)
    except KeyboardInterrupt:pass
