"""B3 480 preview only. One owner of the camera, no UART or recording."""
import os, sys, time, fcntl, hashlib, threading, subprocess, statistics, json
from collections import deque
from pathlib import Path
from types import SimpleNamespace

BASE=Path.home()/'b3_rescue/vision_final'
HERE=Path(__file__).resolve().parent
ARM=BASE/'arm-runtime'
MODEL=BASE/'b3_arm_yolo26n_480'
LIB=ARM/'lib/libarm-yolo26n.so.0'
PROFILE=HERE/'profile.json'
TITLE='B3 Rescue  |  YOLO26n 480'
os.environ.update(OMP_WAIT_POLICY='PASSIVE',OPENBLAS_NUM_THREADS='1',YOLO_OFFLINE='true',
                  YOLO_AUTOINSTALL='false',YOLO_CONFIG_DIR=str(HERE/'config'))
sys.path[:0]=[str(BASE),str(ARM/'py')]
sys.modules['serial']=None
import cv2
import numpy as np
cv2.setNumThreads(1)
from arm_yolo26n import Yolo26nTensorSession
from rescue_vision import _b3_guard07

clock=time.monotonic
args=SimpleNamespace(arm_runtime=LIB,model=MODEL,imgsz=480,
                     labels=['putong','hexin','shuangyuan','danger'])
colors={'danger':(40,50,255),'green':(80,245,130),'orange':(0,165,255),'black':(255,220,120)}


def paint(image,boxes,fps,age):
    for d in boxes:
        kind=d.block.value
        if d.confidence < {'danger':.2,'black':.28}.get(kind,.4):continue
        x,y,r,b=map(round,(d.x1,d.y1,d.x2,d.y2))
        color=colors[kind]
        cv2.rectangle(image,(x,y),(r,b),color,2)
        label=f'{kind} {d.confidence:.2f}'
        anchor=(min(x,500),max(y-6,18))
        cv2.putText(image,label,anchor,0,.52,(0,0,0),3)
        cv2.putText(image,label,anchor,0,.52,color,1,cv2.LINE_AA)
    status=f'B3  480    Detect {fps:4.1f} FPS    Read to view {age:3.0f} ms     Q / Esc: exit'
    cv2.putText(image,status,(10,21),0,.52,(0,0,0),3)
    cv2.putText(image,status,(10,21),0,.52,(190,255,230),1,cv2.LINE_AA)


def camera():
    if subprocess.run(['fuser','-s','/dev/video0']).returncode!=1:
        raise RuntimeError('相机正在使用，请先退出通用识别、网页预览或台架相机。')
    cam=cv2.VideoCapture(0,cv2.CAP_V4L2)
    if not cam.isOpened():raise RuntimeError('无法打开 /dev/video0')
    cam.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    cam.set(cv2.CAP_PROP_BUFFERSIZE,1)
    return cam


class SDL:
    """Native CPU blit to the desktop, avoiding Qt conversion and event timers."""
    def __init__(self):
        import ctypes as c
        self.c=c
        lib=c.CDLL('libSDL2-2.0.so.0')
        self.lib=lib
        ptr,num=c.c_void_p,c.c_int
        def bind(name,res,*args):
            fn=getattr(lib,'SDL_'+name)
            fn.restype=res
            fn.argtypes=args
            return fn
        self.quit=bind('Quit',None)
        self.close_window=bind('DestroyWindow',None,ptr)
        self.get_surface=bind('GetWindowSurface',ptr,ptr)
        self.surface=bind('CreateRGBSurfaceFrom',ptr,ptr,num,num,num,num,num,num,num,num)
        self.blit=bind('UpperBlit',num,ptr,ptr,ptr,ptr)
        self.free=bind('FreeSurface',None,ptr)
        self.update=bind('UpdateWindowSurface',num,ptr)
        self.poll=bind('PollEvent',num,ptr)
        self.event=c.create_string_buffer(64)
        if bind('Init',num,num)(32)!=0:raise RuntimeError('SDL init')
        self.win=bind('CreateWindow',ptr,c.c_char_p,num,num,num,num,num)(
            TITLE.encode(),0x2fff0000,0x2fff0000,640,480,4)
        if not self.win:
            self.quit()
            raise RuntimeError('SDL window')

    def show(self,image):
        image=np.ascontiguousarray(image)
        dest=self.get_surface(self.win)
        if not dest:raise RuntimeError('SDL destination')
        src=self.surface(image.ctypes.data,640,480,24,1920,0xff0000,0xff00,0xff,0)
        if not src:raise RuntimeError('SDL frame')
        try:
            if self.blit(src,None,dest,None) or self.update(self.win):
                raise RuntimeError('SDL display')
        finally:self.free(src)
        while self.poll(self.event):
            ev=self.event.raw
            kind=int.from_bytes(ev[:4],'little')
            if kind==256 or (kind==512 and ev[12]==14) or (kind==768 and int.from_bytes(ev[20:24],'little') in (27,113)):
                raise KeyboardInterrupt

    def close(self):
        self.close_window(self.win)
        self.quit()


class Qt:
    def __init__(self):
        cv2.namedWindow(TITLE,cv2.WINDOW_AUTOSIZE)
    def show(self,image):
        cv2.imshow(TITLE,image)
        if cv2.waitKey(1)&255 in (27,81,113) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)==0:
            raise KeyboardInterrupt
    def close(self):cv2.destroyAllWindows()


def health():
    if not shutil.which('vcgencmd'):return
    lines=[subprocess.check_output(['vcgencmd',*cmd],text=True).strip()
           for cmd in [['measure_temp'],['get_throttled'],['measure_clock','arm']]]
    print('PI_STATE',lines,flush=True)


def measure(cam,det,window,limit=0):
    stamps=deque(maxlen=40)
    timings=[]
    while True:
        t=clock()
        ok,img=cam.read()
        if not ok or img.shape!=(480,640,3):raise RuntimeError('USB 读取失败')
        received=clock()
        boxes=det.detect(img)
        now=clock()
        stamps.append(now)
        fps=(len(stamps)-1)/(now-stamps[0]) if len(stamps)>1 else 0
        if window:
            paint(img,boxes,fps,(now-received)*1000)
            window.show(img)
        end=clock()
        if limit:
            timings.append([(end-t)*1000,(received-t)*1000,det.last['prep'],det.last['infer'],
                            det.last['post'],(end-now)*1000,(end-received)*1000])
            if len(timings)>=limit:
                rows=np.array(timings[15:])
                result={'detect':round(1000/rows[:,0].mean(),2),'median_ms':np.round(np.median(rows,axis=0),2).tolist(),
                        'view_p95_ms':round(float(np.percentile(rows[:,-1],95)),2)}
                return result


def tune(cam,det,session):
    import ctypes.util
    has_sdl=bool(ctypes.util.find_library('SDL2-2.0'))
    rows=[]
    health()
    print('TIMING total/read/prep/infer/post/display/read_to_show',flush=True)
    for kind in ['headless','qt','sdl','worker','sdl','qt','headless']:
        if kind=='sdl' and not has_sdl:continue
        window=None
        try:
            if kind=='worker':
                window=Qt()
                old=run(cam,session,100)
                result=dict(detect=old['view'],infer_ms=old['infer_ms'])
            else:
                if kind!='headless':window=SDL() if kind=='sdl' else Qt()
                result=measure(cam,det,window,100)
            result['mode']=kind
            print('B3_USB',json.dumps(result),flush=True)
            rows.append(result)
        except (RuntimeError,OSError) as e:
            if kind!='sdl':raise
            print('SDL unavailable',e,flush=True)
        finally:
            if window:window.close()
        health()
    scores={mode:statistics.mean(r['detect'] for r in rows if r['mode']==mode)
            for mode in {r['mode'] for r in rows} if mode!='headless'}
    best=max(scores,key=scores.get)
    PROFILE.write_text(json.dumps({'backend':best,'results':rows},indent=2))
    print('SELECTED',best,scores,flush=True)


def run(cam,session,limit=0):
    det=_b3_guard07(session,args)
    if type(det).__name__!='GuardedSplit':raise RuntimeError('板端 480 模型或加速器不匹配')
    stop=threading.Event()
    wake=threading.Event()
    errors=deque()
    output=deque(maxlen=1)
    done=[]
    seen=[]
    delay=[]
    infer=[]
    def read():
        ok,frame=cam.read()
        if not ok or frame.shape!=(480,640,3):raise RuntimeError('USB 相机读取异常')
        return clock(),frame

    def predict():
        while not stop.is_set():
            stamp,frame=read()
            tensor=det.prep(frame)
            start=clock()
            raw=session.execute(tensor)
            finish=clock()
            boxes=det.post(raw)
            now=clock()
            done.append(now)
            infer.append(1000*(finish-start))
            if not limit and len(done)>100:
                del done[:-50],infer[:-50]
            k=min(35,len(done)-1)
            fps=k/(now-done[-1-k]) if k else 0
            output.append((stamp,frame,boxes,fps))
            wake.set()
            if limit and len(done)>=limit:return

    def guarded(fn):
        try:fn()
        except Exception as e:
            errors.append(e)
            stop.set()

    workers=[threading.Thread(target=guarded,args=(predict,),daemon=True)]
    workers[0].start()
    try:
        while not stop.is_set():
            wake.wait(.06)
            wake.clear()
            if output:
                stamp,frame,boxes,fps=output.pop()
                age=1000*(clock()-stamp)
                paint(frame,boxes,fps,age)
                cv2.imshow(TITLE,frame)
                if limit:
                    delay.append(age)
                    seen.append(clock())
            if cv2.waitKey(1)&255 in (27,81,113) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)==0:
                raise KeyboardInterrupt
            if limit and not workers[-1].is_alive() and not output:break
    finally:
        stop.set()
        for w in workers:w.join()
    if errors:raise errors.popleft()
    if limit:
        if len(seen)<30:raise RuntimeError('窗口未刷新')
        def speed(times):return round((len(times)-21)/(times[-1]-times[20]),2)
        metrics=dict(detect=speed(done),view=speed(seen),
                     infer_ms=round(statistics.median(infer[20:]),2),
                     read_view_p95_ms=round(float(np.percentile(delay[20:],95)),2))
        print('USB_WINDOW',json.dumps(metrics),flush=True)
        return metrics


def main():
    lock=(HERE/'camera.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('小车识别窗口已开启')
    if hashlib.sha256((MODEL/'model.bin').read_bytes()).hexdigest()!='3de148fbc2a8256463336f8602a9fb9ba1b8c339b92222b625ae43b61d5d6fa2':
        raise RuntimeError('小车模型校验不符')
    with Yolo26nTensorSession(runtime=LIB,model=MODEL) as session:
        det=_b3_guard07(session,args)
        if type(det).__name__!='GuardedSplit':raise RuntimeError('480 加速器未就绪')
        img=np.zeros((480,640,3),np.uint8)
        det.detect(img)
        if '--check' in sys.argv:
            print('B3_480_OK',session.class_names[:6],flush=True)
            return
        cam=camera()
        try:
            if '--bench' in sys.argv:
                tune(cam,det,session)
            else:
                kind=json.loads(PROFILE.read_text()).get('backend','qt') if PROFILE.exists() else 'qt'
                try:window=SDL() if kind=='sdl' else Qt()
                except (OSError,RuntimeError):window=Qt()
                try:
                    if kind=='worker':run(cam,session)
                    else:measure(cam,det,window)
                finally:window.close()
        finally:cam.release()


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:pass
    except Exception as exc:
        if len(sys.argv)>1:raise
        print('启动失败',exc)
        if sys.stdin.isatty():input('按回车关闭')
        raise SystemExit(1)
