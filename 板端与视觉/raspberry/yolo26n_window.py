"""YOLO26n COCO 80, Raspberry Pi 5 native window. No UART or HTTP."""
import os
import sys
import time
import threading
import fcntl
import shutil
import subprocess
from pathlib import Path
from collections import deque

ROOT=Path(__file__).resolve().parent
ARM=Path.home()/"b3_rescue/vision_final/arm-runtime"
os.environ.update(OMP_WAIT_POLICY="PASSIVE",OPENBLAS_NUM_THREADS="1")
sys.path.insert(0,str(ARM/"py"))
import cv2
import numpy as np

TITLE="YOLO26n   |   COCO 80   |   320 Fast"
cv2.setNumThreads(1)


class Detector:
    def __init__(self,session):
        self.session=session
        self.names=session.class_names
        assert len(self.names)==80 and self.names[0]=="person" and self.names[79]=="toothbrush"
        assert tuple(session.input_shape)==(1,3,320,320)
        self.tensor=np.full((1,3,320,320),114/255,np.float32)
        self.small=np.empty((240,320,3),np.uint8)

    def predict(self,image):
        cv2.resize(image,(320,240),dst=self.small)
        np.divide(self.small[:,:,::-1].transpose(2,0,1),np.float32(255),out=self.tensor[0,:,40:280])
        return self.decode(self.session.execute(self.tensor)[0])

    def decode(self,a):
        if a.shape!=(84,2100):raise ValueError(f"unexpected output {a.shape}")
        scores=a[4:].max(axis=0)
        ids=np.flatnonzero(scores>.25)
        if not ids.size:return []
        classes=a[4:,ids].argmax(axis=0)
        boxes=a[:4,ids].T.copy()
        boxes[:,:2]-=boxes[:,2:]*.5
        found=[]
        for cls in np.unique(classes):
            ix=np.flatnonzero(classes==cls)
            keep=cv2.dnn.NMSBoxes(boxes[ix].tolist(),scores[ids[ix]].tolist(),.25,.45)
            for j in np.asarray(keep,dtype=int).ravel():
                i=ix[j]
                x,y,w,h=boxes[i]
                rect=(max(0,round(x*2)),max(0,round((y-40)*2)),
                      min(639,round((x+w)*2)),min(479,round((y+h-40)*2)))
                if rect[2]>rect[0] and rect[3]>rect[1]:
                    found.append((rect,f"{self.names[cls]} {scores[ids[i]]:.2f}"))
        return found


def draw(img,boxes,view,detect):
    for (x,y,r,b),label in boxes:
        cv2.rectangle(img,(x,y),(r,b),(90,235,140),2)
        pt=(min(x,470),max(18,y-5))
        for color,n in [((0,0,0),3),((110,255,170),1)]:
            cv2.putText(img,label,pt,0,.5,color,n,cv2.LINE_AA)
    cv2.rectangle(img,(0,450),(639,479),(30,24,18),-1)
    cv2.putText(img,f"320 FAST   View {view:4.1f} FPS   Detect {detect:4.1f} FPS     Q / Esc: exit",
                (10,470),0,.5,(200,240,235),1,cv2.LINE_AA)


class Window:
    def __init__(self):
        self.closed=False
        gui=next((s.split(":",1)[1].strip() for s in cv2.getBuildInformation().splitlines()
                  if s.strip().startswith("GUI:")),"NONE")
        self.native=gui not in ("NONE","NO","")
        if self.native:
            cv2.namedWindow(TITLE,cv2.WINDOW_AUTOSIZE)
            print("Window: OpenCV",gui,flush=True)
        else:
            import tkinter as tk
            self.tk=tk
            self.root=tk.Tk()
            self.root.title(TITLE)
            self.label=tk.Label(self.root,borderwidth=0)
            self.label.pack()
            def quit_window(*args):self.closed=True
            self.root.protocol("WM_DELETE_WINDOW",quit_window)
            for k in ("<Escape>","q","Q"):self.root.bind(k,quit_window)
            print("Window: Tk",flush=True)

    def show(self,img):
        if self.native:
            cv2.imshow(TITLE,img)
        else:
            ppm=b"P6\n640 480\n255\n"+cv2.cvtColor(img,cv2.COLOR_BGR2RGB).tobytes()
            self.photo=self.tk.PhotoImage(data=ppm,format="PPM")
            self.label.configure(image=self.photo)

    def pump(self):
        if self.native:
            if cv2.waitKey(1)&255 in (27,81,113):self.closed=True
            try:
                if cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)==0:self.closed=True
            except cv2.error:self.closed=True
        else:self.root.update()

    def close(self):
        if self.native:cv2.destroyAllWindows()
        else:self.root.destroy()


def capture(stop,latest,errors):
    cap=None
    try:
        for node in sorted(Path("/dev").glob("video[0-9]*")):
            if node.name!="video0" and "/usb" not in str((Path("/sys/class/video4linux")/node.name).resolve()):continue
            if shutil.which("fuser") and subprocess.run(["fuser","-s",str(node)]).returncode==0:continue
            cap=cv2.VideoCapture(str(node),cv2.CAP_V4L2)
            if cap.isOpened():break
            cap.release()
        if cap is None or not cap.isOpened():raise RuntimeError("未找到空闲 USB 摄像头，请退出旧预览或台架程序")
        cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
        while not stop.is_set():
            t=time.monotonic()
            ok,img=cap.read()
            if not ok:raise RuntimeError("相机断开或读取失败")
            if img.shape[:2]!=(480,640):img=cv2.resize(img,(640,480))
            latest.append((time.monotonic(),img))
            stop.wait(max(0,1/60-(time.monotonic()-t)))
    except Exception as exc:errors.append(exc)
    finally:
        if cap is not None:cap.release()


def rate(times):
    return (len(times)-1)/(times[-1]-times[0]) if len(times)>1 else 0.


def live(det):
    stop=threading.Event()
    latest=deque(maxlen=1)
    results=deque(maxlen=1)
    errors=deque()
    def detect():
        last=None
        stamps=deque(maxlen=30)
        try:
            while not stop.is_set():
                if not latest or latest[0][0]==last:
                    stop.wait(.002)
                    continue
                last,img=latest[0]
                boxes=det.predict(img)
                stamps.append(time.monotonic())
                results.append((last,boxes,rate(stamps)))
        except Exception as exc:errors.append(exc)
    window=Window()
    workers=[threading.Thread(target=f,daemon=True,args=args) for f,args in
             [(capture,(stop,latest,errors)),(detect,())]]
    for worker in workers:worker.start()
    frames=deque(maxlen=45)
    previous=None
    try:
        while not window.closed:
            if errors:raise errors.popleft()
            if latest and latest[0][0]!=previous:
                previous,src=latest[0]
                out=src.copy()
                stamp,boxes,fps=results[0] if results else (0,[],0.)
                now=time.monotonic()
                if now-stamp>.20:boxes,fps=[],0.
                frames.append(now)
                draw(out,boxes,rate(frames),fps)
                window.show(out)
            else:stop.wait(.002)
            window.pump()
    finally:
        stop.set()
        for worker in workers:worker.join()
        window.close()


def main():
    lock=(ROOT/"camera.lock").open("a")
    if "--check" not in sys.argv and "--window-test" not in sys.argv:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError("请先退出已有识别窗口或旧网页预览")
    from arm_yolo26n import Yolo26nTensorSession
    with Yolo26nTensorSession(runtime=ARM/"lib/libarm-yolo26n.so.0",model=ROOT/"coco320") as session:
        det=Detector(session)
        if "--check" in sys.argv or "--window-test" in sys.argv:
            img=np.zeros((480,640,3),np.uint8)
            det.predict(img)
            start=time.monotonic()
            for _ in range(30):det.predict(img)
            fps=30/(time.monotonic()-start)
            print("ARM_320_OK COCO 80 synthetic FPS",round(fps,1),flush=True)
            if "--window-test" in sys.argv:
                w=Window()
                draw(img,[],0,fps)
                w.show(img)
                for _ in range(10):w.pump();time.sleep(.02)
                w.close()
                print("WINDOW_OK",flush=True)
        else:live(det)


if __name__=="__main__":
    try:main()
    except KeyboardInterrupt:pass
    except Exception as e:
        if len(sys.argv)>1:raise
        print("启动失败",e)
        if sys.stdin.isatty():input("回车退出")
        raise SystemExit(1)
