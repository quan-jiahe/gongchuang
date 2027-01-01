"""Latest frame only; CV2 is optional, no camera opens until explicit request."""
from pathlib import Path
import os
import re
import threading
import time

class Camera:
    def __init__(self,video=None,demo=False):
        self.video=video;self.demo=demo;self.lock=threading.Lock()
        self.frame=None;self.at=None;self.done=threading.Event()
        self.label='模拟图片，非实物' if demo else ('等待打开 USB 摄像头' if video else '未开启摄像头')
        if demo:self.frame=(Path(__file__).parent/'static'/'scene.svg').read_bytes()
        if video:threading.Thread(target=self.work,daemon=True).start()
    def work(self):
        try:
            import cv2
            device=os.path.realpath(self.video)
            if not re.fullmatch(r'/dev/video\d+',device):raise ValueError('仅接受已知 /dev/videoN 或其设备别名')
            cap=cv2.VideoCapture(device,cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
            try:
                if not cap.isOpened():raise RuntimeError('无法打开，检查路径、权限、相机是否正被视觉进程占用')
                while not self.done.is_set():
                    ok,frame=cap.read()
                    captured=time.monotonic()
                    if ok:
                        ok,buf=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,82])
                        if ok:
                            with self.lock:
                                self.frame=buf.tobytes();self.at=captured
                                self.label=f'USB · {frame.shape[1]}×{frame.shape[0]}'
                    else:
                        with self.lock:self.label='摄像头没有新画面'
                    self.done.wait(0.045 if ok else 0.25)
            finally:cap.release()
        except Exception as e:
            with self.lock:self.label=f'未获取画面：{e}'
    def sample(self):
        with self.lock:
            age=None if self.at is None else round((time.monotonic()-self.at)*1000)
            return self.frame if self.demo or age is not None and age<=700 else None,age,self.label
