"""Local Raspberry Pi preview for unmodified Ultralytics YOLO26n COCO weights."""
import os
import sys
from pathlib import Path
import fcntl
import subprocess
import shutil
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent
os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(ROOT/"config"))
PAGE = """<!doctype html><meta charset="utf-8"><title>YOLO26n · COCO 80</title>
<style>body{background:#101923;color:white;font:16px sans-serif;margin:4vh auto;width:min(92vw,105vh)}
h2{font-size:23px}span{color:#7de6c4}img{width:100%;border-radius:10px}p{color:#bbccda}</style>
<h2>YOLO26n　<span>COCO 80 类通用识别</span></h2>
<img id="view" alt="正在连接相机…"><p>关闭网页后自动退出，或在终端按 Ctrl+C。</p>
<script>let v=document.getElementById('view');function next(){v.src='/frame?t='+Date.now()}
v.onload=()=>setTimeout(next,50);v.onerror=()=>setTimeout(next,500);next()</script>""".encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.send_error(403)
        if self.path == "/":
            data, kind = PAGE, "text/html; charset=utf-8"
        elif self.path.startswith("/frame?"):
            self.server.expires = time.monotonic()+12
            data, kind = self.server.jpeg, "image/jpeg"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type",kind)
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("Cross-Origin-Resource-Policy","same-origin")
        self.end_headers()
        self.wfile.write(data)


def main():
    lock=(ROOT/"camera.lock").open("a")
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("识别程序已经打开，请切回原窗口。")
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    model=YOLO(str(ROOT/"yolo26n.pt"),task="detect")
    if len(model.names)!=80 or model.names[0]!="person" or model.names[79]!="toothbrush":
        raise RuntimeError("权重类别与 COCO 80 不匹配")
    def infer(frame):
        result=model.predict(frame,imgsz=480,conf=.25,device="cpu",verbose=False,save=False)[0]
        ok,buf=cv2.imencode(".jpg",result.plot(line_width=2),[cv2.IMWRITE_JPEG_QUALITY,85])
        if not ok: raise RuntimeError("JPEG 编码失败")
        return buf.tobytes()
    if "--check" in sys.argv:
        data=infer(np.zeros((480,640,3),dtype=np.uint8))
        print("INFERENCE_OK COCO",len(model.names),len(data),flush=True)
        return
    cap=None
    for node in sorted(Path("/dev").glob("video[0-9]*")):
        if "/usb" not in str((Path("/sys/class/video4linux")/node.name/"device").resolve()) and node.name!="video0":
            continue
        if shutil.which("fuser") and subprocess.run(["fuser","-s",str(node)]).returncode==0:
            continue
        candidate=cv2.VideoCapture(str(node),cv2.CAP_V4L2)
        if candidate.isOpened():
            cap=candidate
            break
        candidate.release()
    if cap is None: raise RuntimeError("未找到空闲的 USB 摄像头。请连接相机，退出占用相机的台架程序后重试。")
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
        with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
            server.host=f"127.0.0.1:{server.server_port}"
            server.expires=time.monotonic()+90
            started=False
            while time.monotonic()<server.expires:
                ok,image=cap.read()
                if not ok:raise RuntimeError("无法读取摄像头画面")
                server.jpeg=infer(image)
                if not started:
                    threading.Thread(target=server.serve_forever,daemon=True).start()
                    url="http://"+server.host+"/"
                    print(url,"关闭网页后自动退出，或按 Ctrl+C。",flush=True)
                    subprocess.Popen(["xdg-open",url])
                    started=True
    finally:
        cap.release()


if __name__=="__main__":
    try: main()
    except KeyboardInterrupt: pass
    except Exception as exc:
        if "--check" in sys.argv:raise
        print("启动失败",exc)
        if sys.stdin.isatty():input("回车关闭窗口")
        raise SystemExit(1)
