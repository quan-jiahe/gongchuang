"""Serve the final B3 model's USB camera preview over the direct Ethernet link."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event
from time import monotonic
from types import SimpleNamespace

import cv2

from rescue_perception import Block, HEIGHT, WIDTH
from rescue_vision import open_camera, open_detector


PI_ADDRESS = "192.168.77.2"
PC_ADDRESS = "192.168.77.1"
PORT = 8765
ROOT = Path(__file__).resolve().parent
PAGE = (
    b'<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
    b'<title>B3 vision preview</title><img src="/camera" width="640" height="480" '
    b'style="max-width:100%;height:auto" alt="B3 live detections">'
)
SCORE = {Block.BLACK: 0.28, Block.GREEN: 0.40, Block.ORANGE: 0.40, Block.DANGER: 0.20}


class PreviewHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.client_address[0] != PC_ADDRESS:
            self.send_error(403)
        elif self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(PAGE)))
            self.end_headers()
            self.wfile.write(PAGE)
        elif self.path == "/camera":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.stream()
        else:
            self.send_error(404)

    def stream(self):
        self.connection.settimeout(2)
        previous = None
        try:
            while not self.server.stop.wait(1 / 30):
                if not self.server.latest:
                    continue
                image = self.server.latest[0]
                if image is previous:
                    continue
                previous = image
                header = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(image)}\r\n\r\n"
                self.wfile.write(header.encode("ascii") + image + b"\r\n")
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass


def capture(latest, stop):
    args = SimpleNamespace(
        model=ROOT / "b3_arm_yolo26n_480",
        arm_runtime=ROOT / "arm-runtime/lib/libarm-yolo26n.so.0",
        imgsz=480,
        labels=("putong", "hexin", "shuangyuan", "danger"),
    )
    with open_detector(args) as detector, open_camera("usb", 0) as read_frame:
        missed = 0
        next_jpeg = 0.0
        while not stop.is_set():
            frame = read_frame()
            if frame is None:
                missed += 1
                if missed >= 10:
                    raise RuntimeError("USB camera did not return frames")
                stop.wait(0.01)
                continue
            missed = 0
            if frame.shape[:2] != (HEIGHT, WIDTH):
                frame = cv2.resize(frame, (WIDTH, HEIGHT))
            for box in detector.detect(frame):
                if box.confidence < SCORE[box.block]:
                    continue
                x1, y1, x2, y2 = map(round, (box.x1, box.y1, box.x2, box.y2))
                color = (0, 0, 255) if box.block == Block.DANGER else (0, 220, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{box.block.value} {box.confidence:.2f}", (x1, max(16, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            now = monotonic()
            if now >= next_jpeg:
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    latest.appendleft(jpeg.tobytes())
                next_jpeg = now + 1 / 15


def main():
    cv2.setNumThreads(1)
    with ThreadingHTTPServer((PI_ADDRESS, PORT), PreviewHandler) as server, ThreadPoolExecutor(1) as pool:
        server.stop = Event()
        server.latest = deque(maxlen=1)
        server.timeout = 0.25
        worker = pool.submit(capture, server.latest, server.stop)
        try:
            print(f"Open http://{PI_ADDRESS}:{PORT}/", flush=True)
            while not worker.done():
                server.handle_request()
        except KeyboardInterrupt:
            pass
        finally:
            server.stop.set()
            worker.result()


if __name__ == "__main__":
    main()
