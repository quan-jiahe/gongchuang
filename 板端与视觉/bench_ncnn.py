"""Benchmark an NCNN YOLO model on a Raspberry Pi camera or a local video."""

import argparse
from bisect import bisect_left
import math
import statistics
import time
from pathlib import Path


def measure(model, read_frame, warmup, frames, imgsz=320):
    inference_ms = []
    total_ms = []
    completed_at = []
    for index in range(warmup + frames):
        started = time.perf_counter()
        if index == warmup:
            measured_from = started
        frame = read_frame()
        if frame is None:
            raise RuntimeError(f"Input ended after {index} frames. Lower --frames or use a longer clip.")
        result = model.predict(frame, imgsz=imgsz, rect=False, device="cpu", verbose=False)[0]
        finished = time.perf_counter()
        if index >= warmup:
            inference_ms.append(result.speed["inference"])
            total_ms.append((finished - started) * 1000)
            completed_at.append(finished - measured_from)

    p95 = sorted(total_ms)[math.ceil(0.95 * frames) - 1]
    inference_mean = statistics.mean(inference_ms)
    print(f"Frames: {frames} | Effective FPS: {frames / completed_at[-1]:.1f}")
    if completed_at[-1] - completed_at[0] >= 1:
        slowest = min(index - bisect_left(completed_at, ended - 1)
                      for index, ended in enumerate(completed_at) if ended - completed_at[0] >= 1)
        print(f"Fewest frames in a rolling 1 s window: {slowest}")
    print(f"Mean inference: {inference_mean:.2f} ms ({1000 / inference_mean:.1f} FPS)")
    print(f"Median inference: {statistics.median(inference_ms):.1f} ms")
    print(f"Frame read to result: p50 {statistics.median(total_ms):.1f} ms | p95 {p95:.1f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Directory exported with format=ncnn")
    parser.add_argument("--imgsz", nargs="+", type=int, default=[320],
                        help="NCNN export size, one square size or height and width")
    parser.add_argument("--video", type=Path, help="Local video file instead of a camera")
    parser.add_argument("--camera", choices=("usb", "csi"), default="csi")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    if args.frames < 1 or args.warmup < 0 or args.camera_index < 0:
        parser.error("--frames must be positive; --warmup and --camera-index must be nonnegative")
    if len(args.imgsz) > 2 or any(size <= 0 for size in args.imgsz):
        parser.error("--imgsz expects one positive size or a positive height and width")
    imgsz = args.imgsz[0] if len(args.imgsz) == 1 else tuple(args.imgsz)
    if not args.model.is_dir():
        parser.error(f"NCNN export directory not found: {args.model}")
    if args.video is not None and not args.video.is_file():
        parser.error(f"Video file not found: {args.video}")

    from ultralytics import YOLO

    model = YOLO(str(args.model), task="detect")
    if args.video is not None:
        import cv2

        video = cv2.VideoCapture(str(args.video))
        try:
            if not video.isOpened():
                parser.error(f"Could not open video: {args.video}")
            measure(model, lambda: video.read()[1], args.warmup, args.frames, imgsz)
        finally:
            video.release()
        return

    from rescue_vision import open_camera

    with open_camera(args.camera, args.camera_index) as read_frame:
        measure(model, read_frame, args.warmup, args.frames, imgsz)


if __name__ == "__main__":
    main()
