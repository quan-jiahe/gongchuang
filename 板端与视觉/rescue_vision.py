"""Raspberry Pi camera, YOLO/OpenCV and UART service for the B3 rescue robot."""

import argparse
import sys
import threading
import time
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path

from rescue_perception import (
    DANGER_ROI, DETECT_CONFIDENCE, HEIGHT, INBOX, TARGET_CONFIDENCE, WIDTH, ArmDetector, Block, Detector,
    assess,
)
from rescue_uart import Command, CommandStream, Mode, Report, Team, encode_report


REPORT_PERIOD = 0.050
MAX_FRAME_AGE = 0.200
LOG_PERIOD = 0.200


@dataclass(frozen=True)
class Request:
    command: Command
    received_at: float
    first_trip: bool


@dataclass(frozen=True)
class Frame:
    received_at: float
    image: object


@dataclass(frozen=True)
class Result:
    request: Request
    frame_at: float
    report: Report


@dataclass
class State:
    changed: threading.Condition = field(default_factory=threading.Condition)
    stop: threading.Event = field(default_factory=threading.Event)
    request: Request | None = None
    frame: Frame | None = None
    result: Result | None = None
    error: Exception | None = None

    def set_command(self, command: Command, now: float) -> bool:
        with self.changed:
            previous = self.request
            if previous is not None and previous.command == command:
                return False
            same_team = previous is not None and previous.command.team == command.team
            first_trip = command.mode == Mode.FIRST_GREEN
            if command.mode == Mode.DELIVERY:
                first_trip = previous.first_trip if same_team else True
            self.request = Request(command, now, first_trip)
            self.result = None
            self.changed.notify_all()
            return True

    def fail(self, error: Exception):
        with self.changed:
            self.error = error
            self.changed.notify_all()


@contextmanager
def open_camera(kind: str, index: int):
    if kind == "csi":
        from picamera2 import Picamera2

        camera = Picamera2(index)
        try:
            # Picamera2's RGB888 layout is BGR in an OpenCV array.
            config = camera.create_video_configuration(
                main={"size": (WIDTH, HEIGHT), "format": "RGB888"}, queue=False
            )
            camera.configure(config)
            camera.start()
            yield camera.capture_array
        finally:
            camera.close()
    else:
        import cv2

        capture = cv2.VideoCapture(index, cv2.CAP_V4L2)
        try:
            if not capture.isOpened():
                raise RuntimeError(f"Cannot open USB camera /dev/video{index}")
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            yield lambda: capture.read()[1]
        finally:
            capture.release()


def camera_frames(state: State, args):
    with open_camera(args.camera, args.camera_index) as read_frame:
        missed = 0
        while not state.stop.is_set():
            image = read_frame()
            if image is None:
                missed += 1
                if missed >= 10:
                    raise RuntimeError("Camera did not deliver 10 consecutive frames")
                state.stop.wait(0.01)
                continue
            missed = 0
            yield Frame(time.monotonic(), image)


def capture_frames(state: State, args):
    try:
        for frame in camera_frames(state, args):
            with state.changed:
                state.frame = frame
                state.changed.notify_all()
    except Exception as error:
        state.fail(error)


def latest_requests(state: State):
    previous_frame = None
    while not state.stop.is_set():
        with state.changed:
            state.changed.wait_for(lambda: state.stop.is_set() or (
                state.request is not None and state.frame is not None
                and state.frame is not previous_frame
                and state.frame.received_at >= state.request.received_at
            ))
            if state.stop.is_set():
                return
            frame, request = state.frame, state.request
        previous_frame = frame
        yield frame, request


def sequential_requests(state: State, args):
    with closing(camera_frames(state, args)) as frames:
        previous_request = None
        while not state.stop.is_set():
            with state.changed:
                state.changed.wait_for(lambda: state.stop.is_set() or state.request is not None)
                if state.stop.is_set():
                    return
                request = state.request
            if previous_request is not None and request is not previous_request:
                # The USB driver's one queued frame may predate the new command.
                if next(frames, None) is None:
                    return
            previous_request = request
            frame = next(frames, None)
            if frame is None:
                return
            yield frame, request


@contextmanager
def open_detector(args):
    runtime = getattr(args, "arm_runtime", None)
    stretch_input = getattr(args, "stretch_input", False)
    if runtime is None:
        yield Detector(args.model, args.labels, imgsz=args.imgsz, stretch_input=stretch_input)
        return
    if stretch_input:
        raise ValueError("The Arm runtime requires letterbox preprocessing")
    from arm_yolo26n import Yolo26nTensorSession

    with Yolo26nTensorSession(runtime=runtime, model=args.model) as session:
        yield ArmDetector(session, args.labels, args.imgsz)


def process_frames(state: State, args, sequential=False):
    try:
        import cv2

        detect_only = getattr(args, "detect_only", False)
        log_at = 0.0
        requests = sequential_requests(state, args) if sequential else latest_requests(state)
        with open_detector(args) as detector, closing(requests):
            for frame, request in requests:
                if state.stop.is_set() or time.monotonic() - frame.received_at > MAX_FRAME_AGE:
                    continue
                image = frame.image
                if image.shape[:2] != (HEIGHT, WIDTH):
                    image = cv2.resize(image, (WIDTH, HEIGHT))
                detections = detector.detect(image)
                report = assess(image, detections, request.command, request.first_trip,
                                args.inbox, args.danger_roi, args.material_side,
                                black_target_confidence=args.black_target_confidence)
                now = time.monotonic()
                if detect_only and now >= log_at and now - frame.received_at <= MAX_FRAME_AGE:
                    objects = ",".join(f"{d.block.value}:{d.confidence:.2f}" for d in detections) or "none"
                    print(f"{report_line(request.command.mode, report)} Objects={objects}", flush=True)
                    log_at = now + LOG_PERIOD
                with state.changed:
                    if state.request is request:
                        state.result = Result(request, frame.received_at, report)
                        state.changed.notify_all()
    except Exception as error:
        state.fail(error)


def fresh_report(request: Request, result: Result | None, now: float) -> Report:
    if result is not None and result.request is request and now - result.frame_at <= MAX_FRAME_AGE:
        return result.report
    return Report()


def report_line(mode: Mode, report: Report) -> str:
    return (f"Mode={int(mode)} Class={int(report.target)} X_err={report.x_error} "
            f"Y_pos={report.y_pos} InBox={report.in_box} Danger={int(report.danger)}")


def run_uart(port, state: State, uart_test: bool = False, *, log_reports: bool = False):
    decoder = CommandStream()
    send_at = 0.0
    log_at = 0.0
    request = None
    try:
        while not state.stop.is_set():
            chunk = port.read(min(512, max(1, port.in_waiting)))
            for command in decoder.feed(chunk):
                if state.set_command(command, time.monotonic()):
                    send_at = 0.0
                    if uart_test:
                        packet = encode_report(command.mode, Report())
                        print(f"Mode={int(command.mode)} Team={int(command.team)} -> {packet.hex(' ').upper()}",
                              flush=True)

            with state.changed:
                request, result, error = state.request, state.result, state.error
            if error is not None:
                raise RuntimeError(f"Vision worker failed: {error}") from error
            now = time.monotonic()
            if request is not None and now >= send_at:
                report = fresh_report(request, result, now)
                packet = encode_report(request.command.mode, report)
                if port.write(packet) != len(packet):
                    raise OSError("Incomplete UART report")
                send_at = now + REPORT_PERIOD
                if log_reports and now >= log_at:
                    print(report_line(request.command.mode, report), flush=True)
                    log_at = now + LOG_PERIOD
            state.stop.wait(0.005)
    finally:
        if request is not None:
            with suppress(OSError):
                port.write(encode_report(request.command.mode, Report()))


def test_camera(args):
    import cv2

    with open_camera(args.camera, args.camera_index) as read_frame:
        started = time.perf_counter()
        for _ in range(30):
            image = read_frame()
            if image is None:
                raise RuntimeError("Camera opened but did not return an image")
        fps = 30 / (time.perf_counter() - started)
    height, width = image.shape[:2]
    preview = cv2.resize(image, (WIDTH, HEIGHT))
    for roi, label, color in ((args.danger_roi, "Danger", (0, 165, 255)),
                              (args.inbox, "InBox", (0, 255, 0))):
        x1, y1, x2, y2 = roi
        top_left = (round(x1 * (WIDTH - 1)), round(y1 * (HEIGHT - 1)))
        bottom_right = (round(x2 * (WIDTH - 1)), round(y2 * (HEIGHT - 1)))
        cv2.rectangle(preview, top_left, bottom_right, color, 2)
        cv2.putText(preview, label, (top_left[0], top_left[1] + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if not cv2.imwrite(str(args.camera_test), preview):
        raise OSError(f"Could not save camera preview: {args.camera_test}")
    print(f"Captured {width}x{height} at {fps:.1f} FPS. ROI preview: {args.camera_test}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/ttyAMA0")
    parser.add_argument("--baud", type=int, default=115200)
    tests = parser.add_mutually_exclusive_group()
    tests.add_argument("--uart-test", action="store_true", help="Run serial RX/TX with neutral reports only")
    tests.add_argument("--camera-test", type=Path, metavar="IMAGE", help="Save a camera preview with ROI overlays")
    tests.add_argument("--detect-only", action="store_true", help="Log Demo 01 detections without opening UART")
    parser.add_argument("--log-reports", action="store_true", help="Print outgoing report fields for calibration")
    parser.add_argument("--camera", choices=("usb", "csi"), default="usb")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--sequential-camera", action="store_true",
                        help="Read and infer in the same worker to reduce camera decoding load")
    parser.add_argument("--model", type=Path, default=Path("yolo11n_ncnn_model"))
    parser.add_argument("--arm-runtime", type=Path, metavar="LIBRARY",
                        help="Arm YOLO26n shared library for an Arm model directory")
    parser.add_argument("--imgsz", nargs="+", type=int, default=[320],
                        help="Model export size, one square size or height and width")
    parser.add_argument("--stretch-input", action="store_true",
                        help="Resize directly to the NCNN input and map detections back to camera pixels")
    parser.add_argument("--labels", nargs=4, metavar=("GREEN", "BLACK", "ORANGE", "DANGER"),
                        default=tuple(block.value for block in Block))
    parser.add_argument("--black-target-confidence", type=float, default=TARGET_CONFIDENCE,
                        help="Black target confidence when searching with an empty scoop (default: %(default).2f)")
    parser.add_argument("--inbox", nargs=4, type=float, default=INBOX,
                        metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--danger-roi", nargs=4, type=float, default=DANGER_ROI,
                        metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--material-side", choices=("left", "right"), default="left")
    args = parser.parse_args(argv)
    if args.baud <= 0 or args.camera_index < 0:
        parser.error("Baud must be positive and camera index must be nonnegative")
    if len(args.imgsz) > 2 or any(size <= 0 for size in args.imgsz):
        parser.error("--imgsz expects one positive size or a positive height and width")
    args.imgsz = args.imgsz[0] if len(args.imgsz) == 1 else tuple(args.imgsz)
    if not DETECT_CONFIDENCE <= args.black_target_confidence <= 1:
        parser.error(f"--black-target-confidence must be between {DETECT_CONFIDENCE:.2f} and 1")
    for name, (x1, y1, x2, y2) in (("--inbox", args.inbox), ("--danger-roi", args.danger_roi)):
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            parser.error(f"{name} must be an ordered rectangle with coordinates from 0 to 1")
    if not (args.uart_test or args.camera_test):
        if args.arm_runtime is None and (
            not args.model.is_dir() or not args.model.name.endswith("_ncnn_model")
        ):
            parser.error("--model must be an existing directory exported as *_ncnn_model")
        if args.arm_runtime is not None:
            if args.stretch_input:
                parser.error("--arm-runtime requires letterbox preprocessing")
            if not args.arm_runtime.is_file() or not (args.model / "manifest.json").is_file():
                parser.error("--arm-runtime requires an existing library and converted model directory")

    state = State()
    workers = []
    try:
        if args.camera_test:
            test_camera(args)
            return 0
        if args.detect_only:
            print("Demo 01 detection logs. UART disabled.", flush=True)
            state.set_command(Command(Mode.FIRST_GREEN, Team.RED), time.monotonic())
            process_frames(state, args, sequential=True)
            if state.error is not None:
                raise RuntimeError(f"Vision failed: {state.error}") from state.error
            return 0
        import serial

        with serial.Serial(args.port, args.baud, timeout=0, write_timeout=0.05) as port:
            if not args.uart_test:
                work = [(process_frames, (state, args, args.sequential_camera))]
                if not args.sequential_camera:
                    work.insert(0, (capture_frames, (state, args)))
                for target, worker_args in work:
                    worker = threading.Thread(target=target, args=worker_args, daemon=True)
                    worker.start()
                    workers.append(worker)
            print(f"UART {args.port} at {args.baud} 8N1. Waiting for an STM32 command.", flush=True)
            run_uart(port, state, args.uart_test, log_reports=args.log_reports)
    except KeyboardInterrupt:
        return 0
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        with state.changed:
            state.stop.set()
            state.changed.notify_all()
        for worker in workers:
            worker.join(timeout=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
