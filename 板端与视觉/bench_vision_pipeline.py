"""Measure the USB search loop using a simulated UART receiver."""

import argparse
from bisect import bisect_left
import json
from pathlib import Path
from statistics import quantiles
from threading import Event, Thread
from time import monotonic

import rescue_vision
from rescue_perception import DANGER_ROI, DETECT_CONFIDENCE, INBOX
from rescue_uart import Command, Mode, Team


class SerialSink:
    in_waiting = 0

    def __init__(self):
        self.writes = 0

    def read(self, _size):
        return b""

    def write(self, data):
        self.writes += 1
        return len(data)


class TimedState(rescue_vision.State):
    def __init__(self, limit, port):
        self.samples = []
        self.limit = limit
        self.port = port
        self.finished = Event()
        super().__init__()

    @property
    def result(self):
        return self._result

    @result.setter
    def result(self, value):
        self._result = value
        if value is not None and len(self.samples) < self.limit:
            self.samples.append((monotonic(), value.frame_at, self.port.writes))
            if len(self.samples) == self.limit:
                self.finished.set()

    def fail(self, error):
        super().fail(error)
        self.finished.set()


def measure(args):
    port = SerialSink()
    state = TimedState(args.frames + args.warmup, port)
    state.set_command(Command(Mode.SEARCH, Team.RED), monotonic())
    workers = [
        Thread(target=rescue_vision.process_frames, args=(state, args, True), daemon=True),
        Thread(target=rescue_vision.run_uart, args=(port, state), daemon=True),
    ]
    for worker in workers:
        worker.start()
    try:
        if not state.finished.wait(timeout=35 + state.limit / 15):
            raise TimeoutError(f"Received {len(state.samples)} of {state.limit} results")
        if state.error is not None:
            raise state.error
    finally:
        with state.changed:
            state.stop.set()
            state.changed.notify_all()
        for worker in workers:
            worker.join(timeout=3)
        if any(worker.is_alive() for worker in workers):
            raise RuntimeError("Worker did not exit")

    samples = state.samples[args.warmup:]
    completed = [finished for finished, _captured, _writes in samples]
    duration = completed[-1] - completed[0]
    if duration < 1:
        raise ValueError("Benchmark needs at least one complete second of results")
    # Immediately before each completed result, count the previous one-second window.
    minimum = min(i - bisect_left(completed, end - 1) for i, end in enumerate(completed)
                  if end - completed[0] >= 1)
    ages_ms = [(finished - captured) * 1000 for finished, captured, _writes in samples]
    return {
        "frames": len(samples),
        "fps": round((len(samples) - 1) / duration, 2),
        "min_rolling_1s_frames": minimum,
        "read_to_result_p95_ms": round(quantiles(ages_ms, n=20, method="inclusive")[18], 2),
        "simulated_serial_hz": round((samples[-1][2] - samples[0][2]) / duration, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--imgsz", type=int, nargs="+", required=True, metavar="SIZE")
    parser.add_argument("--arm-runtime", type=Path, metavar="LIBRARY")
    parser.add_argument("--stretch-input", action="store_true")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--frames", type=int, default=2100)
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--black-target-confidence", type=float, default=0.30)
    args = parser.parse_args()
    if len(args.imgsz) not in (1, 2) or min(args.imgsz) < 1:
        parser.error("--imgsz requires one square size or two sizes in height, width order")
    if args.frames < 2 or args.warmup < 0:
        parser.error("require at least two measured frames and a nonnegative warmup")
    if not DETECT_CONFIDENCE <= args.black_target_confidence <= 1:
        parser.error(f"--black-target-confidence must be between {DETECT_CONFIDENCE:.2f} and 1")
    args.imgsz = tuple(args.imgsz if len(args.imgsz) == 2 else args.imgsz * 2)
    args.labels = ("putong", "hexin", "shuangyuan", "danger")
    args.camera = "usb"
    args.inbox = INBOX
    args.danger_roi = DANGER_ROI
    args.material_side = "left"

    if args.arm_runtime is not None and args.stretch_input:
        parser.error("--arm-runtime requires letterbox preprocessing")
    print(json.dumps(measure(args)), flush=True)


if __name__ == "__main__":
    main()
