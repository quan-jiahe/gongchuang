"""Target selection and safe-zone alignment in the B3 camera image."""

from dataclasses import dataclass, replace
from enum import Enum

from rescue_uart import Command, Mode, Report, Target, Team


WIDTH, HEIGHT = 640, 480
INBOX = (0.32, 0.72, 0.68, 1.0)
DANGER_ROI = (0.23, 0.50, 0.77, 1.0)
DETECT_CONFIDENCE = 0.20
TARGET_CONFIDENCE = 0.40


class Block(Enum):
    GREEN = "green"
    BLACK = "black"
    ORANGE = "orange"
    DANGER = "danger"


NAV_TARGETS = {Block.GREEN: Target.GREEN, Block.BLACK: Target.BLACK, Block.ORANGE: Target.ORANGE}


@dataclass(frozen=True)
class Detection:
    block: Block
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def x(self) -> float:
        return (self.x1 + self.x2) / 2


def _in_scoop(detection: Detection, roi) -> bool:
    x1, y1, x2, y2 = roi
    return x1 * WIDTH <= detection.x <= x2 * WIDTH and y1 * HEIGHT <= detection.y2 <= y2 * HEIGHT


def _overlaps(detection: Detection, roi) -> bool:
    x1, y1, x2, y2 = roi
    return (
        detection.x2 > x1 * WIDTH and detection.x1 < x2 * WIDTH
        and detection.y2 > y1 * HEIGHT and detection.y1 < y2 * HEIGHT
    )


def _destination(load: list[Detection], first_trip: bool) -> Target:
    types = [d.block for d in load]
    if first_trip:
        return Target.MATERIAL_SIDE if types == [Block.GREEN] else Target.NONE
    if types == [Block.ORANGE]:
        return Target.CASUALTY_SIDE
    if 1 <= len(types) <= 3 and all(t in (Block.GREEN, Block.BLACK) for t in types):
        return Target.MATERIAL_SIDE
    return Target.NONE


def _path_clear(target: Detection, detections: list[Detection], single: bool) -> bool:
    for other in detections:
        if other is target or (other.block != Block.DANGER and not single):
            continue
        if other.y2 < target.y2 - 0.04 * HEIGHT:
            continue
        fraction = min(1.0, (HEIGHT - other.y2) / max(1.0, HEIGHT - target.y2))
        path_x = WIDTH / 2 + (target.x - WIDTH / 2) * fraction
        clearance = (target.x2 - target.x1 + other.x2 - other.x1) / 2 + 8
        if abs(other.x - path_x) < clearance:
            return False
    return True


def _lip_y(purple, rect, cv2) -> int | None:
    x, y, w, h = rect
    x0, x1 = x + w // 5, x + w - w // 5
    y0 = y + h - max(2, h // 10)
    y1 = min(HEIGHT, y + h + h // 2)
    if y1 <= y0:
        return None
    rows = cv2.reduce(purple[y0:y1, x0:x1], 1, cv2.REDUCE_AVG).ravel()
    visible = (rows >= 100).nonzero()[0]
    return y0 + int(visible[len(visible) // 2]) if len(visible) else None


def delivery_point(frame, team: Team, destination: Target, material_side: str) -> tuple[int, int] | None:
    import cv2

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    if team == Team.RED:
        panels = cv2.bitwise_or(
            cv2.inRange(hsv, (0, 85, 65), (12, 255, 255)),
            cv2.inRange(hsv, (169, 85, 65), (179, 255, 255)),
        )
    else:
        panels = cv2.inRange(hsv, (96, 90, 65), (127, 255, 255))
    purple = cv2.inRange(hsv, (128, 65, 50), (165, 255, 255))
    dark = cv2.inRange(hsv, (0, 0, 0), (179, 255, 70))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    panels = cv2.morphologyEx(panels, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(panels, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = sorted(contours, key=cv2.contourArea, reverse=True)[:6]
    rects = sorted(cv2.boundingRect(c) for c in largest if cv2.contourArea(c) >= 500)

    best_score = 0
    best_point = None
    for i, left in enumerate(rects):
        lx, ly, lw, lh = left
        for right in rects[i + 1:]:
            rx, ry, rw, rh = right
            gap = rx - (lx + lw)
            top, bottom = max(ly, ry), min(ly + lh, ry + rh)
            if not 2 <= gap <= 0.40 * min(lw, rw) or bottom - top < 0.55 * min(lh, rh):
                continue
            divider = dark[top:bottom, lx + lw:rx]
            if cv2.countNonZero(divider) < 0.55 * divider.size:
                continue
            left_lip, right_lip = _lip_y(purple, left, cv2), _lip_y(purple, right, cv2)
            if left_lip is None or right_lip is None:
                continue
            score = lw * lh + rw * rh
            if score > best_score:
                aim_left = (destination == Target.MATERIAL_SIDE) == (material_side == "left")
                best_point = (lx + lw // 2, left_lip) if aim_left else (rx + rw // 2, right_lip)
                best_score = score
    return best_point


def assess(frame, detections, command: Command, first_trip: bool, inbox=INBOX,
           danger_roi=DANGER_ROI, material_side="left", *, black_target_confidence=TARGET_CONFIDENCE) -> Report:
    load = [d for d in detections if _in_scoop(d, inbox)]
    danger = any(d.block == Block.DANGER and _overlaps(d, danger_roi) for d in detections)
    neutral = Report(in_box=min(255, len(load)), danger=danger)
    if danger or any(d.confidence < TARGET_CONFIDENCE for d in load):
        return neutral

    destination = _destination(load, first_trip)
    if command.mode == Mode.DELIVERY:
        if destination == Target.NONE:
            return neutral
        point = delivery_point(frame, command.team, destination, material_side)
        if point is None:
            return neutral
        x, y = point
        return replace(neutral, target=destination, x_error=round(x - WIDTH / 2), y_pos=y)

    if load and destination == Target.NONE:
        return neutral
    black_threshold = black_target_confidence if command.mode == Mode.SEARCH and not load else TARGET_CONFIDENCE
    candidates = [
        d for d in (load or detections)
        if d.block in NAV_TARGETS
        and d.confidence >= (black_threshold if d.block == Block.BLACK else TARGET_CONFIDENCE)
        and (not first_trip or d.block == Block.GREEN)
        and _path_clear(d, detections, single=first_trip or d.block == Block.ORANGE)
    ]
    if not candidates:
        return neutral
    target = max(candidates, key=lambda d: d.y2 - 0.35 * abs(d.x - WIDTH / 2))
    return replace(neutral, target=NAV_TARGETS[target.block],
                   x_error=round(target.x - WIDTH / 2), y_pos=round(target.y2))


class Detector:
    def __init__(self, model_path, labels, imgsz=320, *, stretch_input=False):
        from ultralytics import YOLO

        self.model = YOLO(str(model_path), task="detect")
        self.imgsz = imgsz
        self.stretch_input = stretch_input
        names = self.model.names
        by_name = {name: index for index, name in names.items()}
        if len(set(labels)) != len(Block) or any(name not in by_name for name in labels):
            available = ", ".join(names.values())
            raise ValueError(f"Expected four distinct rescue labels {labels}; model labels: {available}")
        self.classes = {by_name[name]: block for name, block in zip(labels, Block)}

    def detect(self, frame) -> list[Detection]:
        image = frame
        if self.stretch_input:
            import cv2

            height, width = (self.imgsz, self.imgsz) if isinstance(self.imgsz, int) else self.imgsz
            image = cv2.resize(frame, (width, height))
        result = self.model.predict(
            image, imgsz=self.imgsz, rect=False, device="cpu", verbose=False,
            conf=DETECT_CONFIDENCE, classes=list(self.classes),
        )[0]
        if self.stretch_input and tuple(self.model.predictor.imgsz) != image.shape[:2]:
            raise ValueError("--stretch-input requires --imgsz to match the NCNN export size")
        scale_x = frame.shape[1] / image.shape[1]
        scale_y = frame.shape[0] / image.shape[0]
        return [Detection(self.classes[int(index)], confidence, x1 * scale_x, y1 * scale_y,
                          x2 * scale_x, y2 * scale_y)
                for x1, y1, x2, y2, confidence, index in result.boxes.data.cpu().tolist()
                if int(index) in self.classes]


class ArmDetector:
    def __init__(self, session, labels, imgsz):
        from ultralytics.data.augment import LetterBox

        self.session = session
        self.shape = tuple(session.input_shape[2:])
        requested_shape = (imgsz, imgsz) if isinstance(imgsz, int) else tuple(imgsz)
        if requested_shape != self.shape:
            raise ValueError("--imgsz must match the converted Arm model")
        names = tuple(name for name in session.class_names if not name.startswith("unused_"))
        if tuple(session.class_names[:len(names)]) != names:
            raise ValueError("Unused classes must follow the trained classes")
        if len(set(labels)) != len(Block) or any(name not in names for name in labels):
            raise ValueError(f"Expected four distinct rescue labels {labels}; model labels: {', '.join(names)}")
        self.channels = 4 + len(names)
        self.classes = {names.index(name): block for name, block in zip(labels, Block)}
        self.letterbox = LetterBox(self.shape, auto=False)

    def detect(self, frame) -> list[Detection]:
        import cv2
        import numpy as np
        import torch
        from ultralytics.utils import nms, ops

        image = self.letterbox(image=frame)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)[None]
        tensor /= np.float32(255)
        raw = self.session.execute(tensor)
        with torch.inference_mode():
            boxes = nms.non_max_suppression(
                torch.from_numpy(raw[:, :self.channels]),
                conf_thres=DETECT_CONFIDENCE, iou_thres=0.45, classes=list(self.classes),
            )[0]
            boxes[:, :4] = ops.scale_boxes(self.shape, boxes[:, :4], frame.shape[:2])
        return [Detection(self.classes[int(cls)], score, x1, y1, x2, y2)
                for x1, y1, x2, y2, score, cls in boxes.tolist()]
