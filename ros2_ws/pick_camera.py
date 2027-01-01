"""3-Zone Perspective-Trapezoid Ground Foot-Point Observer for B3 Rescue Pickup (640x480 native)."""
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src/b3_robot'))
from b3_robot.recording import CameraLog, encode
from gate_samples import read_frame
from green_samples import open_camera

# Calibrated H2=0° fork inner edges from gate_pixels.py (640x480 native):
#   LEFT:  (58, 479) -> (121, 338)
#   RIGHT: (531, 479) -> (482, 338)
#   APEX:  (287, 246)
APEX_X = 287.0
APEX_Y = 246.0
CENTER_X = 300.0

POCKET_Y1, POCKET_Y2 = 330, 478
CORR_Y1 = 100
SAFE_CLOSE_Y = 415       # Foot-point Y >= 415 guarantees cube base is behind V-tip

# Calibrated single-green floor area bounds inside Zone A
GREEN_MIN_PX = 10000
GREEN_MAX_PX = 41000
MAX_FOREIGN_PX = 140


def fork_left_x(y):
    """Perspective extension of calibrated left fork inner edge: (58,479) -> (121,338)."""
    return 121.0 + (float(y) - 338.0) * (58.0 - 121.0) / (479.0 - 338.0)


def fork_right_x(y):
    """Perspective extension of calibrated right fork inner edge: (531,479) -> (482,338)."""
    return 482.0 + (float(y) - 338.0) * (531.0 - 482.0) / (479.0 - 338.0)


def corridor_center_x(y):
    return 0.5 * (fork_left_x(y) + fork_right_x(y))


def _clean_boxes(boxes):
    """Filter valid boxes (conf >= 0.40) and drop nested duplicate green detections."""
    valid = []
    for b in boxes:
        x1, y1, x2, y2 = b['xyxy']
        if not all(map(math.isfinite, (x1, y1, x2, y2))):
            continue
        if not (0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480):
            continue
        if b.get('confidence', 1.0) < 0.40:
            continue
        valid.append(b)
    keep = []
    for i, a in enumerate(valid):
        if a['kind'] == 'green':
            ax1, ay1, ax2, ay2 = a['xyxy']
            a_area = max(1.0, (ax2 - ax1) * (ay2 - ay1))
            nested = False
            for j, b in enumerate(valid):
                if i == j or b['kind'] != 'green':
                    continue
                bx1, by1, bx2, by2 = b['xyxy']
                b_area = (bx2 - bx1) * (by2 - by1)
                if b_area <= a_area * 1.15:
                    continue
                inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
                if inter / a_area >= 0.65:
                    nested = True
                    break
            if nested:
                continue
        keep.append(a)
    return keep


def _foot(box):
    x1, y1, x2, y2 = box['xyxy']
    return (x1 + x2) * 0.5, float(y2)


def _overlap_ratio_x(x1, x2, rx1, rx2):
    w = max(1.0, x2 - x1)
    return max(0.0, min(x2, rx2) - max(x1, rx1)) / w


def _in_zone_a(box):
    """True if block's ground foot-point is inside Pocket Trapezoid Zone A (y >= 285)."""
    x1, y1, x2, y2 = box['xyxy']
    fx, fy = (x1 + x2) * 0.5, float(y2)
    if fy < POCKET_Y1:
        return False
    lx, rx = fork_left_x(fy) + 12.0, fork_right_x(fy) - 12.0
    if lx <= fx <= rx:
        return True
    if fy >= 355 and _overlap_ratio_x(x1, x2, lx, rx) >= 0.40:
        return True
    return False


def _in_zone_b(box):
    """True if block's ground foot-point is inside Perspective Corridor Trapezoid Zone B."""
    x1, y1, x2, y2 = box['xyxy']
    fx, fy = (x1 + x2) * 0.5, float(y2)
    if _in_zone_a(box) or fy < CORR_Y1 or fy >= POCKET_Y1:
        return False
    lx, rx = fork_left_x(fy), fork_right_x(fy)
    if box['kind'] == 'danger':
        # Danger prism gets a 15px safety buffer outside the fork perspective lines
        return fy >= 130 and x2 >= lx - 15.0 and x1 <= rx + 15.0
    return lx <= fx <= rx


def _pocket_hsv_counts(image):
    """Count green and foreign (orange/blue) pixels inside Zone A trapezoid mask."""
    if image is None or image.shape != (480, 640, 3):
        return 0, 0
    # Crop bounding box of Zone A trapezoid (y=285..478, x=60..530) for fast HSV
    x1, x2 = 60, 530
    roi = image[POCKET_Y1:POCKET_Y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    kernel = np.ones((3, 3), np.uint8)

    # Trapezoid mask inset 10px from fork inner edges & y<=468 to exclude chassis tape/wires
    y_bot = min(POCKET_Y2 - 10, 468)
    poly = np.array([
        [round(fork_left_x(POCKET_Y1) + 10) - x1, 0],
        [round(fork_right_x(POCKET_Y1) - 10) - x1, 0],
        [round(fork_right_x(y_bot) - 10) - x1, y_bot - POCKET_Y1],
        [round(fork_left_x(y_bot) + 10) - x1, y_bot - POCKET_Y1],
    ], dtype=np.int32)
    tmask = np.zeros(roi.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(tmask, poly, 255)

    green = cv2.morphologyEx(cv2.inRange(hsv, (36, 48, 38), (91, 255, 255)), cv2.MORPH_OPEN, kernel) & tmask
    bright = cv2.countNonZero(green)
    if bright > 5000:
        dim = cv2.morphologyEx(cv2.inRange(hsv, (40, 65, 20), (85, 255, 255)), cv2.MORPH_OPEN, kernel) & tmask
        if cv2.countNonZero(dim & ~green) > 600:
            _, labels, stats, _ = cv2.connectedComponentsWithStats(dim | green)
            seeds = np.bincount(labels[green > 0], minlength=len(stats))
            green |= np.uint8((seeds > 1200)[labels]) * 255
    orange = cv2.morphologyEx(cv2.inRange(hsv, (3, 110, 80), (25, 255, 255)), cv2.MORPH_OPEN, kernel) & tmask
    blue = cv2.morphologyEx(cv2.inRange(hsv, (92, 65, 85), (130, 255, 255)), cv2.MORPH_OPEN, kernel) & tmask
    return int(cv2.countNonZero(green)), int(cv2.countNonZero(orange | blue))


def _bar_blocker_side(clean, exclude=None):
    """Return 'left' or 'right' if another block sits directly under the V-gate landing bar."""
    for nb in clean:
        if nb is exclude or nb['kind'] == 'danger':
            continue
        nx1, ny1, nx2, ny2 = nb['xyxy']
        nfx, nfy = (nx1 + nx2) * 0.5, float(ny2)
        if not (255 <= nfy <= 435):
            continue
        lx, rx = fork_left_x(nfy), fork_right_x(nfy)
        # Straddling or sitting right on the right V-gate bar (like 23.214s green 0.61)
        if nfx >= CENTER_X and nx1 <= rx + 18.0 and nx2 >= rx - 55.0:
            return 'right'
        # Straddling or sitting right on the left V-gate bar
        if nfx < CENTER_X and nx2 >= lx - 18.0 and nx1 <= lx + 55.0:
            return 'left'
    return None


def _check_crowding(target, all_boxes, far):
    """Use the two fork-inner perspective lines [L(y), R(y)] to decide if a neighbor is separated or blocking."""
    gx1, gy1, gx2, gy2 = target['xyxy']
    gw, gh = max(1.0, gx2 - gx1), max(1.0, gy2 - gy1)
    gcx = (gx1 + gx2) * 0.5
    shift = (305.0 if far else corridor_center_x(gy2)) - gcx

    crowded = []
    for nb in all_boxes:
        if nb is target or nb['kind'] == 'danger':
            continue
        nx1, ny1, nx2, ny2 = nb['xyxy']
        if ny2 < gy1 - 0.55 * gh or ny1 > gy2 + 0.55 * gh:
            continue
        horiz_gap = max(nx1 - gx2, gx1 - nx2)
        if far:
            if horiz_gap > 0.55 * gw:
                continue
        else:
            lx, rx = fork_left_x(ny2), fork_right_x(ny2)
            s_nx1, s_nx2 = nx1 + shift, nx2 + shift
            if horiz_gap > 0.85 * gw or s_nx1 >= rx - 12.0 or s_nx2 <= lx + 12.0:
                continue
        dist = abs((nx1 + nx2) * 0.5 - gcx)
        crowded.append((dist, horiz_gap, nx1, ny1, nx2, ny2))

    if not crowded:
        return None
    crowded.sort(key=lambda item: item[0])
    _, horiz_gap, nx1, ny1, nx2, ny2 = crowded[0]
    nb_cx = (nx1 + nx2) * 0.5

    # 3+ block pile OR tight side-by-side pair -> V-tip closed-gate wedge!
    is_pile = len(crowded) >= 2
    is_tight_pair = horiz_gap <= 0.45 * gw and abs(ny2 - gy2) <= 0.48 * gh
    if is_pile or is_tight_pair:
        seam_x = (gx2 + nx1) * 0.5 if nb_cx >= gcx else (nx2 + gx1) * 0.5
        ref_x = 305.0 if far else APEX_X
        return dict(layout='V', cx=seam_x, dx=seam_x - ref_x, bottom=max(gy2, ny2))

    fork = 'right' if nb_cx >= gcx else 'left'
    return dict(layout='FORK', fork=fork, cx=gcx, dx=gcx - corridor_center_x(gy2), bottom=gy2)


class Observer:
    def __init__(self):
        self.mode = None
        self.pick_x = None
        self.single_streak = 0
        self.single_since = None

    def _reset_single(self):
        self.single_streak = 0
        self.single_since = None

    def observe(self, mode, image, boxes, stamp, now):
        if mode != self.mode:
            self.mode = mode
            self.pick_x = None
            self._reset_single()

        out = dict(mode=mode, stamp=stamp)
        if mode == 'WAIT':
            return out

        clean = _clean_boxes(boxes)
        greens = [b for b in clean if b['kind'] == 'green']
        dangers = [b for b in clean if b['kind'] == 'danger']

        # --- FAR mode (H2=50°): find green, ignore peripheral danger outside corridor ---
        if mode == 'FAR':
            corridor_dangers = [d for d in dangers if 160 <= _foot(d)[0] <= 440 and _foot(d)[1] >= 250]
            if corridor_dangers:
                nearest_d = max(corridor_dangers, key=lambda d: _foot(d)[1])
                fx, fy = _foot(nearest_d)
                return dict(out, veto='OBSTACLE_danger',
                            fork='left' if fx < 305 else 'right',
                            reason='FAR_CORRIDOR_DANGER', bottom=fy)

            cands = []
            for g in greens:
                if g.get('confidence', 1.0) < 0.45:
                    continue
                gx1, gy1, gx2, gy2 = g['xyxy']
                gw, gh = gx2 - gx1, gy2 - gy1
                fx, fy = _foot(g)
                near_danger = any(
                    max(d['xyxy'][0] - gx2, gx1 - d['xyxy'][2]) < 0.8 * gw
                    and abs(d['xyxy'][3] - gy2) < 0.8 * gh
                    for d in dangers
                )
                if near_danger:
                    continue
                hyst = -60.0 if self.pick_x is not None and abs(fx - self.pick_x) < 90 else 0.0
                score = abs(fx - 305.0) - 0.35 * fy + hyst
                cands.append((score, g, fx, fy))

            if not cands:
                return dict(out, veto='NO_ISOLATED_GREEN', reason='FAR_NO_GREEN')

            _, best_g, fx, fy = min(cands, key=lambda item: item[0])
            self.pick_x = fx
            crowd = _check_crowding(best_g, clean, far=True)
            if crowd and crowd['layout'] == 'V':
                out.update(crowd, confidence=best_g.get('confidence', 1.0), reason='FAR_V_PAIR')
            else:
                out.update(cx=fx, dx=fx - 305.0, bottom=fy, foot_y=fy,
                           confidence=best_g.get('confidence', 1.0), reason='FAR_GREEN')
            return out

        # --- H2=0° Downward Modes: CHECK / WEDGE / NEAR ---
        green_px, foreign_px = _pocket_hsv_counts(image)
        out.update(green_px=green_px, foreign_px=foreign_px)

        zone_a = [b for b in clean if _in_zone_a(b)]
        zone_a_greens = [b for b in zone_a if b['kind'] == 'green']
        zone_a_others = [b for b in zone_a if b['kind'] != 'green']

        # --- CHECK mode (gate FLAT=120°): verify clean single green inside Zone A ---
        if mode == 'CHECK':
            if any(b['kind'] == 'danger' for b in zone_a):
                return dict(out, inside=False, error='FOREIGN', reason='CHECK_DANGER')
            if foreign_px >= MAX_FOREIGN_PX or zone_a_others:
                return dict(out, inside=False, error='FOREIGN', reason='CHECK_FOREIGN')
            if green_px > GREEN_MAX_PX or len(zone_a_greens) > 1:
                return dict(out, inside=False, error='AREA_HIGH', reason='CHECK_MULTI')
            if green_px < GREEN_MIN_PX:
                return dict(out, inside=False, error='EMPTY', reason='CHECK_EMPTY')
            fx, fy = _foot(zone_a_greens[0]) if zone_a_greens else (CENTER_X, 450.0)
            return dict(out, inside=True, cx=fx, bottom=fy, foot_y=fy, reason='CHECK_SINGLE_OK')

        # --- WEDGE mode (gate FLAT=120°): one-shot V-tip seam tracking ---
        if mode == 'WEDGE':
            if any(_in_zone_a(d) or _in_zone_b(d) for d in dangers):
                return dict(out, veto='OBSTACLE_danger', reason='WEDGE_DANGER')
            if foreign_px < MAX_FOREIGN_PX and GREEN_MIN_PX <= green_px <= GREEN_MAX_PX and len(zone_a_others) == 0:
                return dict(out, pocket='SINGLE', reason='WEDGE_CAPTURED', cx=CENTER_X, bottom=450.0)
            best = None
            for g in greens:
                crowd = _check_crowding(g, clean, far=False)
                if crowd and crowd['layout'] == 'V':
                    score = abs(crowd['dx']) - 0.2 * crowd['bottom']
                    if best is None or score < best[0]:
                        best = (score, crowd)
            if best:
                out.update(best[1], pocket='DOWN', reason='WEDGE_SEAM')
                return out
            if len(greens) >= 2:
                sg = sorted(greens, key=lambda b: b['xyxy'][0])
                gap = sg[1]['xyxy'][0] - sg[0]['xyxy'][2]
                if gap >= 45:
                    return dict(out, pocket='DOWN', layout='APART', gap_px=round(gap), reason='WEDGE_APART')
            return dict(out, pocket='DOWN', reason='WEDGE_NO_SEAM')

        # --- NEAR mode (gate OPEN=210°, H2=0°): Perspective-Trapezoid Foot-Point Decision ---
        # 1. Corridor / Pocket Danger ONLY (outside fork perspective lines is ignored!)
        blocking_dangers = [d for d in dangers if _in_zone_a(d) or _in_zone_b(d)]
        if blocking_dangers:
            self._reset_single()
            nearest_d = max(blocking_dangers, key=lambda d: _foot(d)[1])
            fx, fy = _foot(nearest_d)
            return dict(out, veto='OBSTACLE_danger',
                        fork='left' if fx < corridor_center_x(fy) else 'right',
                        pocket='BLOCKED', reason='CORRIDOR_DANGER', bottom=fy)

        # 2. Zone A Overflow / Contamination -> HARD RULE: NEVER push forward, NEVER close gate!
        if len(zone_a) >= 2 or zone_a_others or foreign_px >= MAX_FOREIGN_PX or green_px >= GREEN_MAX_PX:
            self._reset_single()
            return dict(out, pocket='MULTIPLE', reason='ZONE_A_FULL')

        # 3. Zone A Single Green -> Ground Foot-Point vs Fork Inner Perspective Lines!
        if len(zone_a_greens) == 1:
            g = zone_a_greens[0]
            x1, y1, x2, y2 = g['xyxy']
            fx, fy = _foot(g)
            self.pick_x = fx
            lx, rx = fork_left_x(fy) + 40.0, fork_right_x(fy) - 40.0
            in_safe_close = (fy >= SAFE_CLOSE_Y and lx <= fx <= rx
                             and foreign_px < MAX_FOREIGN_PX)
            if in_safe_close:
                bar_side = _bar_blocker_side(clean, exclude=g)
                if bar_side:
                    self._reset_single()
                    # Block sitting under right bar -> turn left (fork='right', sign=+1) to carry target away!
                    return dict(out, pocket='EMPTY', layout='FORK', fork=bar_side, ready=False,
                                cx=fx, dx=fx - corridor_center_x(fy), bottom=fy, foot_y=fy,
                                confidence=g.get('confidence', 1.0), reason='BAR_CLEAR')
                if self.single_since is None:
                    self.single_since = stamp
                    self.single_streak = 1
                else:
                    self.single_streak += 1
                ready = self.single_streak >= 3 and (stamp - self.single_since) >= 0.10
                return dict(out, pocket='SINGLE', ready=ready, cx=fx, dx=fx - corridor_center_x(fy),
                            bottom=fy, foot_y=fy, confidence=g.get('confidence', 1.0),
                            reason='FOOT_IN_ZONE_A')
            self._reset_single()
            # Check for a staggered/trailing block right behind the entering green inside the corridor!
            # Driving straight would pull BOTH into Zone A -> ZONE_A_FULL -> back-and-forth loop.
            # Instead, trigger STAGGER_FORK to flick the front block sideways away from the trailer block!
            gh = max(1.0, y2 - y1)
            gw = max(1.0, x2 - x1)
            trailers = []
            for nb in clean:
                if nb is g or nb['kind'] == 'danger':
                    continue
                nx1, ny1, nx2, ny2 = nb['xyxy']
                nfx, nfy = (nx1 + nx2) * 0.5, float(ny2)
                if nfy < 190 or nfy >= POCKET_Y1:
                    continue
                nlx, nrx = fork_left_x(nfy) - 15.0, fork_right_x(nfy) + 15.0
                if not (nlx <= nfx <= nrx):
                    continue
                horiz_gap = max(nx1 - x2, x1 - nx2)
                vert_gap = y1 - ny2
                if horiz_gap <= 0.75 * gw and vert_gap <= 0.55 * gh:
                    trailers.append((abs(nfx - fx), nfx, nfy))
            if trailers:
                _, nfx, _ = min(trailers, key=lambda item: item[0])
                # Push front block AWAY from trailer: front on right (fx>=nfx) -> left fork sweeps CW (right)
                fork_side = 'left' if fx >= nfx else 'right'
                return dict(out, pocket='EMPTY', layout='FORK', fork=fork_side, ready=False,
                            cx=fx, dx=fx - corridor_center_x(fy), bottom=fy, foot_y=fy,
                            confidence=g.get('confidence', 1.0), reason='STAGGER_FORK')
            return dict(out, pocket='ENTERING', ready=False, cx=fx, dx=fx - corridor_center_x(fy),
                        bottom=fy, foot_y=fy, confidence=g.get('confidence', 1.0),
                        reason='ENTERING_ZONE_A')

        # 3b. HSV fallback: block is already deep inside Zone A (close to lens -> YOLO dropped box)
        if (GREEN_MIN_PX <= green_px <= GREEN_MAX_PX
                and foreign_px < MAX_FOREIGN_PX and len(zone_a_others) == 0):
            bar_side = _bar_blocker_side(clean, exclude=None)
            if bar_side:
                self._reset_single()
                return dict(out, pocket='EMPTY', layout='FORK', fork=bar_side, ready=False,
                            cx=CENTER_X, dx=0.0, bottom=465.0, foot_y=465.0, reason='BAR_CLEAR')
            if self.single_since is None:
                self.single_since = stamp
                self.single_streak = 1
            else:
                self.single_streak += 1
            ready = self.single_streak >= 3 and (stamp - self.single_since) >= 0.10
            return dict(out, pocket='SINGLE', ready=ready, cx=CENTER_X, dx=0.0,
                        bottom=465.0, foot_y=465.0, reason='HSV_IN_ZONE_A')

        # 4. Zone A Empty -> pick best green in Perspective Corridor Zone B or Peripheral Zone C
        self._reset_single()
        cands = []
        for g in greens:
            fx, fy = _foot(g)
            in_b = _in_zone_b(g)
            hyst = -60.0 if self.pick_x is not None and abs(fx - self.pick_x) < 90 else 0.0
            zone_bonus = -120.0 if in_b else 0.0
            score = zone_bonus + abs(fx - corridor_center_x(fy)) - 0.35 * fy + hyst
            cands.append((score, g, fx, fy))

        if not cands:
            return dict(out, pocket='EMPTY', veto='NO_ISOLATED_GREEN', reason='NEAR_NO_GREEN')

        _, best_g, fx, fy = min(cands, key=lambda item: item[0])
        self.pick_x = fx
        crowd = _check_crowding(best_g, clean, far=False)
        if crowd:
            out.update(crowd, pocket='EMPTY', foot_y=fy,
                       confidence=best_g.get('confidence', 1.0),
                       reason='CROWD_' + crowd['layout'])
            return out

        return dict(out, pocket='EMPTY', cx=fx, dx=fx - corridor_center_x(fy), bottom=fy, foot_y=fy,
                    confidence=best_g.get('confidence', 1.0), reason='CORRIDOR_STRAIGHT')


def show(image, data, state):
    # Draw extended fork-inner perspective lines L(y) & R(y), Zone A/B divider, and Safe Close Line
    if data['mode'] in ('NEAR', 'WEDGE', 'CHECK'):
        # Extended left & right fork inner perspective lines (y=479 -> y=100)
        cv2.line(image, (round(fork_left_x(479)), 479), (round(fork_left_x(CORR_Y1)), CORR_Y1), (0, 220, 255), 2)
        cv2.line(image, (round(fork_right_x(479)), 479), (round(fork_right_x(CORR_Y1)), CORR_Y1), (0, 220, 255), 2)
        # Zone A / Zone B boundary (y=285)
        cv2.line(image, (round(fork_left_x(POCKET_Y1)), POCKET_Y1), (round(fork_right_x(POCKET_Y1)), POCKET_Y1), (0, 220, 0), 2)
        # Safe Close Line (y=415)
        cv2.line(image, (round(fork_left_x(SAFE_CLOSE_Y) + 15), SAFE_CLOSE_Y),
                 (round(fork_right_x(SAFE_CLOSE_Y) - 15), SAFE_CLOSE_Y), (255, 255, 0), 2)
    for box in data.get('boxes', []):
        x1, y1, x2, y2 = map(round, box['xyxy'])
        color = (60, 230, 70) if box['kind'] == 'green' else ((0, 0, 255) if box['kind'] == 'danger' else (0, 140, 255))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        # Red ground foot-point dot
        fx, fy = round((x1 + x2) * 0.5), round(y2)
        cv2.circle(image, (fx, fy), 5, (0, 0, 255), -1)
    lines = [
        f"{state}   SW1 STOP   Q quit",
        f"{data.get('pocket') or ''}  {data.get('layout') or ''}  {data.get('reason') or data.get('veto') or ''}",
        'dx %s  foot_y %s  gpx %s  fpx %s' % tuple(
            round(data[k]) if data.get(k) is not None else '-'
            for k in ('dx', 'bottom', 'green_px', 'foreign_px')
        ),
    ]
    for i, line in enumerate(lines):
        for color, n in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
            cv2.putText(image, line, (8, 22 + 22 * i), 0, .55, color, n, cv2.LINE_AA)
    cv2.imshow('B3 | PICK TEST', image)
    return cv2.waitKey(1) & 255 in (27, ord('q'), ord('Q'))


def run(fd):
    cv2.setNumThreads(1)
    if os.getenv('DISPLAY') and not os.getenv('QT_QPA_PLATFORM'):
        os.environ['QT_QPA_PLATFORM'] = 'xcb'
    display = bool(os.getenv('DISPLAY'))
    observer = Observer()
    with socket.socket(fileno=fd) as link, open_camera() as (cam, det, _):
        link.setblocking(False)
        archive = CameraLog()
        state, mode, decision = 'WAIT', 'WAIT', ''
        seq = 0
        last = time.monotonic()
        try:
            while time.monotonic() - last < 2:
                while True:
                    try:
                        state, mode, *details = json.loads(link.recv(1024))
                        decision = details[0] if details else ''
                        last = time.monotonic()
                    except BlockingIOError:
                        break
                if state == 'EXIT':
                    return
                seq += 1
                row, image, _ = read_frame(cam, det, seq)
                raw = row.pop('image')
                row.update(observer.observe(mode, raw, row['boxes'], row['read_ns'] / 1e9, time.monotonic()))
                row['state'] = state
                path = archive.tag(row)
                quit_now = False
                if display:
                    try:
                        quit_now = show(image, row, state + ' ' + decision)
                    except Exception:
                        display = False
                if quit_now:
                    row['quit'] = True
                try:
                    link.send(encode(row).encode())
                    sent = True
                except BlockingIOError:
                    sent = False
                archive.offer(path, raw, row, sent)
                if quit_now:
                    return
        finally:
            archive.close()
