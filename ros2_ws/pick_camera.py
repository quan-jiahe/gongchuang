"""3-Zone Perspective-Trapezoid Ground Foot-Point Observer for B3 Rescue Pickup (640x480 native)."""
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

import cv2
import numpy as np
from black_cv import BlackCV, features as black_features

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


@lru_cache(maxsize=1)
def _black_verifier():
    return BlackCV()


def _black_at_wedge(image, box):
    """Verify an ambiguous danger box above the V with colour, outline and the local classifier."""
    if image is None or box['kind'] != 'danger' or box.get('confidence', 1.) >= .75:
        return False
    x, y, r, b = bounds = tuple(map(round, box['xyxy']))
    w, h = r-x, b-y
    if not (30 <= w <= 120 and 30 <= h <= 120 and .65*h <= w <= 1.4*h
            and CORR_Y1 <= b < APEX_Y and x > 0 and r < 640 and y > 0):
        return False
    patch = image[y:b, x:r]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    if cv2.countNonZero(cv2.inRange(hsv, (85, 60, 80), (130, 255, 255))) > .10*w*h:
        return False
    dark = np.uint8(patch.max(axis=2) < 90)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    c = max(contours, key=cv2.contourArea)
    _, _, cw, ch = cv2.boundingRect(c)
    if not (.30*w*h <= cv2.contourArea(c) <= .68*w*h and cw >= .78*w and ch >= .78*h):
        return False
    outline = cv2.approxPolyDP(c, .05*cv2.arcLength(c, True), True)
    return (len(outline) in (3, 4) and cv2.isContourConvex(outline)
            and _black_verifier().scores(black_features(image, [bounds]))[0] >= .98)


def _on_dark_gate(image, box):
    """Reject tiny weak detections only on a continuous, dark V arm in WEDGE."""
    if (image is None or box['kind'] not in ('danger', 'green')
            or box.get('confidence', 1.) >= .70):
        return False
    x1, y1, x2, y2 = map(round, box['xyxy'])
    if not (0 < x2-x1 <= 24 and 0 < y2-y1 <= 24):
        return False
    x, y = (x1+x2)//2, (y1+y2)//2
    if not 50 <= x < 590 or abs(y - APEX_Y - .235*abs(x-APEX_X)) > 24:
        return False
    patch = image[y1:y2, x1:x2]
    if box['kind'] == 'green':
        # A clipped patch at the dark wing can produce a spurious direct target.
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        if np.mean(cv2.inRange(hsv, (36,48,38), (91,255,255)) > 0) >= .35:
            return False
    elif (np.mean(patch.max(axis=2) < 100) < .90
          or np.mean(patch[:,:,0].astype(int)-patch[:,:,2] > 30) > .10):
        return False
    # The box alone is insufficient. Trace the arm on both sides and check
    # for lighter surfaces above AND below it, preserving real coloured blocks.
    xs = x + np.arange(-44, 45, 22)
    ys = y + np.rint(.235*(abs(xs-APEX_X)-abs(x-APEX_X))).astype(int)
    # A green cube beyond the arm may obscure its upper edge.
    sides = (48,) if box['kind'] == 'green' else (-48, 48)
    return (np.all(image[ys, xs].max(axis=1) < 100)
            and all(np.count_nonzero(image[ys+d, xs].max(axis=1) > 120) >= 3 for d in sides))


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


def _pile_center(mask, left, top, far):
    """No visible crease: require both excess green area and excess lateral span."""
    h, w = mask.shape
    bottom = top + h
    if bottom < (230 if far else 150) or bottom > (460 if far else POCKET_Y1):
        return None
    # Approximate sqrt(single green pixels) at 640x480, from runs 140117 and
    # 181154. The same ground point is about 110 rows higher with H2 down.
    side = .34 * (bottom - 105) if far else .34 * bottom + 3
    if w < 1.55 * side or w < 1.25 * h:
        return None
    # Use one connected patch, never sum separate blocks across an open lane.
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    i = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    ratio = float(stats[i, cv2.CC_STAT_AREA]) / (side * side)
    if ratio < 1.60 or stats[i, cv2.CC_STAT_WIDTH] < max(1.55 * side, 1.25 * stats[i, cv2.CC_STAT_HEIGHT]):
        return None
    return left + float(centers[i, 0]), round(ratio, 2)


def _green_seam(image, far=False, target=None, green_mask=None):
    """Prefer a vertical crease. Otherwise aim at the centroid of a broad pile."""
    if image is None or image.shape != (480, 640, 3):
        return None
    y0, y1 = (155, 460) if far else (CORR_Y1, POCKET_Y1)
    # Check a YOLO box inside the mouth without mixing in the pile behind it.
    if target is not None and not far and _in_zone_a(target):
        y0 = max(CORR_Y1, int(target['xyxy'][1]))
        y1 = min(480, int(target['xyxy'][3]) + 1)
        if y1 - y0 < 28:
            return None
    roi = image[y0:y1, 70:550]
    if green_mask is None:
        green = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (36, 48, 38), (91, 255, 255))
        green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    else:
        green = green_mask[y0:y1, 70:550]
    joined = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((1, 17), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for x, y, w, h in sorted(map(cv2.boundingRect, contours), key=lambda b: -b[2]*b[3]):
        # Small noise floor only. A pair in the 50 degree view can be just 107 x 81.
        if w < 56 or h < 28 or not h <= w <= 3.6*h or x == 0 or x+w == roi.shape[1]:
            continue
        left, top = x + 70, y + y0
        if target is not None:
            fx, fy = _foot(target)
            if not (left <= fx <= left+w and top <= fy <= top+h+20):
                continue
        mask = green[y:y+h, x:x+w]
        area = cv2.countNonZero(mask)
        if area < .56*w*h:
            continue
        # A crease on the top faces can be faint even when both fronts form one blob.
        # Require contrast against BOTH flanks, allowing a small perspective drift.
        a, b, side = w//3, 2*w//3, w//7
        g = roi[y:y+h, x:x+w, 1]
        sides = (mask[:, a-side:b-side] & mask[:, a+side:b+side]) != 0
        floor = np.minimum(g[:, a-side:b-side], g[:, a+side:b+side])
        valley = (mask[:, a:b] == 0) | (g[:, a:b] < floor * .88)
        band = np.ones((1, 2*round(.035*w)+1), np.uint8)
        rows = cv2.dilate((sides & valley).astype(np.uint8), band)
        support = rows.sum(axis=0)
        peak = int(support.max())
        ratio = None
        if peak >= max(6, (.24 if w < 1.12*h else .12)*h):
            seam = left + a + float(np.median(np.flatnonzero(support >= .85*peak)))
        else:
            center = _pile_center(mask, left, top, far)
            if center is None:
                continue
            seam, ratio = center
        if target is not None and not far and _in_zone_a(target):
            tx1, _, tx2, _ = target['xyxy']
            if not tx1 + .2*(tx2-tx1) < seam < tx2 - .2*(tx2-tx1):
                continue
        return dict(layout='V', cx=seam, dx=seam - (305.0 if far else APEX_X),
                    bottom=top+h, pile_px=area, seam_rows=peak,
                    pile_source='AREA' if ratio is not None else 'SEAM', pile_ratio=ratio,
                    pile_bounds=(left, top, left+w, top+h))
    return None


def _pocket_hsv_counts(image, full_hsv=None):
    """Count green and foreign (orange/blue) pixels inside Zone A trapezoid mask."""
    if image is None or image.shape != (480, 640, 3):
        return 0, 0
    # Crop bounding box of Zone A trapezoid (y=285..478, x=60..530) for fast HSV
    x1, x2 = 60, 530
    roi = image[POCKET_Y1:POCKET_Y2, x1:x2]
    hsv = (cv2.cvtColor(roi, cv2.COLOR_BGR2HSV) if full_hsv is None
           else full_hsv[POCKET_Y1:POCKET_Y2, x1:x2])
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


def _cv_greens(mask, mode):
    """Recover missing green targets at H2=0, within the measured fork corridor."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        bottom = y+h
        if y < 75 or bottom < 180 or bottom >= (POCKET_Y1 if mode=='WEDGE' else SAFE_CLOSE_Y):
            continue
        side = .34*bottom + 3
        if not (.64*side <= w <= 1.48*side and .70*side <= h <= 1.72*side):
            continue
        if not .72*w <= h <= 1.75*w or cv2.contourArea(contour) < .64*w*h:
            continue
        if fork_left_x(bottom)+12 <= x+w/2 <= fork_right_x(bottom)-12:
            yield dict(kind='green', xyxy=(x,y,x+w,bottom), cv=True, confidence=None)


def _weak_pair(mask, boxes, greens):
    """A faint front detection can aim a push, never authorize an opening."""
    if mask is None:
        return None
    for g in boxes:
        if g['kind'] != 'green' or not .20 <= g.get('confidence', 1.) < .40:
            continue
        if not all(map(math.isfinite, g['xyxy'])):
            continue
        x1, y1, x2, y2 = map(round, g['xyxy'])
        if not (0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480 and _in_zone_b(g)):
            continue
        if y2 < 180 or min(x2-x1, y2-y1) < 40 or mask[y1:y2, x1:x2].mean() < .75*255:
            continue
        rear = [b for b in greens if _in_zone_b(b) and y1 <= _foot(b)[1] <= y2-.5*(y2-y1)]
        plan = _check_crowding(g, rear, False, wedge=True)
        if plan:
            return plan
    return None


def _black_contact(hsv, mask, closed):
    """Dark object touching the far edge of the pocket green, even without YOLO."""
    x0, y0 = 126, 180
    crop = mask[y0:, x0:486]
    contours = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return
    green = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(green)
    if w < 80 or y+h < 200:
        return
    blob = cv2.drawContours(np.zeros_like(crop), [green], -1, 255, -1)
    top = blob.argmax(axis=0)
    value = hsv[y0:, x0:486, 2]
    rows = np.arange(len(crop))[:, None]
    dark = (value < 88) & (rows < top)
    if closed:
        # Estimate the V arm's lower edge from the flanks. A black pyramid
        # can merge into the arm but protrudes below it. No template veto.
        slope = .235 * np.abs(np.arange(crop.shape[1])+x0-287)
        level = rows+y0-slope
        arm = (value < 88) & (level >= 245) & (level <= 304)
        ends = np.where(arm, level, 0).max(axis=0)
        if np.count_nonzero(ends) > 180:
            dark &= level > np.median(ends[ends > 0])+4
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    for contour in cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        a, b, width, height = cv2.boundingRect(contour)
        if not (max(24, .65*height) <= width <= 145 and 14 <= height <= 115
                and cv2.contourArea(contour) >= max(220, .30*width*height)):
            continue
        # A cast shadow down the side of the cube meets only the lower
        # corners. The protruding object must be at the leading edge.
        if b > y + .35*h:
            continue
        shape = cv2.drawContours(np.zeros_like(crop), [contour], -1, 1, -1)
        contact = (shape > 0) & (rows >= top-12)
        if np.count_nonzero(contact.any(axis=0)) >= 12 and cv2.mean(value, mask=shape)[0] < 73:
            return [a+x0, b+y0, a+width+x0, b+height+y0]


def _wing_boxes(mask, clean):
    """Keep side objects outside the scoop corridor, including clipped green faces."""
    candidates = [b['xyxy'] for b in clean if b['kind'] in ('green', 'orange', 'black')]
    if mask is not None:
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if w >= 24 and h >= 32 and cv2.contourArea(c) >= max(800, .30*w*h):
                candidates.append((x, y, x+w, y+h))
    wings = {}
    for x, y, r, b in candidates:
        if not (140 <= b <= 420 and r-x >= 20 and b-y >= 30):
            continue
        if x >= 396:
            key = 'wing_right'
        elif r <= 204:
            key = 'wing_left'
        else:
            continue
        if key not in wings or b > wings[key][3]:
            wings[key] = [round(x), round(y), round(r), round(b)]
    return wings


def _bar_blocker_side(clean, mask, exclude=None):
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
    # A trailing cube may disappear from YOLO while still under a gate wing.
    # Only test the two strips above the pocket, outside the single's centre.
    if mask is None:
        return None
    # A single off-centre cube can also cover a wing (180426). Require a
    # separate or laterally displaced upper mass like the second green in 201015.
    upper = cv2.moments(mask[235:300], binaryImage=True)
    lower = cv2.moments(mask[380:452], binaryImage=True)
    if upper['m00'] < 1600 or lower['m00'] < 3000:
        return None
    shift = upper['m10']/upper['m00'] - lower['m10']/lower['m00']
    for side, edge, sign in (('left', fork_left_x, -1), ('right', fork_right_x, 1)):
        x = round(edge(292))
        if sign*shift > 70 and cv2.countNonZero(mask[255:330, x-40:x+40]) > 2200:
            return side
    return None


def _far_blocker(target, boxes):
    """Check clearance around the cube and along the approach at H2=50."""
    x, top, r, bottom = target['xyxy']
    cx = (x+r)/2
    width = max(r-x, .34*(bottom-105))
    for other in boxes:
        if other is target:
            continue
        left, _, right, y = other['xyxy']
        if y < top - .35*(bottom-top):
            continue
        # Project the centred approach outwards towards the nearer end.
        scale = max(1., (y-105)/max(60., bottom-105))
        lane = 305. + (cx-305.)*scale
        margin = .98*width*scale
        if left < lane+margin and right > lane-margin:
            return other
    return None


def _check_crowding(target, all_boxes, far, *, wedge=False):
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
    # After a push a gap can be visible yet still too narrow for the forks.
    # Keep using the V on that same row while the gate is already flat.
    same_row = abs(ny2 - gy2) <= 0.48 * gh
    if is_pile or (same_row and (horiz_gap <= 0.45 * gw or wedge)):
        seam_x = (gx2 + nx1) * 0.5 if nb_cx >= gcx else (nx2 + gx1) * 0.5
        ref_x = 305.0 if far else APEX_X
        return dict(layout='V', cx=seam_x, dx=seam_x - ref_x, bottom=max(gy2, ny2))

    # The isolated and usable depth-fork plans were already tested. With the
    # gate down, approach a blocked, offset pair even without a visible seam.
    if wedge and _in_zone_b(target) and ny2 < POCKET_Y1:
        aim = (gcx + nb_cx) * .5
        return dict(layout='V', cx=aim, dx=aim-APEX_X, bottom=max(gy2, ny2),
                    pile_source='CROWD')
    fork = 'right' if nb_cx >= gcx else 'left'
    return dict(layout='FORK', fork=fork, cx=gcx, dx=gcx - corridor_center_x(gy2), bottom=gy2)


def _long_green(green, g):
    """H2=0 only. Check the actual connected patch, not a tall YOLO box."""
    x1, y1, x2, y2 = map(round, g['xyxy'])
    if green is None or y2-y1 < 1.10*(x2-x1):
        return False
    left, top = max(0, x1-22), max(0, y1-22)
    mask = green[top:y2+22, left:x2+22]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    i = labels[(y1+y2)//2-top, (x1+x2)//2-left]
    if not i:
        return False
    x, y, w, h, area = map(int, stats[i])
    if not x or not y or x+w >= mask.shape[1] or y+h >= mask.shape[0]:
        return False
    # 201015: joined pair 83x110 at row 229, single 88x91 at row 216.
    side = .34*(top+y+h) + 3
    return h >= max(1.24*w, 1.29*side) and area >= 1.06*side*side


def _orange_side(hsv, g):
    """A missed orange next to the pair still determines the sweep direction."""
    if hsv is None:
        return None
    x1, y1, x2, y2 = map(round, g['xyxy'])
    band = hsv[y1:y2]
    orange = cv2.inRange(band, (3,110,80), (25,255,255))
    span = 2*(x2-x1)
    left = cv2.countNonZero(orange[:, max(0, x1-span):x1])
    right = cv2.countNonZero(orange[:, x2:x2+span])
    if abs(left-right) > max(800, .15*(x2-x1)*(y2-y1)):
        return 'left' if left > right else 'right'


def _depth_fork(mask, hsv, greens, clean, direct):
    """Choose the near block of an in-line pair, with a clear approach."""
    for g in sorted(greens, key=lambda b: -_foot(b)[1]):
        fx, fy = _foot(g)
        if not _in_zone_b(g) or fy < 190 or (direct is not None and direct is not g):
            continue
        x1, y1, x2, _ = g['xyxy']
        width, height = x2-x1, fy-y1
        rear = None
        left = right = float('inf')
        blocked = False
        for other in clean:
            if other is g:
                continue
            ox, oy = _foot(other)
            a, _, b, _ = other['xyxy']
            if oy < y1 - .3*height:
                continue
            if (other['kind'] == 'green' and oy < fy - .48*height
                    and abs(ox-fx) < .60*width):
                rear = ox
                continue
            if b <= x1:
                left = min(left, x1-b)
            elif a >= x2:
                right = min(right, a-x2)
            else:
                blocked = True
        if blocked or min(left, right) <= .45*width:
            continue
        if rear is None and not _long_green(mask, g):
            continue
        # Left fork sweeps right. Prefer the free side, then the front block's offset.
        push_right = left < right if left != right else fx >= (rear if rear is not None else CENTER_X)
        side = _orange_side(hsv, g) if left == right else None
        return dict(layout='FORK', reason='STAGGER_FORK', pocket='EMPTY',
                    fork=side or ('left' if push_right else 'right'), cx=fx, bottom=fy,
                    dx=fx-corridor_center_x(fy), foot_y=fy,
                    depth_source='PAIR' if rear is not None else 'HSV')
    return None


def _direct_green(greens, clean):
    """Find a reachable green after the V push, allowing a turn before scooping."""
    best, best_score = None, float('inf')
    for g in greens:
        fx, fy = _foot(g)
        if not _in_zone_b(g) or _check_crowding(g, clean, far=False):
            continue
        # Crowding checks neighbours at similar depth. Also reject an intervening
        # block on the approach, projected as if we had centred this green.
        shift = corridor_center_x(fy) - fx
        blocked = False
        for other in clean:
            x1, _, x2, y = other['xyxy']
            if other is g or y < fy - 0.48 * (fy - g['xyxy'][1]):
                continue
            if x2 + shift > fork_left_x(y) + 12 and x1 + shift < fork_right_x(y) - 12:
                blocked = True
                break
        score = abs(shift) - 0.35 * fy
        if not blocked and score < best_score:
            best, best_score = g, score
    return best


class Observer:
    def __init__(self):
        self.mode = None
        self.last_seam = None
        self.pick_x = None
        self.single_streak = 0
        self.single_since = None

    def _reset_single(self):
        self.single_streak = 0
        self.single_since = None

    def _pile(self, out, image, target=None, mask=None):
        """HSV can request a split, never certify a single block or authorize closure."""
        far = self.mode == 'FAR'
        seam = _green_seam(image, far, target, mask)
        if seam is None:
            self.last_seam = None
            return None
        stamp, x = out['stamp'], seam['cx']
        prev = self.last_seam
        self.last_seam = stamp, x
        if prev is None or not 0 < stamp-prev[0] <= .18 or abs(x-prev[1]) > 32:
            return dict(out, reason='HSV_CONFIRM', pocket='EMPTY', seam_rows=seam['seam_rows'])
        reason = self.mode + ('_AREA_V' if seam['pile_source'] == 'AREA' else '_HSV_V')
        return dict(out, **seam, reason=reason, pocket='DOWN' if self.mode=='WEDGE' else 'EMPTY')

    def observe(self, mode, image, boxes, stamp, now):
        if mode != self.mode:
            self.mode = mode
            self.pick_x = None
            self.last_seam = None
            self._reset_single()

        out = dict(mode=mode, stamp=stamp)
        if mode == 'WAIT':
            return out

        clean = _clean_boxes(boxes)
        if mode == 'WEDGE':
            visible = [b for b in clean if not _on_dark_gate(image, b)]
            if len(visible) < len(clean):
                out['gate_artifacts'] = len(clean)-len(visible)
            # Preserve the object for crowding calculations and the raw detector
            # output for logging. Only change its class in the local plan.
            clean = []
            for b in visible:
                if _black_at_wedge(image, b):
                    out.setdefault('verified_black', []).append(b['xyxy'])
                    b = dict(b, kind='black')
                clean.append(b)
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
                crowd = _check_crowding(g, clean, far=True)
                blocker = _far_blocker(g, clean)
                if blocker and blocker['kind'] == 'danger':
                    continue
                cands.append((bool(crowd or blocker), score, g, fx, fy, crowd, blocker))

            if not cands and not dangers:
                pile = self._pile(out, image)
                if pile:
                    return pile
            if not cands:
                return dict(out, veto='NO_ISOLATED_GREEN', reason='FAR_NO_GREEN')

            blocked, _, best_g, fx, fy, crowd, blocker = min(cands, key=lambda item: item[:2])
            self.pick_x = fx
            if crowd and crowd['layout'] == 'V':
                out.update(crowd, confidence=best_g.get('confidence', 1.0), reason='FAR_V_PAIR')
            else:
                pile = self._pile(out, image, best_g)
                if pile:
                    return pile
                if blocked:
                    # Lowering the camera to inspect an obstructed approach used
                    # to return to FAR immediately. Split with the gate flat here.
                    nx, ny = _foot(blocker) if blocker else (fx, fy)
                    aim = (fx+nx)*.5
                    return dict(out, layout='V', cx=aim, dx=aim-305., bottom=max(fy, ny),
                                reason='FAR_CROWDED')
                out.update(direct_x=fx, direct_y=fy)
                out.update(cx=fx, dx=fx - 305.0, bottom=fy, foot_y=fy,
                           confidence=best_g.get('confidence', 1.0), reason='FAR_GREEN')
            return out

        # --- H2=0° Downward Modes: CHECK / WEDGE / NEAR ---
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV) if image is not None else None
        green_px, foreign_px = _pocket_hsv_counts(image, hsv)
        out.update(green_px=green_px, foreign_px=foreign_px)
        mask = None
        if hsv is not None:
            mask = cv2.inRange(hsv, (36,48,38), (91,255,255))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
            if mode != 'CHECK' and not any(_in_zone_b(g) or _in_zone_a(g) for g in greens):
                recovered = list(_cv_greens(mask, mode))
                if recovered:
                    out['cv_green'] = [g['xyxy'] for g in recovered]
                    clean.extend(recovered)
                    greens.extend(recovered)

        zone_a = [b for b in clean if _in_zone_a(b)]
        if mode == 'NEAR':
            out.update(_wing_boxes(mask, clean))
            if any(_foot(d)[1] >= 130 for d in dangers):
                out['wing_danger'] = True
        zone_a_greens = [b for b in zone_a if b['kind'] == 'green']
        zone_a_others = [b for b in zone_a if b['kind'] != 'green']
        if green_px >= 8000 and not any(_in_zone_a(d) or _in_zone_b(d) for d in dangers):
            contact = _black_contact(hsv, mask, mode != 'NEAR')
            if contact:
                self._reset_single()
                return dict(out, inside=False, pocket='MULTIPLE', error='FOREIGN',
                            black_contact=contact,
                            reason='CHECK_BLACK' if mode == 'CHECK' else 'BLACK_TRAILER')

        # A single detector box can cover two touching greens. Veto that box
        # before any path can use its bottom edge or HSV area as a single.
        if len(zone_a) == 1 and zone_a_greens and not any(_in_zone_b(d) for d in dangers):
            merged = _green_seam(image, target=zone_a_greens[0])
            if merged:
                self._reset_single()
                return dict(out, inside=False, pocket='MULTIPLE', reason='MERGED_GREEN',
                            error='AREA_HIGH', seam_rows=merged['seam_rows'])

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

        # --- WEDGE mode: report a scoop candidate separately from the active push seam. ---
        if mode == 'WEDGE':
            if any(_in_zone_a(d) or _in_zone_b(d) for d in dangers):
                return dict(out, veto='OBSTACLE_danger', reason='WEDGE_DANGER')
            if foreign_px < MAX_FOREIGN_PX and GREEN_MIN_PX <= green_px <= GREEN_MAX_PX and len(zone_a) <= 1 and not zone_a_others:
                return dict(out, pocket='SINGLE', reason='WEDGE_CAPTURED', cx=CENTER_X, bottom=450.0)
            if not zone_a and foreign_px < MAX_FOREIGN_PX and green_px < GREEN_MIN_PX:
                direct = _direct_green(greens, clean)
                pile = self._pile(out, image, direct, mask)
                if pile:
                    return pile
                depth = _depth_fork(mask, hsv, greens, clean, direct)
                if depth:
                    return dict(out, **depth)
                if direct is not None:
                    out['direct_x'], out['direct_y'] = _foot(direct)
                else:
                    pair = _weak_pair(mask, boxes, greens)
                    if pair:
                        return dict(out, **pair, pocket='DOWN', reason='WEDGE_CROWD')
            best = None
            for g in greens:
                crowd = _check_crowding(g, clean, far=False, wedge='direct_x' not in out and not zone_a
                                        and foreign_px < MAX_FOREIGN_PX and green_px < GREEN_MIN_PX)
                if crowd and crowd['layout'] == 'V':
                    score = abs(crowd['dx']) - 0.2 * crowd['bottom']
                    if best is None or score < best[0]:
                        best = (score, crowd)
            if best:
                out.update(best[1], pocket='DOWN', reason='WEDGE_CROWD' if best[1].get('pile_source') else 'WEDGE_SEAM')
                return out
            # A raw gap can end a push, but it never authorizes opening.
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
            overflow = not zone_a_others and foreign_px < MAX_FOREIGN_PX and (
                len(zone_a_greens) >= 2 or green_px >= GREEN_MAX_PX)
            return dict(out, pocket='MULTIPLE', reason='ZONE_A_FULL', green_overflow=overflow)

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
                bar_side = _bar_blocker_side(clean, mask, exclude=g)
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
            if _long_green(mask, g):
                return dict(out, pocket='EMPTY', layout='FORK', depth_source='HSV',
                            fork=_orange_side(hsv, g) or ('left' if fx >= CENTER_X else 'right'), ready=False,
                            cx=fx, dx=fx-corridor_center_x(fy), bottom=fy, foot_y=fy,
                            reason='STAGGER_FORK')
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
            bar_side = _bar_blocker_side(clean, mask)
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
        if not zone_a and green_px < GREEN_MIN_PX:
            direct = _direct_green(greens, clean)
            pile = self._pile(out, image, direct, mask)
            if pile:
                return pile
            depth = _depth_fork(mask, hsv, greens, clean, direct)
            if depth:
                return dict(out, **depth)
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

        # On acquisition use the same clear lane as WEDGE, then keep normal tracking.
        best_g = _direct_green(greens, clean) if self.pick_x is None else None
        if best_g is None:
            _, best_g, fx, fy = min(cands, key=lambda item: item[0])
        else:
            fx, fy = _foot(best_g)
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
    if data.get('black_contact'):
        x, y, r, b = data['black_contact']
        cv2.rectangle(image, (x,y), (r,b), (0,0,255), 2)
        cv2.putText(image, 'BLACK', (x,y-5), 0, .5, (0,0,255), 2)
    for side in ('left', 'right'):
        wing = data.get('wing_'+side)
        if wing and ('PEEL' in state or wing[3] >= 275):
            x, y, r, b = wing
            cv2.rectangle(image, (x,y), (r,b), (0,155,255), 2)
            cv2.putText(image, 'WING '+side.upper(), (min(x,523), y-5), 0, .5, (0,155,255), 2)
    for x1, y1, x2, y2 in data.get('cv_green', []):
        cv2.rectangle(image, (x1,y1), (x2,y2), (0, 220, 255), 2)
        cv2.putText(image, 'CV green', (x1,y1-5), 0, .48, (0, 220, 255), 1)
    if data.get('reason') == 'STAGGER_FORK':
        x, y = round(data['cx']), round(data['bottom'])
        sign = 1 if data['fork'] == 'left' else -1
        cv2.drawMarker(image, (x, y), (0, 220, 255), cv2.MARKER_CROSS, 18, 2)
        cv2.arrowedLine(image, (x, y), (x+sign*65, y), (0, 220, 255), 3)
        cv2.putText(image, data['fork'].upper()+' FORK', (x-45, y+22), 0, .5, (0, 220, 255), 2)
    if data.get('pile_bounds'):
        x1, y1, x2, y2 = data['pile_bounds']
        u = round(data['cx'])
        if data.get('pile_source') == 'AREA':
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 255), 1)
        cv2.line(image, (u, y1), (u, y2), (40, 100, 255), 2)
        cv2.drawMarker(image, (u, y2), (40, 100, 255), cv2.MARKER_CROSS, 16, 2)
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
