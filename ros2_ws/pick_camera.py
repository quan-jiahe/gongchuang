"""Camera owner for pick-test. Unified calibrated V-tip, fork-arm, and single-green perception."""
import json
import os
import socket
import time

import cv2

from gate_map import builtin, GatePreview, masks
from gate_samples import read_frame
from green_samples import open_camera
from local_map50 import LocalMap50
from pick_plan import classify
from pick_pairs import pair_hint, separate_target, tool_view
from fork_preview import paint_guidance, APEX, TIPS
from range_order import estimate
from b3_robot.pocket_check import measure
from b3_robot.recording import CameraLog, encode

APEX_X = float(APEX[0])       # 287.0 calibrated V-tip X at H2=0
L_FORK_X = float(TIPS[0][0])  # 121.0 calibrated left fork tip X
R_FORK_X = float(TIPS[1][0])  # 482.0 calibrated right fork tip X


def nested_green(image, boxes, g):
    """Index of a weak, nested half-face detection on a close, cropped cube."""
    l, t, r, b = g['pocket_roi']
    hits = []
    for i, box in enumerate(boxes):
        x, y, u, v = box['xyxy']
        if not (0 <= x < u <= 640 and 0 <= y < v <= 480):
            return None
        if u > l and x < r and v >= g['y_sweep_guard'] and y < b:
            if box['kind'] != 'green':
                return None
            hits.append((box.get('confidence', 0), i, (x, y, u, v)))
    if len(hits) != 2:
        return None
    (low, index, (a, c, d, e)), (high, _, (x, y, u, v)) = sorted(hits)
    w, h = u - x, v - y
    if not (low <= .55 and high >= .70 and v >= b - 15 and y >= t and l <= x < u <= r
            and 140 <= w <= 235 and 1.35 * h <= w <= 2.1 * h
            and .35 * w <= d - a <= .62 * w and .78 * h <= e - c <= 1.05 * h
            and abs(v - e) <= 5 and abs(y - c) <= .20 * h and min(abs(x - a), abs(u - d)) <= 8):
        return None
    overlap = (min(u, d) - max(x, a)) * (min(v, e) - max(y, c))
    if overlap < .95 * (d - a) * (e - c):
        return None
    edge = round(d if abs(x - a) < abs(u - d) else a)
    band = image[round(c + .15 * (e - c)):round(c + .85 * (e - c)), edge - 14:edge + 15]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (36, 48, 38), (91, 255, 255))
    light = hsv[:, :, 2]
    if ((green > 0).all(axis=1).mean() >= .90
            and (light.max(axis=1) - light.min(axis=1) < 22).mean() >= .80):
        return index


def _multi_block_tool(rows, boxes, mid, far, pick_x, locations=None):
    """Pick calibrated V-tip seam or Fork-arm target for any non-danger multi-block cluster."""
    candidates = []
    for q in rows:
        i = q['index']
        if boxes[i]['confidence'] < .45 or q.get('green', 0) < .25 or q['state'] == 'DANGER':
            continue
        gx, gt, gr, gb = boxes[i]['xyxy']
        gw, gh = gr - gx, gb - gt
        cx, b = q['center']
        # Find nearest non-danger neighbor (green, orange, or black) touching or flanking this green.
        best_nb = None
        for j, nb in enumerate(boxes):
            if j == i or nb['kind'] == 'danger':
                continue
            nx, nt, nr, nb_b = nb['xyxy']
            if nb_b < gt - .5 * gh or nt > gb + .5 * gh:
                continue
            horiz_gap = max(nx - gr, gx - nr)
            # Only treat a neighbor as crowding if it's genuinely close (< 0.45 block-widths gap).
            # If there is clear space beside the green block, drive straight in and scoop it!
            if horiz_gap > .45 * gw:
                continue
            dist = abs((nx + nr) / 2 - cx)
            if best_nb is None or dist < best_nb[0]:
                best_nb = (dist, j, nx, nt, nr, nb_b)

        hyst = -60.0 if pick_x is not None and abs(cx - pick_x) < 90 else 0.0
        score = (q['rank'] or 5) * 100 + abs(cx - mid) + hyst - .3 * b

        loc = (locations or {}).get(i)
        if best_nb is not None:
            _, j, nx, nt, nr, nb_b = best_nb
            nb_cx = (nx + nr) / 2
            nb_loc = (locations or {}).get(j)
            horiz_gap = max(nx - gr, gx - nr)
            # Reserve V-tip strictly for tightly touching, level side-by-side pairs.
            # Staggered, diagonal, or already-gapped blocks are much faster to sweep with one fork arm!
            if loc and nb_loc:
                level = abs(nb_loc['mat_forward_cm'] - loc['mat_forward_cm']) <= 3.0
            else:
                level = abs(nb_b - gb) <= .35 * gh
            tight_side_by_side = level and horiz_gap <= .25 * gw
            extra = dict(mat_forward_cm=loc['mat_forward_cm'], right_cm=loc['right_cm']) if loc else {}
            if tight_side_by_side:
                seam_x = (gr + nx) / 2 if nb_cx >= cx else (nr + gx) / 2
                ref_x = APEX_X if not far else mid
                candidates.append((score, dict(layout='V', cx=seam_x, dx=seam_x - ref_x,
                                               bottom=max(b, nb_b), rank=q['rank'],
                                               confidence=boxes[i]['confidence'], **extra)))
            else:
                fork = 'right' if nb_cx >= cx else 'left'
                candidates.append((score, dict(layout='FORK', fork=fork, cx=cx, dx=cx - mid,
                                               bottom=b, rank=q['rank'],
                                               confidence=boxes[i]['confidence'], **extra)))
        elif q['state'] in ('PEEL', 'PILE', 'REAR'):
            # No touching neighbor found -> drive straight into this green block without unnecessary fork turns!
            extra = dict(mat_forward_cm=loc['mat_forward_cm'], right_cm=loc['right_cm']) if loc else {}
            candidates.append((score + 40, dict(cx=cx, dx=cx - mid,
                                                bottom=b, rank=q['rank'],
                                                confidence=boxes[i]['confidence'], **extra)))
    if candidates:
        return min(candidates, key=lambda item: item[0])[1]
    return None


class Observer:
    def __init__(self):
        self.profile = builtin()
        self.mode = None
        self.pick_x = None
        self.single_start = None
        self.single_count = 0
        self.single_cx = None

    def observe(self, mode, image, boxes, stamp, now):
        if mode != self.mode:
            self.mode = mode
            self.preview = GatePreview(self.profile.observe)
            self.pairs = 0
            self.pick_x = None
            self.single_start = None
            self.single_count = 0
            self.single_cx = None
            self.mapper = LocalMap50()
        out = dict(mode=mode, stamp=stamp)
        if mode == 'WAIT':
            return out
        far = mode == 'FAR'
        g = self.profile.bottom_cfg

        # Only danger (black triangular prism) is a hard veto across all modes.
        for box in boxes:
            x, t, r, b = box['xyxy']
            if not (0 <= x < r <= 640 and 0 <= t < b <= 480):
                return dict(out, veto='INVALID_BOX')
            if box['kind'] == 'danger' and x < 540 and r > 80:
                return dict(out, veto='OBSTACLE_danger')

        locations = {}
        if far:
            data = self.mapper.observe(image, boxes, stamp, now)
            out['map_status'] = data['status']
            out['scan_clear'] = True
            locations = {q['box_index']: q for q in data['objects']}
        else:
            duplicate = nested_green(image, boxes, g) if mode != 'WEDGE' else None
            if duplicate is not None:
                out['duplicate_green'] = duplicate
                boxes = boxes[:duplicate] + boxes[duplicate + 1:]
            obs = self.preview.update(image, boxes, stamp, now)
            out.update(obs)
            if obs.get('pose') is None:
                return dict(out, veto='STALE')
            if mode == 'CHECK':
                check = measure(image, boxes, g)
                out.update(check, inside=(obs['pose'] == 'down' and not check['error']
                           and check.get('foot_y', 0) >= g['y_safe_close']),
                           bottom=check.get('bottom_y'))
                return out

            # Clear non-danger tool_block so V-tip & fork arms can actively work around orange/black.
            tb = tool_view(image, boxes, out)
            out['tool_block'] = tb if tb == 'OBSTACLE_danger' else None

            if mode == 'WEDGE':
                if not out.get('guidance'):
                    hint = pair_hint(image, boxes, False)
                    if hint:
                        out.update(hint)
                    else:
                        order = estimate(boxes, 640, 480, 0, stamp, now)
                        rows = classify(cv2, image, boxes, order)
                        plan = _multi_block_tool(rows, boxes, APEX_X, False, self.pick_x)
                        if plan:
                            self.pick_x = plan['cx']
                            out.update(plan)
                return out

            # Priority 1: Single green already cleanly inside pocket!
            # Use clean single-green streak so a 1-frame MULTIPLE glitch or YOLO/HSV box handoff
            # cannot permanently lock ready=False in TAKE.
            if obs['pose'] == 'open' and obs['pocket'] == 'SINGLE' and out.get('foreign_px', 0) == 0:
                cx_now = out['cx']
                if self.single_cx is None or abs(cx_now - self.single_cx) > 28:
                    self.single_cx = cx_now
                    self.single_start = stamp
                    self.single_count = 1
                else:
                    self.single_count += 1
                    self.single_cx = 0.7 * self.single_cx + 0.3 * cx_now
                hold_s = stamp - self.single_start
                # Auto-override stale GatePreview lock once clean SINGLE holds >= 0.25s (4+ frames).
                ready_now = bool(out.get('ready')) or (
                    self.single_count >= 3 and hold_s >= (0.25 if out.get('locked') else 0.15)
                )
                return dict(out, dx=cx_now - g['center_x'], bottom=out['bottom_y'], ready=ready_now)
            self.single_start = None
            self.single_count = 0
            self.single_cx = None

            # Priority 2: Calibrated H2=0 V-tip or Fork-arm guidance (from fork_preview / pair_hint).
            if obs['pose'] == 'open' and (out.get('guidance') or {}).get('mode') in ('V', 'FORK'):
                return out

            if obs['pose'] == 'open' and obs['pocket'] in ('EMPTY', 'ENTERING'):
                hint = pair_hint(image, boxes, False)
                if hint:
                    out.update(hint)
                    return out

        order = estimate(boxes, 640, 480, 50 if far else 0, stamp, now)
        rows = classify(cv2, image, boxes, order)
        out['candidates'] = rows
        mid = 305.0 if far else float(g['center_x'])

        # Priority 2 (FAR/NEAR): Clean isolated green with target hysteresis.
        options = []
        for q in rows:
            i = q['index']
            if boxes[i]['confidence'] < .50 or q['state'] != 'ISO':
                continue
            x, b = q['center']
            hyst = -60.0 if self.pick_x is not None and abs(x - self.pick_x) < 90 else 0.0
            options.append((q['rank'] * 100 + abs(x - mid) + hyst, i, x, b, q['rank']))
        if options:
            _, i, x, b, rank = min(options)
            self.pick_x = x
            out.update(cx=x, dx=x - mid, bottom=b, rank=rank, confidence=boxes[i]['confidence'])
            if i in locations:
                out.update(mat_forward_cm=locations[i]['mat_forward_cm'], right_cm=locations[i]['right_cm'])
            return out

        # Priority 3: Active calibrated V-tip / Fork-arm targeting for ANY multi-block pile!
        if far:
            hint = pair_hint(image, boxes, True)
            if hint:
                self.pick_x = hint['cx']
                return dict(out, **hint)
        plan = _multi_block_tool(rows, boxes, mid, far, self.pick_x, locations)
        if plan:
            self.pick_x = plan['cx']
            out.update(plan)
            return out

        # Fallback: separate_target in RELOOK/NEAR if two greens already have a visible gap.
        if not far:
            apart = separate_target(image, boxes, rows, self.pick_x)
            if apart:
                self.pick_x = apart['cx']
                out.update(apart, apart=True)
                return out
            out['clear_to_reset'] = not any(q['xyxy'][3] > 205 for q in boxes)

        if boxes or not far:
            out['veto'] = 'NO_ISOLATED_GREEN'
        return out


def show(image, data, state):
    for i, box in enumerate(data['boxes']):
        if i == data.get('duplicate_green'):
            continue
        x, y, r, b = map(round, box['xyxy'])
        cv2.rectangle(image, (x, y), (r, b), (60, 230, 70) if box['kind'] == 'green' else (0, 100, 250), 2)
    if data.get('cx') is not None and data.get('bottom') is not None:
        cv2.drawMarker(image, (round(data['cx']), round(data['bottom'])), (0, 255, 255))
    if data['mode'] in ('NEAR', 'RELOOK'):
        cv2.line(image, (215, 420), (385, 420), (0, 255, 255))
    paint_guidance(image, data.get('guidance'), 84)
    lines = [state + '   SW1 STOP    Q quit', str(data.get('layout') or data.get('veto') or data.get('reason', '')),
             'dx %s  bottom %s  green %s' % tuple(round(data[k]) if data.get(k) is not None else '-'
                                                  for k in ('dx', 'bottom', 'green_px'))]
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
