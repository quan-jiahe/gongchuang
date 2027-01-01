"""Same-frame BGR and YOLO green adhesion evidence. No camera or actuator access.

A single result is only a candidate. Frame freshness, the target track, the
wings and any obscured cargo must still be checked by the mission controller.
"""
import math


def blank_config():
    """Every calibration starts empty. Coordinates are in the raw 640 x 480 image."""
    return dict.fromkeys((
        'hsv_low', 'hsv_high', 'open_px', 'min_pixels', 'pad_px', 'min_confidence',
        'area_ratio', 'aspect', 'min_fill', 'canny', 'max_seam', 'reference_radius_px',
        'references', 'watershed_peak_ratio',
    ))


def _num(x):
    return type(x) in (float, int) and math.isfinite(x)


def _pair(a, lo, hi):
    return (isinstance(a, (list, tuple)) and len(a) == 2
            and all(_num(x) for x in a) and lo <= a[0] <= a[1] <= hi)


def _mask_ready(c):
    a, b = c.get('hsv_low'), c.get('hsv_high')
    return (all(isinstance(x, (list, tuple)) and len(x) == 3 for x in (a, b))
            and all(type(i) is type(j) is int and 0 <= i <= j <= top
                    for i, j, top in zip(a, b, (179, 255, 255)))
            and type(c.get('open_px')) is int and 1 <= c['open_px'] <= 479
            and c['open_px'] % 2 == 1
            and type(c.get('min_pixels')) is int and 0 < c['min_pixels'] <= 640 * 480)


def _ready(c):
    return (_mask_ready(c) and _pair(c.get('area_ratio'), 0, math.inf)
            and c['area_ratio'][0] > 0 and _pair(c.get('aspect'), 1, math.inf)
            and type(c.get('pad_px')) is int and 0 <= c['pad_px'] <= 640
            and all(_num(c.get(k)) and 0 <= c[k] <= 1
                    for k in ('min_confidence', 'min_fill', 'max_seam'))
            and _pair(c.get('canny'), 0, math.inf) and c['canny'][0] < c['canny'][1]
            and _num(c.get('reference_radius_px')) and c['reference_radius_px'] > 0
            and isinstance(c.get('references'), list) and bool(c['references']))


def _reference(c, h1, h2, u, v):
    # This coordinate indexes measured examples. A merged box width conveys no range.
    if not (_num(h1) and _num(h2) and 120 <= h1 <= 210 and 0 <= h2 <= 90):
        return None
    local = []
    for r in c['references']:
        if (isinstance(r, dict) and r.get('h1') == h1 and r.get('h2') == h2
                and all(_num(r.get(k)) for k in ('u', 'v', 'area_px'))
                and 0 < r['area_px'] <= 640 * 480 and 0 <= r['u'] < 640 and 0 <= r['v'] < 480):
            d = math.hypot(r['u'] - u, r['v'] - v)
            if d <= c['reference_radius_px']:
                local.append((d, r['area_px']))
    return min(local)[1] if local else None


def _rect(b):
    x, y, r, s = map(float, b['xyxy'])
    if not (0 <= x < r <= 640 and 0 <= y < s <= 480):
        raise ValueError('box')
    return math.floor(x), math.floor(y), math.ceil(r), math.ceil(s)


def _split(crop, mask, fraction):
    """Optional diagnostic. A seed never proves a physical object."""
    if not (_num(fraction) and 0 < fraction < 1):
        return None
    import cv2
    import numpy as np
    obj = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(obj, cv2.DIST_L2, 5)
    n, seeds = cv2.connectedComponents((distance > distance.max() * fraction).astype(np.uint8))
    if n != 3:
        return None
    markers = seeds + 1
    markers[(obj != 0) & (seeds == 0)] = 0
    cv2.watershed(cv2.copyMakeBorder(crop, 1, 1, 1, 1, cv2.BORDER_REPLICATE), markers)
    return [int(((markers == i) & (obj != 0)).sum()) for i in (2, 3)]


def _measure(image, boxes, c, h1, h2):
    import cv2
    import numpy as np

    if image.shape != (480, 640, 3) or image.dtype != np.uint8:
        raise ValueError('image')
    rects = [_rect(b) for b in boxes]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    raw = cv2.inRange(hsv, tuple(c['hsv_low']), tuple(c['hsv_high']))
    k = c['open_px']
    mask = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((k, k), np.uint8)) if k > 1 else raw
    # Whole-frame components continue past any crop. Never double-count overlapping ROIs.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    raw_labels = cv2.connectedComponents(raw)[1] if k > 1 else None
    results = [None] * len(boxes)
    claimed = {}
    ready = _ready(c)
    for i, box in enumerate(boxes):
        if box['kind'] != 'green':
            continue
        x, y, r, s = rects[i]
        u, v = (x + r) / 2, s
        obs = results[i] = dict(state='unknown', reason='no_green', u=u, v=v)
        counts = np.bincount(labels[y:s, x:r].ravel())
        ids = [j for j in np.flatnonzero(counts) if j and stats[j, 4] >= c['min_pixels']]
        if not ids:
            continue
        j = max(ids, key=lambda a: counts[a])
        claimed.setdefault(j, []).append(i)
        a, b, w, h, _ = map(int, stats[j])
        crop = image[b:b+h, a:a+w]
        area_mask = np.uint8(labels[b:b+h, a:a+w] == j) * 255
        contour = max(cv2.findContours(area_mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)[-2], key=cv2.contourArea)
        short, long = sorted(cv2.minAreaRect(contour)[1])
        if short <= 0:
            obs.update(reason='degenerate')
            continue
        px = cv2.countNonZero(area_mask)
        obs.update(area_px=px, aspect=long/short, short_px=short, long_px=long,
                   fill=cv2.contourArea(contour)/(short*long), bounds=[a, b, a+w, b+h])
        if min(x, y, a, b) == 0 or max(r, a+w) >= 640 or max(s, b+h) >= 480:
            obs.update(reason='truncated')
            continue
        if len(ids) > 1:
            obs.update(reason='fragmented')
            continue
        if counts[j] < c['min_pixels']:
            obs.update(reason='poor_overlap')
            continue
        if raw_labels is not None:
            # Opening may split a narrow bridge. A changed topology needs a new view.
            row, col = np.argwhere(area_mask != 0)[0]
            initial = raw_labels[b+row, a+col]
            parts = np.unique(labels[raw_labels == initial])
            if sum(int(t != 0 and stats[t, 4] >= c['min_pixels']) for t in parts) > 1:
                obs.update(reason='split_after_open')
                continue
        obs.update(reason='uncalibrated')
        if not ready:
            continue
        ref = _reference(c, h1, h2, u, v)
        if ref is None:
            obs.update(reason='no_reference')
            continue
        ratio = px / ref
        # Ignore the object's outer silhouette and count interior edge pixels only.
        core = cv2.erode(area_mask, np.ones((3, 3), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)
        if not cv2.countNonZero(core):
            obs.update(reason='no_interior')
            continue
        edges = cv2.Canny(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), *c['canny'])
        seam = cv2.countNonZero(cv2.bitwise_and(edges, core)) / cv2.countNonZero(core)
        obs.update(reference_px=ref, ratio=ratio, seam=seam)
        pad = c['pad_px']
        box_area = labels[max(0, y-pad):s+pad, max(0, x-pad):r+pad]
        # Return raw-image XYXY coordinates, also for nearby green missed by YOLO.
        obs['neighbors'] = []
        for z in np.unique(box_area):
            if z and z != j and stats[z, 4] >= c['min_pixels']:
                nx, ny, nw, nh = map(int, stats[z, :4])
                obs['neighbors'].append([nx, ny, nx+nw, ny+nh])
        if not _num(box.get('confidence')) or not c['min_confidence'] <= box['confidence'] <= 1:
            obs.update(reason='low_confidence')
        elif ratio < c['area_ratio'][0]:
            obs.update(reason='too_small')
        elif ratio > c['area_ratio'][1]:
            obs.update(state='suspect', reason='excess_area')
        elif not c['aspect'][0] <= obs['aspect'] <= c['aspect'][1] or obs['fill'] < c['min_fill']:
            obs.update(state='suspect', reason='shape')
        elif seam > c['max_seam']:
            obs.update(state='suspect', reason='seam')
        elif any(boxes[t]['kind'] != 'green' and X < a+w and R > a and Y < b+h and S > b
                 for t, (X, Y, R, S) in enumerate(rects)):
            obs.update(reason='other_color')
        else:
            obs.update(state='single', reason='candidate')
    for group in claimed.values():
        if len(group) > 1:
            for i in group:
                results[i].update(state='suspect' if 'ratio' in results[i] else 'unknown',
                                  reason='shared_component')
    if ready and not any(o and o['state'] == 'single' for o in results):
        for o in results:
            if o and o['state'] == 'suspect' and 'bounds' in o:
                a, b, r, s = o['bounds']
                o['split_area_px'] = _split(image[b:s, a:r], mask[b:s, a:r],
                                            c.get('watershed_peak_ratio'))
    return results


def analyze(image, boxes, config, h1=None, h2=None):
    """Return one JSON-ready observation per input box, None for non-green boxes.

    h1 and h2 must describe a verified, stable pose for this image. When either
    is missing no candidate can be single. Optional masks still yield raw metrics.
    """
    def unknown(reason):
        return [dict(state='unknown', reason=reason) if b.get('kind') == 'green' else None
                for b in boxes]
    if not any(b.get('kind') == 'green' for b in boxes):
        return [None] * len(boxes)
    try:
        if not isinstance(config, dict) or not _mask_ready(config):
            return unknown('uncalibrated')
        return _measure(image, boxes, config, h1, h2)
    except (ImportError, ValueError, TypeError, AttributeError, KeyError, OverflowError):
        return unknown('invalid_input')
