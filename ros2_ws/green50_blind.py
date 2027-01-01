"""Evaluate a saved static survey against independently entered ground truth."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import zipfile

import cv2
import numpy as np
from green50_2d import Gauge2D, view_id, rim_height
from green_samples import BURST, green


def evaluate(path, truth_path, diagnose_png=False):
    with Path(truth_path).open(encoding="utf-8-sig", newline="") as f:
        truth = {}
        for row in csv.DictReader(f):
            tag = row["id"].strip()
            xy = (float(row["right_cm"]), float(row["forward_cm"]))
            if not re.fullmatch(r"G\d{3}", tag) or tag in truth or not all(map(math.isfinite, xy)):
                raise ValueError("Invalid or duplicate truth row: " + tag)
            ref = (row.get("reference") or "").strip().upper()
            if ref not in ("", "L", "C", "R"):
                raise ValueError("Invalid reference: " + tag)
            truth[tag] = (*xy, ref or None)
    path = Path(path)
    if path.is_dir():
        docs = {p.stem: json.loads(p.read_text(encoding="utf8")) for p in path.glob("G*.json")}
    else:
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if re.fullmatch(r"G\d{3}\.json", n)]
            docs = {Path(n).stem: json.loads(z.read(n)) for n in names}
    if not docs or set(docs) != set(truth):
        raise ValueError("Sample IDs and truth IDs must match")
    results = []
    for tag, doc in sorted(docs.items()):
        if (doc["size"] != [640, 480] or (doc["sample"]["h1"], doc["sample"]["h2"]) != (120, 50)
                or doc["sample"].get("id", tag) != tag or len(doc["frames"]) != BURST):
            raise ValueError("Unexpected survey configuration: " + tag)
        gauge = Gauge2D()
        frames = doc["frames"]
        x, y, ref = truth[tag]
        row = dict(id=tag, truth_right_cm=x, truth_forward_cm=y, reference=ref,
                   matched_frames=sum(f["pixels"].get("pixel_status")=="MATCH" for f in frames))
        # Legacy files have one image per burst. Never turn it into seven view observations.
        inferred = None
        if diagnose_png and all("view" in f and f["view"] is None and "rim_profile" not in f for f in frames):
            if path.is_dir():
                raw = (path/(tag+".png")).read_bytes()
            else:
                with zipfile.ZipFile(path) as z:
                    raw = z.read(tag+".png")
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                inferred = view_id(image)
        for frame in frames:
            p = frame["pixels"] if len(green(frame)) <= 1 else {}
            view = inferred or frame.get("view")
            if "rim_y" in frame or view == "AUTO":
                # Recalculate from each original profile. Never reuse a displayed
                # rolling result or substitute one PNG for a missing observation.
                view = rim_height(frame.get("rim_profile"))
            text = gauge.read(p, view, ref or frame.get("reference"))
        if gauge.result:
            dx = gauge.result["right_cm"]-x
            dy = gauge.result["forward_cm"]-y
            row.update(status="PNG_DIAGNOSTIC" if inferred else "OK", **gauge.result,
                       error_right_cm=dx, error_forward_cm=dy, error_2d_cm=math.hypot(dx, dy))
        else:
            row.update(status=text)
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("survey", help="saved survey directory or ZIP")
    parser.add_argument("truth", help="CSV with id,right_cm,forward_cm and optional reference (L/C/R)")
    parser.add_argument("--diagnose-png", action="store_true",
                        help="estimate an unknown legacy view from its single PNG, diagnostic only")
    parser.add_argument("--output", help="new output CSV path")
    args = parser.parse_args()
    rows = evaluate(args.survey, args.truth, args.diagnose_png)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    if args.output:
        with Path(args.output).open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        print(row)
    errors = [r["error_2d_cm"] for r in rows if r["status"] == "OK"]
    print(f"Valid {len(errors)}/{len(rows)}")
    if errors:
        print(f"Mean 2D {sum(errors)/len(errors):.2f} cm, max {max(errors):.2f} cm")
    diag = [r["error_2d_cm"] for r in rows if r["status"] == "PNG_DIAGNOSTIC"]
    if diag:
        print(f"PNG diagnostic only: {len(diag)} points, mean {sum(diag)/len(diag):.2f} cm, max {max(diag):.2f} cm")


if __name__ == "__main__":
    main()
