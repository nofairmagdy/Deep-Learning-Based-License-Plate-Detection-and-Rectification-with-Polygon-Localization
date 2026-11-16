"""Measure how the two decoder clamp conventions in the thesis code differ on real images.

research/decoding_top_k.py clamps ax and ay (y-shear); research/losses.py and
research/decoding.py clamp ax and by (y-scale). This script runs a checkpoint over a
folder of vehicle crops and reports, for the highest-scoring cell per image:

* how often the raw ay / by terms are negative (i.e. how often each clamp is active),
* the mean corner displacement between the two decodings,
* optionally, a *proxy* accuracy: IoU between the axis-aligned bounding box of the
  decoded quadrilateral and a ground-truth box (``name;x,y,w,h;...`` list files, x/y = top-left).
  This is a bounding-box proxy, not the polygon IoU used in the thesis.

Usage:
    python scripts/decoder_clamp_study.py --weights W.pth --images DIR [--boxes Day01.txt Day02.txt]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.models.plate_detector import TorchPlateBackend  # noqa: E402
from app.pipeline import geometry as geo  # noqa: E402


def load_boxes(files: list[Path]) -> dict[str, tuple[float, float, float, float]]:
    boxes: dict[str, tuple[float, float, float, float]] = {}
    pattern = re.compile(r"([^;\s]+\.jpg);([\d.eE+-]+),([\d.eE+-]+),([\d.eE+-]+),([\d.eE+-]+)")
    for f in files:
        # entries without a box (name directly followed by the next name) are skipped
        for name, x, y, w, h in pattern.findall(f.read_text()):
            x, y, w, h = float(x), float(y), float(w), float(h)
            boxes[name] = (x, y, x + w, y + h)
    return boxes


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--boxes", type=Path, nargs="*", default=[])
    ap.add_argument("--det-thresh", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    backend = TorchPlateBackend(args.weights)
    boxes = load_boxes(args.boxes)
    files = sorted(args.images.glob("*.jpg"))
    if args.limit:
        files = files[: args.limit]

    modes = ("thesis", "loss", "none")
    n = det = ay_neg = by_neg = 0
    disp: list[float] = []
    ious: dict[str, list[float]] = {m: [] for m in modes}
    for f in files:
        bgr = cv2.imread(str(f))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        canvas, scale = geo.letterbox_top_left(rgb, 208)
        logits, aff = backend.forward(geo.to_model_input(canvas))
        prob = geo.softmax(logits)[0, 0]
        n += 1
        quads = {}
        for m in modes:
            c, s, cells = geo.decode_topk(prob, aff[0], 8, 1, m)
            quads[m] = c[0] / scale
        if s[0] < args.det_thresh:
            continue
        det += 1
        i, j = cells[0]
        ay_neg += aff[0, 3, i, j] < 0
        by_neg += aff[0, 4, i, j] < 0
        disp.append(float(np.linalg.norm(quads["thesis"] - quads["loss"], axis=1).mean()))
        if f.name in boxes:
            for m in modes:
                q = quads[m]
                ious[m].append(box_iou((q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()), boxes[f.name]))

    d = np.array(disp)
    report = {
        "weights": args.weights.name,
        "images": n,
        "detected_at_threshold": det,
        "ay_negative_fraction": round(ay_neg / max(det, 1), 4),
        "by_negative_fraction": round(by_neg / max(det, 1), 4),
        "corner_displacement_px_thesis_vs_loss": {
            "mean": round(float(d.mean()), 3),
            "p50": round(float(np.percentile(d, 50)), 3),
            "p95": round(float(np.percentile(d, 95)), 3),
            "max": round(float(d.max()), 3),
            "fraction_over_1px": round(float((d > 1).mean()), 4),
        },
        "bbox_proxy": {
            m: {
                "n": len(v),
                "mean_iou": round(float(np.mean(v)), 4),
                "iou_ge_0.5": round(float((np.array(v) >= 0.5).mean()), 4),
                "iou_ge_0.7": round(float((np.array(v) >= 0.7).mean()), 4),
            }
            for m, v in ious.items()
            if v
        },
    }
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
