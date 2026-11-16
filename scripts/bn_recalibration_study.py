"""Does it matter that the BatchNorm layers use momentum=0.99?

In PyTorch, ``momentum`` is the weight of the *newest* batch, so with 0.99 the stored
running statistics are essentially those of the last training batches. This script
keeps the trained weights, re-estimates only the BatchNorm running mean/variance as a
plain average over a calibration half of an image folder, and compares both variants
on the other half using the bounding-box proxy from decoder_clamp_study.py.

It never modifies the checkpoint. Usage:
    python scripts/bn_recalibration_study.py --weights W.pth --images DIR --boxes Day01.txt Day02.txt
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.models.plate_detector import load_torch_wpod  # noqa: E402
from app.pipeline import geometry as geo  # noqa: E402
from scripts.decoder_clamp_study import box_iou, load_boxes  # noqa: E402


def load_inputs(files):
    out = []
    for f in files:
        rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        canvas, scale = geo.letterbox_top_left(rgb, 208)
        out.append((f.name, geo.to_model_input(canvas), scale))
    return out


def evaluate(model, items, boxes, torch):
    ious, det = [], 0
    with torch.no_grad():
        for name, x, scale in items:
            logits, aff = (o.numpy() for o in model(torch.from_numpy(x)))
            c, s, _ = geo.decode_topk(geo.softmax(logits)[0, 0], aff[0], 8, 1, "loss")
            if s[0] < 0.5:
                ious.append(0.0)
                continue
            det += 1
            q = c[0] / scale
            ious.append(box_iou((q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()), boxes[name]))
    a = np.array(ious)
    return {
        "images": len(items),
        "detected": det,
        "mean_bbox_iou": round(float(a.mean()), 4),
        "bbox_iou_ge_0.5": round(float((a >= 0.5).mean()), 4),
        "bbox_iou_ge_0.7": round(float((a >= 0.7).mean()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--boxes", type=Path, nargs="+", required=True)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    import torch

    boxes = load_boxes(args.boxes)
    files = [f for f in sorted(args.images.glob("*.jpg")) if f.name in boxes]
    calib, test = load_inputs(files[0::2]), load_inputs(files[1::2])

    model = load_torch_wpod(args.weights)
    recal = copy.deepcopy(model)
    bns = [m for m in recal.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    stored = [(m.running_mean.clone(), m.running_var.clone()) for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average over all calibration batches
    recal.train()
    with torch.no_grad():
        for i in range(0, len(calib), args.batch):
            recal(torch.from_numpy(np.concatenate([x for _, x, _ in calib[i : i + args.batch]])))
    recal.eval()
    rel_mean = [float(((m.running_mean - sm).abs() / (sv.sqrt() + 1e-6)).mean()) for m, (sm, sv) in zip(bns, stored)]
    var_ratio = [float((m.running_var / (sv + 1e-6)).log().abs().mean()) for m, (_, sv) in zip(bns, stored)]
    print(
        json.dumps(
            {
                "weights": args.weights.name,
                "calibration_images": len(calib),
                "bn_layers": len(bns),
                "mean_shift_in_stored_std_units": {
                    "median_over_layers": round(float(np.median(rel_mean)), 3),
                    "max": round(max(rel_mean), 3),
                },
                "abs_log_variance_ratio": {
                    "median_over_layers": round(float(np.median(var_ratio)), 3),
                    "max": round(max(var_ratio), 3),
                },
                "stored_statistics": evaluate(model, test, boxes, torch),
                "recalibrated_statistics": evaluate(recal, test, boxes, torch),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
