"""Export an Ultralytics YOLOv8 detector to ONNX and compare the ONNX Runtime
wrapper used by the service (app/models/vehicle_detector.py) with Ultralytics.

Requires ``pip install ultralytics`` (AGPL-3.0). Only needed for export, not for serving.

Usage:
    python scripts/export_yolo_onnx.py --model yolov8n.pt --out models/yolov8n.onnx [--images DIR]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.models.vehicle_detector import VehicleDetector  # noqa: E402


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--out", type=Path, default=Path("models/yolov8n.onnx"))
    ap.add_argument("--images", type=Path, default=None)
    ap.add_argument("--num-images", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO

    yolo = YOLO(args.model)
    if not args.skip_export:
        exported = yolo.export(format="onnx", imgsz=args.imgsz, opset=17, dynamic=False, verbose=False)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if Path(exported).resolve() != args.out.resolve():
            shutil.move(exported, args.out)
    if not args.images:
        return 0

    classes = [2, 3, 5, 7]
    det = VehicleDetector(args.out, imgsz=args.imgsz, class_ids=classes)
    files = sorted(args.images.glob("*.jpg"))[: args.num_images]
    agree = both = only_ref = only_onnx = 0
    ious, t_ref, t_onnx = [], [], []
    for f in files:
        rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        s = time.perf_counter()
        res = yolo(rgb[..., ::-1], classes=classes, imgsz=args.imgsz, verbose=False, agnostic_nms=True)[0]
        t_ref.append(time.perf_counter() - s)
        ref = res.boxes.xyxy.cpu().numpy()
        s = time.perf_counter()
        mine = det.detect(rgb)
        t_onnx.append(time.perf_counter() - s)
        if len(ref) and mine:
            both += 1
            areas = (ref[:, 2] - ref[:, 0]) * (ref[:, 3] - ref[:, 1])
            m = mine[0]
            v = iou(ref[areas.argmax()], (m.x1, m.y1, m.x2, m.y2))
            ious.append(v)
            agree += v >= 0.9
        elif len(ref):
            only_ref += 1
        elif mine:
            only_onnx += 1
    report = {
        "model": args.model,
        "images": len(files),
        "both_detect": both,
        "only_ultralytics": only_ref,
        "only_onnx_wrapper": only_onnx,
        "largest_box_iou_mean": round(float(np.mean(ious)), 4) if ious else None,
        "largest_box_iou_ge_0.9": int(agree),
        "median_ms_ultralytics_torch": round(float(np.median(t_ref[5:]) * 1e3), 1),
        "median_ms_onnx_wrapper": round(float(np.median(t_onnx[5:]) * 1e3), 1),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
