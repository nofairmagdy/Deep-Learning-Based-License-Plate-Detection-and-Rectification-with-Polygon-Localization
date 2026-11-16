"""Run the detection + rectification part of the service pipeline over a folder and
compare decoded plate polygons with axis-aligned ground-truth boxes
(``name;x,y,w,h;...`` list files). Bounding-box proxy only; the thesis metrics
(polygon IoU, JCC, mAP) live in research/eval_test_top_k.py.

Usage:
    python scripts/eval_bbox_proxy.py --images DIR --boxes Day01.txt Day02.txt [--no-vehicle] [--backend torch]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.config import Settings  # noqa: E402
from app.factory import build_plate_detector, build_vehicle_detector  # noqa: E402
from app.models.ocr_engine import DisabledOcrEngine  # noqa: E402
from app.pipeline.recognition_pipeline import RecognitionPipeline  # noqa: E402
from scripts.decoder_clamp_study import box_iou, load_boxes  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--boxes", type=Path, nargs="+", required=True)
    ap.add_argument("--no-vehicle", action="store_true")
    ap.add_argument("--backend", choices=["onnx", "torch"], default="onnx")
    ap.add_argument("--clamp", choices=["thesis", "loss", "none"], default="loss")
    ap.add_argument("--yolo", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    logging.disable(logging.CRITICAL)

    overrides = {
        "inference_backend": args.backend,
        "decoder_clamp": args.clamp,
        "vehicle_detection_enabled": not args.no_vehicle,
    }
    if args.yolo:
        overrides["yolo_onnx_path"] = args.yolo
    s = Settings(**overrides)
    pipe = RecognitionPipeline(s, build_plate_detector(s), DisabledOcrEngine(), build_vehicle_detector(s))
    boxes = load_boxes(args.boxes)
    files = [f for f in sorted(args.images.glob("*.jpg")) if f.name in boxes]
    if args.limit:
        files = files[: args.limit]

    ious, n_det, n_vehicle, n_fallback, flags, lat = [], 0, 0, 0, {}, []
    for f in files:
        rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        t = time.perf_counter()
        r = pipe.detect_and_rectify(rgb)
        lat.append((time.perf_counter() - t) * 1e3)
        n_vehicle += r.vehicle_detected
        n_fallback += r.used_full_image
        if not r.plates:
            ious.append(0.0)
            continue
        n_det += 1
        q = r.plates[0].quad
        ious.append(box_iou((q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()), boxes[f.name]))
        for fl in r.plates[0].quality_flags + ([] if r.plates[0].rectification_successful else ["not_rectified"]):
            flags[fl] = flags.get(fl, 0) + 1
    a = np.array(ious)
    print(
        json.dumps(
            {
                "images": len(files),
                "vehicle_detection": not args.no_vehicle,
                "backend": args.backend,
                "clamp": args.clamp,
                "vehicle_found": n_vehicle,
                "full_image_fallback_used": n_fallback,
                "plate_detected": n_det,
                "mean_bbox_iou_all_images": round(float(a.mean()), 4),
                "bbox_iou_ge_0.5_all_images": round(float((a >= 0.5).mean()), 4),
                "bbox_iou_ge_0.7_all_images": round(float((a >= 0.7).mean()), 4),
                "quality_flags": flags,
                "latency_ms_p50": round(float(np.percentile(lat, 50)), 1),
                "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
