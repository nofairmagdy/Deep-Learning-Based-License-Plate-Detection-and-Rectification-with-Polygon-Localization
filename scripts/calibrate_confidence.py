"""Check how well OCR confidence predicts correctness, on YOUR labelled plates.

The accept/review thresholds in .env.example are starting points. Token probabilities
from a vision-language model are not calibrated, so before trusting an "accepted"
result measure it: this script runs the real pipeline (including the real OCR
backend) over labelled images and reports accuracy per confidence band plus the
accuracy/coverage trade-off for candidate accept thresholds.

Labels: a CSV with two columns, ``filename,plate_text`` (e.g. ``car_001.jpg,IN AB 1234``).

    python scripts/calibrate_confidence.py --images DIR --labels labels.csv --out calibration.json
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.config import Settings  # noqa: E402
from app.factory import build_ocr_engine, build_plate_detector, build_vehicle_detector  # noqa: E402
from app.pipeline.recognition_pipeline import RecognitionPipeline  # noqa: E402
from app.services.validation import normalize  # noqa: E402


def key(text: str | None) -> str:
    """Compare plates ignoring separators."""
    return normalize(text or "").replace(" ", "")


def summarize(rows: list[dict], thresholds: list[float]) -> dict:
    read = [r for r in rows if r["predicted"]]
    with_conf = [r for r in read if r["confidence"] is not None]
    out = {
        "images": len(rows),
        "plate_read": len(read),
        "exact_match_all_images": round(sum(r["correct"] for r in rows) / max(len(rows), 1), 4),
        "exact_match_when_read": round(sum(r["correct"] for r in read) / max(len(read), 1), 4),
        "with_confidence": len(with_conf),
        "bands": [],
        "accept_threshold_tradeoff": [],
    }
    edges = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0000001]
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        band = [r for r in with_conf if lo <= r["confidence"] < hi]
        if band:
            out["bands"].append(
                {
                    "confidence": f"[{lo:.2f}, {min(hi, 1.0):.2f})",
                    "n": len(band),
                    "accuracy": round(float(np.mean([r["correct"] for r in band])), 4),
                    "mean_confidence": round(float(np.mean([r["confidence"] for r in band])), 4),
                }
            )
    for t in thresholds:
        acc = [r for r in with_conf if r["confidence"] >= t and r["format_valid"]]
        out["accept_threshold_tradeoff"].append(
            {
                "threshold": t,
                "auto_accepted_share": round(len(acc) / max(len(rows), 1), 4),
                "accuracy_of_auto_accepted": round(float(np.mean([r["correct"] for r in acc])), 4) if acc else None,
                "wrong_auto_accepted": int(sum(not r["correct"] for r in acc)),
            }
        )
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    logging.disable(logging.CRITICAL)

    labels = {row[0].strip(): row[1].strip() for row in csv.reader(open(args.labels, newline="")) if len(row) >= 2}
    s = Settings()
    ocr = build_ocr_engine(s)
    health = await ocr.health()
    if not (health.get("reachable") and health.get("model_available")):
        raise SystemExit(f"OCR backend not ready ({health}); calibration needs the real model.")
    pipe = RecognitionPipeline(s, build_plate_detector(s), ocr, build_vehicle_detector(s))

    rows = []
    for name, truth in labels.items():
        img = cv2.imread(str(args.images / name))
        if img is None:
            continue
        best = (await pipe.run(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))).best
        rows.append(
            {
                "file": name,
                "predicted": best.plate_text if best else None,
                "confidence": best.ocr.confidence if best and best.ocr else None,
                "format_valid": bool(best and best.validation and best.validation.format_valid),
                "status": best.decision.status.value if best else "no_plate",
                "correct": bool(best and key(best.plate_text) == key(truth)),
            }
        )
    report = {
        "ocr_model": s.ollama_model,
        "confidence_metric": s.ocr_confidence_metric,
        "summary": summarize(rows, [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]),
    }
    print(json.dumps(report, indent=2))
    if args.out:
        # Per-image rows contain plate text (personal data): keep this file out of git.
        args.out.write_text(json.dumps({**report, "rows": rows}, indent=2))
    await ocr.aclose()


if __name__ == "__main__":
    asyncio.run(main())
