"""Per-stage latency of the recognition pipeline, run in-process (no HTTP).

OCR modes:
  --ocr disabled   detection + rectification only (default)
  --ocr stub       scripted OCR answer with a fixed artificial delay (--ocr-delay-ms);
                   measures pipeline overhead, NOT Qwen2.5-VL
  --ocr ollama     the real OCR backend from ALPR_OLLAMA_URL / ALPR_OLLAMA_MODEL

    python benchmarks/benchmark_pipeline.py --images DIR --ocr ollama --out benchmarks/results/pipeline.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.config import Settings  # noqa: E402
from app.factory import build_ocr_engine, build_plate_detector, build_vehicle_detector  # noqa: E402
from app.models.ocr_engine import DisabledOcrEngine, OcrResult  # noqa: E402
from app.pipeline.recognition_pipeline import RecognitionPipeline  # noqa: E402
from benchmarks.common import environment, load_images, percentiles  # noqa: E402

STAGES = ("vehicle_detection", "plate_detection", "rectification", "ocr", "validation", "total")


class StubOcr:
    name = "stub"

    def __init__(self, delay_ms: float) -> None:
        self.delay = delay_ms / 1e3

    async def read(self, plate_rgb):
        await asyncio.sleep(self.delay)
        return OcrResult("IN-AB 1234", 0.95, 0.95, 0.97)

    async def health(self):
        return {"reachable": True, "model_available": True}

    async def aclose(self):
        return None


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, default=None)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--ocr", choices=["disabled", "stub", "ollama"], default="disabled")
    ap.add_argument("--ocr-delay-ms", type=float, default=0.0)
    ap.add_argument("--no-vehicle", action="store_true")
    ap.add_argument("--backend", choices=["onnx", "torch"], default="onnx")
    ap.add_argument("--yolo", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    logging.disable(logging.CRITICAL)

    over = {"inference_backend": args.backend, "vehicle_detection_enabled": not args.no_vehicle}
    if args.yolo:
        over["yolo_onnx_path"] = args.yolo
    s = Settings(**over)
    ocr = {"disabled": DisabledOcrEngine(), "stub": StubOcr(args.ocr_delay_ms)}.get(args.ocr) or build_ocr_engine(s)
    pipe = RecognitionPipeline(s, build_plate_detector(s), ocr, build_vehicle_detector(s))
    images, source = load_images(args.images, args.n + args.warmup)

    for im in images[: args.warmup]:
        await pipe.run(im)
    stage_ms = {k: [] for k in STAGES}
    statuses: dict[str, int] = {}
    started = time.perf_counter()
    for im in images[args.warmup :]:
        r = await pipe.run(im)
        for k in STAGES:
            if k in r.timings_ms:
                stage_ms[k].append(r.timings_ms[k])
        key = r.best.decision.status.value + ":" + ",".join(r.best.decision.reasons[:1]) if r.best else "no_plate"
        statuses[key] = statuses.get(key, 0) + 1
    wall = time.perf_counter() - started
    n = len(images) - args.warmup

    weights = s.wpod_onnx_path if args.backend == "onnx" else s.wpod_torch_weights
    report = {
        "benchmark": "pipeline_in_process_sequential",
        "inputs": source,
        "requests": n,
        "ocr_mode": args.ocr
        if args.ocr != "stub"
        else f"stub ({args.ocr_delay_ms} ms artificial delay, not a real model)",
        "ocr_model": s.ollama_model if args.ocr == "ollama" else None,
        "vehicle_detector": None if args.no_vehicle else s.yolo_onnx_path.name,
        "plate_detector": f"{weights.name} ({args.backend})",
        "environment": environment(),
        "stages": {k: percentiles(v) for k, v in stage_ms.items() if v and not (k == "ocr" and args.ocr == "disabled")},
        "throughput_rps_sequential": round(n / wall, 2),
        "outcomes": statuses,
    }
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
    await ocr.aclose()


if __name__ == "__main__":
    asyncio.run(main())
