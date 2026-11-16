"""WPOD-Net forward latency: original PyTorch model vs ONNX Runtime, CPU, batch 1.

Measures the network only (pre/post-processing excluded) on identical inputs,
interleaved so both backends see the same machine conditions.

    python benchmarks/benchmark_wpod.py --weights models/wpod_fpn_s8.pth --onnx models/wpod_fpn_s8.onnx [--images DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.models.plate_detector import OnnxPlateBackend, TorchPlateBackend  # noqa: E402
from app.pipeline import geometry as geo  # noqa: E402
from benchmarks.common import environment, load_images, percentiles  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=Path("models/wpod_fpn_s8.pth"))
    ap.add_argument("--onnx", type=Path, default=Path("models/wpod_fpn_s8.onnx"))
    ap.add_argument("--images", type=Path, default=None)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--threads", type=int, default=0, help="0 = library default")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    backends = {"pytorch": TorchPlateBackend(args.weights), "onnxruntime": OnnxPlateBackend(args.onnx, args.threads)}
    images, source = load_images(args.images, args.n)
    inputs = [geo.to_model_input(geo.letterbox_top_left(im, 208)[0]) for im in images]

    for x in inputs[: args.warmup]:
        for b in backends.values():
            b.forward(x)
    times = {k: [] for k in backends}
    for x in inputs:
        for name, b in backends.items():
            t = time.perf_counter()
            b.forward(x)
            times[name].append((time.perf_counter() - t) * 1e3)

    report = {
        "benchmark": "wpod_forward_batch1",
        "inputs": source,
        "warmup": args.warmup,
        "threads": args.threads or f"default (torch={torch.get_num_threads()})",
        "environment": environment(),
        "results": {k: percentiles(v) for k, v in times.items()},
    }
    pt, ox = report["results"]["pytorch"]["p50_ms"], report["results"]["onnxruntime"]["p50_ms"]
    report["onnxruntime_vs_pytorch_p50_ratio"] = round(ox / pt, 3)
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
