"""Export a trained WPOD-Net (FPN, stride 8) checkpoint to ONNX and verify it.

The export is validated against the original PyTorch model on real images (or
random tensors if no image folder is given) and the largest absolute output
difference is reported. The script exits non-zero if the difference exceeds
``--tolerance`` so it can be used in CI.

Usage:
    python scripts/export_wpod_onnx.py --weights W.pth --out models/wpod_fpn_s8.onnx [--images DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.models.plate_detector import OnnxPlateBackend, load_torch_wpod  # noqa: E402
from app.pipeline import geometry as geo  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("models/wpod_fpn_s8.onnx"))
    ap.add_argument("--images", type=Path, default=None, help="folder of .jpg images for the parity check")
    ap.add_argument("--num-images", type=int, default=200)
    ap.add_argument("--dim", type=int, default=208)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--tolerance", type=float, default=1e-4)
    args = ap.parse_args()

    import onnx
    import torch

    model = load_torch_wpod(args.weights)
    dummy = torch.zeros(1, 3, args.dim, args.dim)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy,),
        str(args.out),
        input_names=["image"],
        output_names=["logits", "affines"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}, "affines": {0: "batch"}},
        opset_version=args.opset,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(args.out)))

    backend = OnnxPlateBackend(args.out)
    if args.images:
        files = sorted(args.images.glob("*.jpg"))[: args.num_images]
        inputs = [
            geo.to_model_input(geo.letterbox_top_left(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB), args.dim)[0])
            for f in files
        ]
        source = f"{len(inputs)} images from {args.images.name}"
    else:
        rng = np.random.default_rng(0)
        inputs = [rng.standard_normal((1, 3, args.dim, args.dim), dtype=np.float32) for _ in range(args.num_images)]
        source = f"{len(inputs)} random tensors"

    max_logit = max_aff = max_prob = max_corner = 0.0
    same_cell = 0
    for x in inputs:
        with torch.no_grad():
            t_logits, t_aff = (o.numpy() for o in model(torch.from_numpy(x)))
        o_logits, o_aff = backend.forward(x)
        max_logit = max(max_logit, float(np.abs(t_logits - o_logits).max()))
        max_aff = max(max_aff, float(np.abs(t_aff - o_aff).max()))
        tp, op = geo.softmax(t_logits)[0, 0], geo.softmax(o_logits)[0, 0]
        max_prob = max(max_prob, float(np.abs(tp - op).max()))
        tc, _, tcell = geo.decode_topk(tp, t_aff[0], 8, 1, "loss")
        oc, _, ocell = geo.decode_topk(op, o_aff[0], 8, 1, "loss")
        if tuple(tcell[0]) == tuple(ocell[0]):
            same_cell += 1
            max_corner = max(max_corner, float(np.abs(tc - oc).max()))

    report = {
        "checkpoint": args.weights.name,
        "checkpoint_sha256": sha256(args.weights),
        "onnx": str(args.out),
        "onnx_sha256": sha256(args.out),
        "onnx_bytes": args.out.stat().st_size,
        "opset": args.opset,
        "torch": torch.__version__,
        "onnx_version": onnx.__version__,
        "parity_inputs": source,
        "max_abs_diff_logits": max_logit,
        "max_abs_diff_affines": max_aff,
        "max_abs_diff_plate_probability": max_prob,
        "same_top_cell": f"{same_cell}/{len(inputs)}",
        "max_abs_diff_decoded_corners_px_208_canvas": max_corner,
        "tolerance": args.tolerance,
    }
    print(json.dumps(report, indent=2))
    args.out.with_suffix(".export.json").write_text(json.dumps(report, indent=2))
    ok = max(max_logit, max_aff) <= args.tolerance and same_cell == len(inputs)
    print("PARITY OK" if ok else "PARITY FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
