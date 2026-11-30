"""Run the thesis evaluation (research/eval_test_top_k.py) with different decoder clamps.

The thesis script decodes with research/decoding_top_k.py, which clamps ax and ay.
research/losses.py and research/decoding.py clamp ax and by. This wrapper runs the
unmodified thesis evaluation once per variant, replacing only the decoder function
in the evaluation module's namespace. Metrics, candidate selection, thresholds,
dataset loading and preprocessing are the thesis code.

Usage (from the repository root):
    python scripts/thesis_eval_decoder_variants.py --ckpt W.pth --images DIR --ann_dir DIR \
        --variants thesis loss --out-dir benchmarks/results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))  # the thesis modules import each other by bare name

import decoding_top_k  # noqa: E402
import eval_test_top_k  # noqa: E402
import torch  # noqa: E402

_thesis_decoder = decoding_top_k.decode_affine_to_corners


def _with_clamp(clamped_channels: tuple[int, ...]):
    """Decoder identical to decoding_top_k except for which affine channels are clamped >= 0."""

    def decode(aff_pred, cls_prob, stride, plate_ch=0, clamp_scale=True, topk=1):
        aff = aff_pred.clone()
        if clamp_scale:
            for c in clamped_channels:
                aff[:, c] = aff[:, c].clamp(min=0)
        return _thesis_decoder(aff, cls_prob, stride=stride, plate_ch=plate_ch, clamp_scale=False, topk=topk)

    return decode


VARIANTS = {
    "thesis": _thesis_decoder,  # ax, ay clamped (decoding_top_k.py as committed)
    "loss": _with_clamp((0, 4)),  # ax, by clamped (losses.py, decoding.py)
    "none": _with_clamp(()),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--ann_dir", required=True)
    ap.add_argument("--variants", nargs="+", default=["thesis", "loss"], choices=sorted(VARIANTS))
    ap.add_argument("--out-dir", type=Path, default=ROOT / "benchmarks" / "results")
    ap.add_argument("--label", default=None, help="name used in output files (default: checkpoint stem)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--iou-thresh", type=float, default=0.5)
    args = ap.parse_args()

    label = args.label or Path(args.ckpt).stem
    if args.iou_thresh != 0.5:
        label += f"_iou{args.iou_thresh:g}"
    summary = {}
    for variant in args.variants:
        # Same defaults as the thesis script's own command line.
        sys.argv = [
            "eval_test_top_k.py",
            "--images",
            args.images,
            "--ann_dir",
            args.ann_dir,
            "--ckpt",
            args.ckpt,
            "--workers",
            str(args.workers),
            "--limit",
            str(args.limit),
            "--iou-thresh",
            str(args.iou_thresh),
            "--save-json",
            str(args.out_dir / f"thesis_eval_{label}_{variant}.json"),
        ]
        eval_test_top_k.decode_affine_to_corners = VARIANTS[variant]
        print(f"\n######## decoder variant: {variant} ########")
        torch.manual_seed(0)
        eval_test_top_k.main()
        summary[variant] = json.loads((args.out_dir / f"thesis_eval_{label}_{variant}.json").read_text())
    keys = ["mean_iou_all", "mean_jcc_all", "precision_iou", "recall_iou", "f1_iou", "map50", "mean_iou_matched"]
    print("\nmetric".ljust(22) + "".join(v.rjust(10) for v in summary))
    for k in keys:
        print(k.ljust(21) + "".join(f"{summary[v][k]:10.4f}" for v in summary))


if __name__ == "__main__":
    main()
