import os
import argparse
import random
import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset_json import WPODJsonDataset
from dataset_txt import WPODTxtDataset
#from model import WPODNet
from model_fpn_str8 import WPODNet
#from model_fpn_str16 import WPODNet

#from decoding import decode_affine_to_corners
from decoding_top_k import decode_affine_to_corners
from metrics import iou_polygon_cv2, jaccard_centroid_coefficient_cv2
#from config import shrink_alpha, INPUT_DIM, STRIDE, PLATE_CH

# Prefer project defaults, but stay robust if config.py differs across machines.
try:
    from config import STRIDE as DEFAULT_STRIDE
except Exception:
    DEFAULT_STRIDE = 16

try:
    from config import INPUT_DIM as DEFAULT_DIM
except Exception:
    DEFAULT_DIM = 208

try:
    from config import PLATE_CH as DEFAULT_PLATE_CH
except Exception:
    DEFAULT_PLATE_CH = 0


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def average_precision_from_pr(scores, tp_flags, num_gt: int) -> float:
    """
    Compute AP from confidence-ranked detections.
    Since this task has one class (license plate), AP == mAP.
    """
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    tp_flags = np.asarray(tp_flags, dtype=np.int32).reshape(-1)

    if num_gt <= 0 or scores.size == 0:
        return 0.0

    order = np.argsort(-scores)
    tp = tp_flags[order]
    fp = 1 - tp

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recall = tp_cum / (num_gt + 1e-8)
    precision = tp_cum / (tp_cum + fp_cum + 1e-8)

    # precision envelope
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap


def _apply_ema_shadow_(model: torch.nn.Module, ema_shadow):
    """
    Apply EMA shadow weights saved by train_unified_last.py full checkpoints.
    ema_shadow is a list of tensors aligned with model.parameters() where requires_grad=True.
    """
    if ema_shadow is None:
        raise ValueError("Checkpoint does not contain 'ema_shadow' (or it's None). "
                         "Use a checkpoint saved with full state, or disable --use-ema-shadow.")

    shadow = ema_shadow
    params = [p for p in model.parameters() if p.requires_grad]
    if len(shadow) != len(params):
        raise ValueError(f"ema_shadow length mismatch: shadow={len(shadow)} params={len(params)}")

    with torch.no_grad():
        for p, s in zip(params, shadow):
            p.copy_(s.to(device=p.device, dtype=p.dtype))


def eval_iou50_detection(
    pred_corners,
    gt_corners,
    pred_scores=None,
    det_thresh: float = 0.5,
    iou_thresh: float = 0.5,
):
    """
    Paper-aligned detection metrics for 1 GT polygon per image and 1 prediction per image.

    - If pred_scores is provided and score < det_thresh => "no detection" (FN)
    - Else compute IoU:
        IoU >= iou_thresh => TP (and contributes to matched-only mean IoU)
        IoU <  iou_thresh => FP + FN

    Returns dict with precision/recall/f1, mean_iou_matched, match_rate, counts.
    """
    pred_corners = np.asarray(pred_corners)
    gt_corners   = np.asarray(gt_corners)
    assert pred_corners.shape[0] == gt_corners.shape[0], "pred/gt batch size mismatch"
    B = pred_corners.shape[0]

    if pred_scores is None:
        pred_scores = np.ones((B,), dtype=np.float32)
    else:
        pred_scores = np.asarray(pred_scores, dtype=np.float32).reshape(-1)
        assert pred_scores.shape[0] == B, "pred_scores length mismatch"

    tp = fp = fn = 0
    matched_iou_sum = 0.0
    matched_count = 0

    for i in range(B):
        score = float(pred_scores[i])
        if score < det_thresh:
            fn += 1
            continue

        iou = iou_polygon_cv2(pred_corners[i], gt_corners[i])
        if iou >= iou_thresh:
            tp += 1
            matched_iou_sum += float(iou)
            matched_count += 1
        else:
            fp += 1
            fn += 1

    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)

    mean_iou_matched = matched_iou_sum / max(1, matched_count)
    match_rate       = tp / max(1, B)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou_matched": mean_iou_matched,
        "match_rate": match_rate,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "matched_count": matched_count,
        "count": B,
    }


def build_test_loader(args):
    if args.dataset == "json":
        if not args.ann_dir:
            raise SystemExit("Please provide --ann_dir for dataset=json")
        ds = WPODJsonDataset(
            args.images,
            args.ann_dir,
            augment=False,              # IMPORTANT: no augmentation in test
            dim=args.dim,
            stride=args.stride,
            shrink_alpha=args.shrink_alpha,
            centroid_fallback=args.centroid_fallback,
            limit=(args.limit if args.limit > 0 else None),
            shuffle_data=False,
        )
    else:
        ds = WPODTxtDataset(
            args.images,
            augment=False,              # IMPORTANT: no augmentation in test
            dim=args.dim,
            stride=args.stride,
            shrink_alpha=args.shrink_alpha,
            centroid_fallback=args.centroid_fallback,
        )

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    return loader


def load_model(args, device):
    model = WPODNet().to(device, memory_format=torch.channels_last)
    ckpt = torch.load(args.ckpt, map_location=device)

    # Accept different checkpoint formats
    state_dict = None
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            # Could be a plain state_dict dict
            # Heuristic: check for typical keys
            if any(k.startswith("backbone.") or k.startswith("prob_layer.") for k in ckpt.keys()):
                state_dict = ckpt
    else:
        state_dict = ckpt

    if state_dict is None:
        raise ValueError(f"Unrecognized checkpoint format at: {args.ckpt}")

    model.load_state_dict(state_dict, strict=True)

    # Optionally apply EMA shadow (only available in full checkpoints)
    if args.use_ema_shadow:
        if not isinstance(ckpt, dict) or "ema_shadow" not in ckpt:
            raise ValueError("--use-ema-shadow was set, but checkpoint has no 'ema_shadow'. "
                             "Provide a full checkpoint (last_full.pth) or disable this flag.")
        _apply_ema_shadow_(model, ckpt.get("ema_shadow"))

    model.eval()
    return model


def select_best_candidate_per_image(
    corners_topk,
    scores_topk,
    gt_corners,
    det_thresh: float = 0.5,
    use_oracle_iou: bool = False,
):
    """
    Select one candidate per image from top-k decoded quads.

    Args:
        corners_topk: (B, K, 4, 2)
        scores_topk:  (B, K)
        gt_corners:   (B, 4, 2) numpy array
        det_thresh:   confidence threshold
        use_oracle_iou:
            False -> choose highest-score candidate above threshold
            True  -> choose candidate with highest IoU to GT (debug upper-bound only)

    Returns:
        pred_np: (B,4,2) selected quads
        pred_scores: (B,) selected confidence scores
    """
    corners_topk = corners_topk.detach().cpu().numpy()
    scores_topk = scores_topk.detach().cpu().numpy()

    B, K = scores_topk.shape
    pred_list = []
    score_list = []

    for b in range(B):
        cand_quads = corners_topk[b]   # (K,4,2)
        cand_scores = scores_topk[b]   # (K,)

        valid_idx = np.where(cand_scores >= det_thresh)[0]

        if len(valid_idx) == 0:
            # fallback: keep highest-score candidate but score=0 so it becomes FN in eval
            best_idx = int(np.argmax(cand_scores))
            pred_list.append(cand_quads[best_idx])
            score_list.append(0.0)
            continue

        if use_oracle_iou:
            # DEBUG ONLY: upper bound, uses GT
            best_iou = -1.0
            best_idx = int(valid_idx[0])
            for k in valid_idx:
                iou = iou_polygon_cv2(cand_quads[k], gt_corners[b])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = int(k)
        else:
            # Real evaluation choice: highest confidence among valid top-k
            best_local = np.argmax(cand_scores[valid_idx])
            best_idx = int(valid_idx[best_local])

        pred_list.append(cand_quads[best_idx])
        score_list.append(float(cand_scores[best_idx]))

    pred_np = np.stack(pred_list, axis=0)         # (B,4,2)
    pred_scores = np.asarray(score_list, dtype=np.float32)
    return pred_np, pred_scores


@torch.no_grad()
def run_test(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    loader = build_test_loader(args)
    model = load_model(args, device)

    # Accumulators (all-images metrics)
    sum_iou = 0.0
    sum_jcc = 0.0
    count = 0

    # Accumulators (IoU@0.5 detection metrics)
    det_tp = det_fp = det_fn = 0
    det_iou_sum = 0.0
    det_match_count = 0
    det_total = 0

    # Accumulators for AP/mAP@IoU-threshold
    ap_scores = []
    ap_tp_flags = []

    pbar = tqdm(loader, desc="[Test]", unit="batch")
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        gt_corners = batch["keypoints"].cpu().numpy()  # (B,4,2)

        logits, affines = model(images)
        probs = F.softmax(logits, dim=1)

        # Decode top-k candidate cells instead of a single argmax cell
        corners_topk, scores_topk, cell_ij_topk = decode_affine_to_corners(
            affines,
            probs,
            stride=args.stride,
            plate_ch=args.plate_ch,
            clamp_scale=True,
            topk=args.topk,
        )  # corners_topk: (B,K,4,2), scores_topk: (B,K)

        # Select one candidate per image for final evaluation
        pred_np, pred_scores = select_best_candidate_per_image(
            corners_topk=corners_topk,
            scores_topk=scores_topk,
            gt_corners=gt_corners,
            det_thresh=args.det_thresh,
            use_oracle_iou=args.oracle_topk,   # DEBUG ONLY if enabled
        )

        # ---- all-images metrics ----
        for cp, cg in zip(pred_np, gt_corners):
            sum_iou += iou_polygon_cv2(cp, cg)
            sum_jcc += jaccard_centroid_coefficient_cv2(cp, cg)
            count += 1

        # ---- AP/mAP@IoU-threshold bookkeeping ----
        for cp, cg, sc in zip(pred_np, gt_corners, pred_scores):
            iou_val = iou_polygon_cv2(cp, cg)
            ap_scores.append(float(sc))
            ap_tp_flags.append(1 if iou_val >= args.iou_thresh else 0)

        # ---- IoU@0.5 detection metrics ----
        det = eval_iou50_detection(
            pred_np,
            gt_corners,
            pred_scores=pred_scores,
            det_thresh=args.det_thresh,
            iou_thresh=args.iou_thresh,
        )
        det_tp += det["tp"]
        det_fp += det["fp"]
        det_fn += det["fn"]
        det_iou_sum += det["mean_iou_matched"] * det["matched_count"]
        det_match_count += det["matched_count"]
        det_total += det["count"]

        # live view
        mean_iou_all_so_far = sum_iou / max(1, count)
        match_rate_so_far = det_tp / max(1, det_total)
        pbar.set_postfix(iou=f"{mean_iou_all_so_far:.4f}", match=f"{match_rate_so_far:.4f}")

    # Final metrics
    mean_iou_all = sum_iou / max(1, count)
    mean_jcc_all = sum_jcc / max(1, count)

    det_precision = det_tp / (det_tp + det_fp + 1e-8)
    det_recall    = det_tp / (det_tp + det_fn + 1e-8)
    det_f1        = 2 * det_precision * det_recall / (det_precision + det_recall + 1e-8)
    mean_iou_matched = det_iou_sum / max(1, det_match_count)
    match_rate = det_tp / max(1, det_total)
    map50 = average_precision_from_pr(ap_scores, ap_tp_flags, det_total)

    # Print summary (single block)
    print("\n==== TEST RESULTS (paper-aligned) ====")
    print(f"ckpt: {args.ckpt}")
    print(f"dataset: {args.dataset}")
    print(f"images: {args.images}")
    if args.dataset == "json":
        print(f"ann_dir: {args.ann_dir}")
    print(f"dim: {args.dim}  stride: {args.stride}  plate_ch: {args.plate_ch}")
    print(f"det_thresh: {args.det_thresh}  iou_thresh: {args.iou_thresh}")
    print("-------------------------------------")
    print(f"Mean IoU (all images):        {mean_iou_all:.4f}")
    print(f"Mean JCC (all images):        {mean_jcc_all:.4f}")
    print("-------------------------------------")
    print(f"Precision@IoU{args.iou_thresh:.2f}:       {det_precision:.4f}")
    print(f"Recall@IoU{args.iou_thresh:.2f}:          {det_recall:.4f}")
    print(f"F1@IoU{args.iou_thresh:.2f}:              {det_f1:.4f}")
    print(f"mAP@0.50:                     {map50:.4f}")
    print(f"Mean IoU (matched-only):      {mean_iou_matched:.4f}")
    print(f"Match rate (TP / images):     {match_rate:.4f}")
    print("-------------------------------------")
    print(f"TP={det_tp}  FP={det_fp}  FN={det_fn}  total={det_total}")
    print("=====================================\n")

    # Optional JSON dump
    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        out = {
            "ckpt": args.ckpt,
            "dataset": args.dataset,
            "images": args.images,
            "ann_dir": args.ann_dir,
            "dim": args.dim,
            "stride": args.stride,
            "plate_ch": args.plate_ch,
            "det_thresh": args.det_thresh,
            "iou_thresh": args.iou_thresh,
            "mean_iou_all": float(mean_iou_all),
            "mean_jcc_all": float(mean_jcc_all),
            "precision_iou": float(det_precision),
            "recall_iou": float(det_recall),
            "f1_iou": float(det_f1),
            "map50": float(map50),
            "mean_iou_matched": float(mean_iou_matched),
            "match_rate": float(match_rate),
            "tp": int(det_tp),
            "fp": int(det_fp),
            "fn": int(det_fn),
            "total": int(det_total),
        }
        import json
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"[OK] wrote: {args.save_json}")


def main():
    parser = argparse.ArgumentParser("WPOD-Net test evaluation (paper-aligned)")

    # Dataset / paths (mirrors train_unified_last.py)
    parser.add_argument('--images', default=r"D:\THESIS\Dr.Zimmer\code\Nofair_wpod_pytorch\Dataset\thi-dataset\filter\Snow\snow_06_and_08_test")
    parser.add_argument('--ann_dir', default=r"D:\THESIS\Dr.Zimmer\code\Nofair_wpod_pytorch\Dataset\thi-dataset\filter\Snow\snow_06_and_08_test_annotations")
#    parser.add_argument('--images', default=r"D:\THESIS\Dr.Zimmer\code\Nofair_wpod_pytorch\Dataset\CCPD\ccpd_weather")
#    parser.add_argument('--ann_dir', default=r"D:\THESIS\Dr.Zimmer\code\Nofair_wpod_pytorch\Dataset\ccpd_annotations_weather")
    parser.add_argument('--dataset', choices=['json', 'txt'], default='json', help='Which dataset loader to use')
    parser.add_argument('--limit', type=int, default=0, help='If >0, evaluate only first N images (debug)')

    # Model / checkpoint
    parser.add_argument('--ckpt', default=r"D:\THESIS\Dr.Zimmer\code\Nofair_wpod_pytorch\nofair_iwpod\checkpoints_refactored\New_ckp_dim208_st16_new_thi_split_test_folder\ckp_thi\wpodnet_thi_scratch_FPN_st8_lr_0.0001_dim208_plateau.pth")
    parser.add_argument('--use-ema-shadow', action='store_true',
                        help="Apply EMA shadow weights from a FULL checkpoint (must contain 'ema_shadow'). "
                             "Do NOT use this for best_model checkpoints (they already saved EMA-applied weights).")

    # Core params (defaults follow config.py)
    parser.add_argument('--dim', type=int, default=DEFAULT_DIM, help='Input dimension (must match training)')
    parser.add_argument('--stride', type=int, default=DEFAULT_STRIDE, help='Stride (must match training)')
    parser.add_argument('--plate-ch', type=int, default=DEFAULT_PLATE_CH, help='Plate channel index in probs map')

    # Target building extras (kept for compatibility; does not affect decoding directly)
    parser.add_argument('--shrink-alpha', type=float, default=1.0, help='Only affects target building in dataset')
    parser.add_argument('--centroid-fallback', action='store_true')

    # Loader
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=8)

    # Decoding / evaluation choices
    parser.add_argument('--topk', type=int, default=10,
                        help='Number of top scoring cells to decode per image.')
    parser.add_argument('--oracle-topk', action='store_true',
                        help='DEBUG ONLY: choose top-k candidate with best IoU to GT.')

    # Paper-aligned detection thresholds
    parser.add_argument('--det-thresh', type=float, default=0.5,
                        help='Detection threshold on max plate probability (WPOD-style gating)')
    parser.add_argument('--iou-thresh', type=float, default=0.5,
                        help='IoU threshold for TP/FP/FN (0.5 is standard)')

    # Misc
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save-json', type=str, default=r"D:\THESIS\Dr.Zimmer\code\Nofair_wpod_pytorch\nofair_iwpod\eval_test\thi_day0102_results.json")

    args = parser.parse_args()
    run_test(args)


if __name__ == "__main__":
    main()
