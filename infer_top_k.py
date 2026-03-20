#!/usr/bin/env python3
"""
WPOD-NET inference aligned with the current top-k pipeline.

Aligned with:
- model_fpn_str8.WPODNet
- decoding_top_k.decode_affine_to_corners
- top-k candidate selection used in eval_test_top_k.py

Outputs under --out:
  annotated_images/   original image with selected quad / bbox overlay
  debug/              letterboxed ROI canvas with selected quad and top-k cell labels
  heatmaps/           upsampled plate-probability grid
  warped_images/      rectified plate crop
  *.json              per-image metadata including top-k candidates
  ocr_results/        optional OCR outputs
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    import requests
except Exception:
    requests = None
    import urllib.request

from model_fpn_str8 import WPODNet
from decoding_top_k import decode_affine_to_corners

try:
    from config import INPUT_DIM as DEFAULT_DIM
except Exception:
    DEFAULT_DIM = 208

try:
    from config import IMAGENET_MEAN, IMAGENET_STD
except Exception:
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_STRIDE = 8
DEFAULT_PLATE_CH = 0


# ============================== OCR ==============================

def run_qwen_ocr(np_img: np.ndarray) -> str:
    try:
        ok, buf = cv2.imencode(".jpg", np_img)
        if not ok:
            return ""
        img_b64 = base64.b64encode(buf).decode("utf-8")

        payload = {
            "model": "qwen2.5vl:3b",
            "prompt": "Read the license plate number from this image and return only the alphanumeric text.",
            "images": [img_b64],
            "stream": False,
        }

        if requests is not None:
            r = requests.post("http://localhost:11434/api/generate", json=payload, timeout=60)
            r.raise_for_status()
            data = r.json()
            return (data.get("response", "") or "").strip()

        data_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=data_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            resp_text = r.read().decode("utf-8", errors="ignore")
        data = json.loads(resp_text)
        return (data.get("response", "") or "").strip()
    except Exception as e:
        print(f"[WARN] OCR failed: {e}")
        return ""


# ============================== Utils ==============================

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def imread_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def letterbox_top_left(img: np.ndarray, dim: int) -> Tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    scale = dim / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_r = dim - nw
    pad_b = dim - nh
    canvas = cv2.copyMakeBorder(resized, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return canvas, scale, pad_r, pad_b


def overlay_heatmap_grid(plate_prob: np.ndarray, up: int) -> np.ndarray:
    arr = (np.clip(plate_prob, 0, 1) * 255).astype(np.uint8)
    return cv2.resize(arr, (arr.shape[1] * up, arr.shape[0] * up), interpolation=cv2.INTER_NEAREST)


def clamp_quad_to_image(quad_xy: np.ndarray, w: int, h: int) -> np.ndarray:
    q = np.asarray(quad_xy, dtype=np.float32).copy()
    q[:, 0] = np.clip(q[:, 0], 0, max(0, w - 1))
    q[:, 1] = np.clip(q[:, 1], 0, max(0, h - 1))
    return q


def draw_overlay(
    rgb: np.ndarray,
    quad_xy: np.ndarray,
    mode: str = "both",
    quad_color=(0, 255, 0),
    bbox_color=(255, 0, 0),
    point_color=(255, 255, 255),
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    out = rgb.copy()
    q = np.round(quad_xy).astype(int)
    xs, ys = q[:, 0], q[:, 1]
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    if mode in ("quad", "both"):
        for i in range(4):
            p1 = tuple(q[i])
            p2 = tuple(q[(i + 1) % 4])
            cv2.line(out, p1, p2, quad_color, 2, cv2.LINE_AA)
            cv2.circle(out, p1, 3, point_color, -1, cv2.LINE_AA)

    if mode in ("bbox", "both"):
        cv2.rectangle(out, (bbox[0], bbox[1]), (bbox[2], bbox[3]), bbox_color, 2, cv2.LINE_AA)

    return out, bbox


# ========================= YOLO (optional) =========================

def maybe_load_yolo(use_yolo: bool, weights: str, device: torch.device):
    if not use_yolo:
        return None
    try:
        from ultralytics import YOLO
        model = YOLO(weights)
        dev_str = "cuda" if device.type == "cuda" else "cpu"

        def run_yolo(img_rgb: np.ndarray, classes: List[int], imgsz: int):
            return model(img_rgb, classes=classes, imgsz=imgsz, device=dev_str)

        return run_yolo
    except Exception as e:
        print(f"[WARN] YOLO requested but could not be loaded ({e}). Continuing without YOLO.")
        return None


def adaptive_crop_with_yolo(
    img: np.ndarray,
    yolo_runner,
    yolo_classes: List[int],
    yolo_imgsz: int,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    if yolo_runner is None:
        return img, (0, 0)

    try:
        results = yolo_runner(img, yolo_classes, yolo_imgsz)
        best = None
        best_area = 0.0
        for r in results:
            boxes = getattr(r, "boxes", None)
            if boxes is None or boxes.data is None:
                continue
            for x1, y1, x2, y2, *_ in boxes.data.cpu().numpy():
                area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                if area > best_area:
                    best_area = area
                    best = (x1, y1, x2, y2)
        if best is None:
            return img, (0, 0)

        x1, y1, x2, y2 = best
        w, h = x2 - x1, y2 - y1
        pad_x, pad_y = 0.10 * w, 0.20 * h
        x1 = max(0, int(x1 - pad_x))
        y1 = max(0, int(y1 + 0.30 * h - pad_y))
        x2 = min(img.shape[1], int(x2 + pad_x))
        y2 = min(img.shape[0], int(y2 + pad_y))
        return img[y1:y2, x1:x2].copy(), (x1, y1)
    except Exception as e:
        print(f"[WARN] YOLO inference failed ({e}). Falling back to no-crop.")
        return img, (0, 0)


# ========================= Checkpoint loading =========================

def _apply_ema_shadow_(model: torch.nn.Module, ema_shadow) -> None:
    if ema_shadow is None:
        raise ValueError("Checkpoint has no ema_shadow.")
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) != len(ema_shadow):
        raise ValueError(f"ema_shadow length mismatch: {len(ema_shadow)} vs {len(params)}")
    with torch.no_grad():
        for p, s in zip(params, ema_shadow):
            p.copy_(s.to(device=p.device, dtype=p.dtype))



def load_model(weights: Path, device: torch.device, use_ema_shadow: bool) -> torch.nn.Module:
    model = WPODNet().to(device, memory_format=torch.channels_last)
    ckpt = torch.load(str(weights), map_location=device)

    state_dict = None
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif any(k.startswith("backbone.") or k.startswith("prob_layer.") or k.startswith("lateral_") for k in ckpt.keys()):
            state_dict = ckpt
    else:
        state_dict = ckpt

    if state_dict is None:
        raise ValueError(f"Unrecognized checkpoint format: {weights}")

    state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)

    if use_ema_shadow:
        if not isinstance(ckpt, dict) or "ema_shadow" not in ckpt:
            raise ValueError("--use-ema-shadow was set, but checkpoint has no 'ema_shadow'.")
        _apply_ema_shadow_(model, ckpt["ema_shadow"])

    model.eval()
    return model


# ========================= Top-k selection =========================

def select_best_candidate(
    corners_topk: torch.Tensor,
    scores_topk: torch.Tensor,
    cells_topk: torch.Tensor,
    det_thresh: float,
) -> Tuple[np.ndarray, float, Tuple[int, int], List[Dict[str, Any]], bool]:
    corners_np = corners_topk.detach().cpu().numpy()[0]   # (K,4,2)
    scores_np = scores_topk.detach().cpu().numpy()[0]     # (K,)
    cells_np = cells_topk.detach().cpu().numpy()[0]       # (K,2)

    valid_idx = np.where(scores_np >= det_thresh)[0]
    detected = len(valid_idx) > 0

    if detected:
        best_local = int(np.argmax(scores_np[valid_idx]))
        best_idx = int(valid_idx[best_local])
        selected_score = float(scores_np[best_idx])
    else:
        best_idx = int(np.argmax(scores_np))
        selected_score = 0.0

    selected_quad = corners_np[best_idx].astype(np.float32)
    selected_cell = tuple(int(x) for x in cells_np[best_idx].tolist())

    candidates = []
    for k in range(corners_np.shape[0]):
        candidates.append({
            "rank": int(k + 1),
            "score": float(scores_np[k]),
            "cell_ij": [int(cells_np[k, 0]), int(cells_np[k, 1])],
            "corners_canvas": np.round(corners_np[k], 2).tolist(),
            "passes_det_thresh": bool(scores_np[k] >= det_thresh),
        })

    return selected_quad, selected_score, selected_cell, candidates, detected


# ============================== Core ===============================

def run_on_image(
    img_path: Path,
    model: torch.nn.Module,
    device: torch.device,
    out_root: Path,
    dim: int,
    stride: int,
    plate_ch: int,
    topk: int,
    det_thresh: float,
    save_heatmap: bool,
    save_rectified: bool,
    overlay: str,
    yolo_runner,
    yolo_classes: List[int],
    yolo_imgsz: int,
    enable_ocr: bool,
) -> Dict[str, Any]:
    ann_dir_out = out_root / "annotated_images"
    debug_dir_out = out_root / "debug"
    heat_dir_out = out_root / "heatmaps"
    warp_dir_out = out_root / "warped_images"
    for d in (ann_dir_out, debug_dir_out, heat_dir_out, warp_dir_out):
        ensure_dir(d)

    rgb_orig = imread_rgb(img_path)
    roi_rgb, (x_off, y_off) = adaptive_crop_with_yolo(rgb_orig, yolo_runner, yolo_classes, yolo_imgsz)
    canvas, scale, _, _ = letterbox_top_left(roi_rgb, dim)

    x = canvas.astype(np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, dtype=np.float32)[None, None, :]) / np.array(IMAGENET_STD, dtype=np.float32)[None, None, :]
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device, non_blocking=True).float()
    x = x.contiguous(memory_format=torch.channels_last)

    with torch.no_grad():
        logits, affines = model(x)
        probs = F.softmax(logits, dim=1)

    plate_prob = probs[0, plate_ch].detach().cpu().numpy()
    Hf, Wf = plate_prob.shape

    corners_topk, scores_topk, cells_topk = decode_affine_to_corners(
        affines,
        probs,
        stride=stride,
        plate_ch=plate_ch,
        clamp_scale=True,
        topk=topk,
    )

    corners_canvas, selected_score, selected_cell, candidates, detected = select_best_candidate(
        corners_topk=corners_topk,
        scores_topk=scores_topk,
        cells_topk=cells_topk,
        det_thresh=det_thresh,
    )

    base = img_path.stem

    dbg = canvas.copy().astype(np.uint8)
    q_dbg = np.round(corners_canvas).astype(int)
    for i in range(4):
        p1 = tuple(q_dbg[i])
        p2 = tuple(q_dbg[(i + 1) % 4])
        cv2.line(dbg, p1, p2, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(dbg, p1, 4, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(dbg, str(i + 1), (p1[0] + 5, p1[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)

    for rank, cand in enumerate(candidates[: min(5, len(candidates))], start=1):
        ci, cj = cand["cell_ij"]
        px = int(round((cj + 0.5) * stride))
        py = int(round((ci + 0.5) * stride))
        cv2.circle(dbg, (px, py), 3, (255, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(dbg, f"k{rank}:{cand['score']:.2f}", (px + 4, py + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1, cv2.LINE_AA)

    cv2.imwrite(str(debug_dir_out / f"{base}_debug.png"), cv2.cvtColor(dbg, cv2.COLOR_RGB2BGR))

    if save_heatmap:
        heat_img = overlay_heatmap_grid(plate_prob, up=stride)
        cv2.imwrite(str(heat_dir_out / f"{base}_heatmap.png"), heat_img)

    corners_roi = corners_canvas / max(scale, 1e-8)
    corners_orig = corners_roi + np.array([x_off, y_off], dtype=np.float32)
    corners_orig = clamp_quad_to_image(corners_orig, rgb_orig.shape[1], rgb_orig.shape[0])

    ann_img, bbox = draw_overlay(rgb_orig, corners_orig, mode=overlay)
    cv2.imwrite(str(ann_dir_out / f"{base}_annotated.jpg"), cv2.cvtColor(ann_img, cv2.COLOR_RGB2BGR))

    ocr_text = ""
    rectified_path = None
    if save_rectified:
        W, H = 220, 70
        src = corners_orig.astype(np.float32)
        dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        rect_bgr = cv2.warpPerspective(cv2.cvtColor(rgb_orig, cv2.COLOR_RGB2BGR), M, (W, H))
        rectified_path = warp_dir_out / f"{base}_rectified.jpg"
        cv2.imwrite(str(rectified_path), rect_bgr)

        if enable_ocr:
            try:
                ocr_text = run_qwen_ocr(rect_bgr)
                print(f"[OCR] {base}: {ocr_text}")

                annotated = rect_bgr.copy()
                cv2.putText(annotated, ocr_text, (5, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.imwrite(str(warp_dir_out / f"{base}_ocr.jpg"), annotated)

                ocr_dir = out_root / "ocr_results" / "plates"
                ensure_dir(ocr_dir)
                ocr_crop_path = ocr_dir / f"{base}_lp.jpg"
                cv2.imwrite(str(ocr_crop_path), rect_bgr)

                csv_path = out_root / "ocr_results" / "ocr_summary.csv"
                new_file = not csv_path.exists()
                ensure_dir(csv_path.parent)
                with open(csv_path, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    if new_file:
                        writer.writerow(["cropped_LP_path", "recognized_text"])
                    writer.writerow([str(ocr_crop_path), ocr_text])
            except Exception as e:
                print(f"[WARN] OCR post-processing failed for {base}: {e}")

    dets_json = {
        "image": str(img_path),
        "dim": int(dim),
        "stride": int(stride),
        "plate_ch": int(plate_ch),
        "topk": int(topk),
        "det_thresh": float(det_thresh),
        "used_yolo": bool(yolo_runner is not None),
        "roi_offset": [int(x_off), int(y_off)],
        "roi_shape": [int(roi_rgb.shape[0]), int(roi_rgb.shape[1])],
        "canvas_shape": [int(canvas.shape[0]), int(canvas.shape[1])],
        "feature_map_shape": [int(Hf), int(Wf)],
        "selected_score": float(selected_score),
        "selected_cell_ij": [int(selected_cell[0]), int(selected_cell[1])],
        "detected": bool(detected),
        "corners_canvas": np.round(corners_canvas, 2).tolist(),
        "corners_orig": np.round(corners_orig, 2).tolist(),
        "bbox_orig": [int(x) for x in bbox],
        "overlay": overlay,
        "rectified_path": str(rectified_path) if rectified_path is not None else None,
        "ocr_text": ocr_text,
        "topk_candidates": candidates,
    }
    with open(out_root / f"{base}_dets.json", "w", encoding="utf-8") as f:
        json.dump(dets_json, f, indent=2)

    return {
        "image": str(img_path),
        "score": float(selected_score),
        "detected": bool(detected),
        "cell": selected_cell,
    }


# ============================== CLI ===============================

def collect_images(p: Path) -> List[Path]:
    if p.is_file():
        return [p]
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff", "*.webp")
    files = sorted([f for ext in exts for f in p.rglob(ext)])
    if not files:
        raise FileNotFoundError(f"No images found under {p}")
    return files



def parse_args():
    p = argparse.ArgumentParser("WPOD inference aligned with top-k FPN stride-8 pipeline")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("nofair_iwpod/results_refactored"))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--dim", type=int, default=DEFAULT_DIM)
    p.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    p.add_argument("--plate-ch", type=int, default=DEFAULT_PLATE_CH)
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--det-thresh", type=float, default=0.5)
    p.add_argument("--save-heatmap", action="store_true")
    p.add_argument("--save-rectified", action="store_true")
    p.add_argument("--overlay", choices=["quad", "bbox", "both"], default="both")
    p.add_argument("--use-ema-shadow", action="store_true")
    p.add_argument("--enable-ocr", action="store_true")
    p.add_argument("--use-yolo", action="store_true")
    p.add_argument("--yolo-weights", type=str, default="yolov8m.pt")
    p.add_argument("--yolo-classes", type=str, default="2")
    p.add_argument("--yolo-imgsz", type=int, default=640)
    return p.parse_args()



def main():
    args = parse_args()
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    ensure_dir(args.out)
    model = load_model(args.weights, device, use_ema_shadow=args.use_ema_shadow)
    imgs = collect_images(args.images)
    print(f"[INFO] Loaded {len(imgs)} image(s)")
    print(
        f"[INFO] dim={args.dim} stride={args.stride} plate_ch={args.plate_ch} "
        f"topk={args.topk} det_thresh={args.det_thresh}"
    )

    try:
        yolo_classes = [int(c.strip()) for c in args.yolo_classes.split(",") if c.strip()]
    except Exception:
        yolo_classes = [2]

    yolo_runner = maybe_load_yolo(args.use_yolo, args.yolo_weights, device)
    if args.use_yolo and yolo_runner is None:
        print("[WARN] Proceeding without YOLO.")

    for i, ip in enumerate(imgs, start=1):
        print(f"[RUN] ({i}/{len(imgs)}) {ip}")
        out = run_on_image(
            img_path=ip,
            model=model,
            device=device,
            out_root=args.out,
            dim=args.dim,
            stride=args.stride,
            plate_ch=args.plate_ch,
            topk=args.topk,
            det_thresh=args.det_thresh,
            save_heatmap=args.save_heatmap,
            save_rectified=args.save_rectified,
            overlay=args.overlay,
            yolo_runner=yolo_runner,
            yolo_classes=yolo_classes,
            yolo_imgsz=args.yolo_imgsz,
            enable_ocr=args.enable_ocr,
        )
        print(f"       score={out['score']:.4f} detected={out['detected']} cell_ij={out['cell']}")

    print(f"[DONE] Saved outputs under: {args.out}")


if __name__ == "__main__":
    main()
