#!/usr/bin/env python3
"""
WPOD-NET — Inference (optional YOLOv8 ROI, green corner dots + red bbox, heatmap, rectified plate)

Outputs under --out:
  annotated_images/  -> original image with GREEN corner dots (no lines) + RED bbox
  debug/             -> letterboxed canvas with numbered corner dots
  heatmaps/          -> upsampled plate-prob map (if --save-heatmap)
  warped_images/     -> rectified plate crop (if --save-rectified)
"""

from __future__ import annotations
import argparse, json
import base64
import csv
try:
    import requests
except Exception:
    # requests not available — set to None and fall back to urllib in OCR function
    requests = None
    import urllib.request
    import urllib.error
    import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch

from model import WPODNet
from config import INPUT_DIM, STRIDE, IMAGENET_MEAN, IMAGENET_STD
from decoding import decode_affine_to_corners, BASE_GRID  # decoder + base grid


# def run_qwen_ocr(np_img: np.ndarray) -> str:
#     """
#     Sends a license plate image (NumPy array) to the local Qwen2.5-VL model and returns recognized text.
#     Handles Ollama's streamed JSON output correctly; falls back to urllib if `requests` is not installed.
#     """
#     try:
#         # Encode image to base64
#         _, buf = cv2.imencode(".jpg", np_img)
#         img_b64 = base64.b64encode(buf).decode("utf-8")

#         payload = {
#             "model": "qwen2.5vl:3b",
#             "prompt": "Read the license plate number from this image and return only the alphanumeric text.",
#             "images": [img_b64]
#         }

#         full_text = ""
#         if requests is not None:
#             # Stream response via requests
#             with requests.post("http://localhost:11434/api/generate", json=payload, stream=True, timeout=60) as r:
#                 r.raise_for_status()
#                 for line in r.iter_lines():
#                     if not line:
#                         continue
#                     try:
#                         data = json.loads(line.decode("utf-8"))
#                         if "response" in data:
#                             full_text += data["response"]
#                         if data.get("done", False):
#                             break
#                     except json.JSONDecodeError:
#                         continue
#         else:
#             # Fallback to urllib (reads full response and handles per-line JSON if stream-like)
#             data_bytes = json.dumps(payload).encode("utf-8")
#             req = urllib.request.Request(
#                 "http://localhost:11434/api/generate",
#                 data=data_bytes,
#                 headers={"Content-Type": "application/json"},
#                 method="POST"
#             )
#             with urllib.request.urlopen(req, timeout=60) as r:
#                 resp_text = r.read().decode("utf-8", errors="ignore")
#                 for line in resp_text.splitlines():
#                     if not line:
#                         continue
#                     try:
#                         data = json.loads(line)
#                         if "response" in data:
#                             full_text += data["response"]
#                         if data.get("done", False):
#                             break
#                     except json.JSONDecodeError:
#                         continue

#         return full_text.strip()

#     except Exception as e:
#         print(f"[WARN] OCR failed: {e}")
#         return ""

def run_qwen_ocr(np_img: np.ndarray) -> str:
    """
    Sends a license plate image (NumPy array) to the local Qwen2.5-VL model and returns recognized text.
    Optimized: uses a single non-streaming JSON response instead of per-line streaming.
    """
    try:
        # Encode image to base64
        _, buf = cv2.imencode(".jpg", np_img)
        img_b64 = base64.b64encode(buf).decode("utf-8")

        payload = {
            "model": "qwen2.5vl:3b",
            "prompt": "Read the license plate number from this image and return only the alphanumeric text.",
            "images": [img_b64],
            "stream": False,  # IMPORTANT: request a single JSON response
        }

        full_text = ""

        if requests is not None:
            # Single non-streaming response via requests
            r = requests.post(
                "http://localhost:11434/api/generate",
                json=payload,
                timeout=60
            )
            r.raise_for_status()
            data = r.json()
            full_text = data.get("response", "") or ""
        else:
            # Fallback to urllib (non-streaming)
            data_bytes = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                "http://localhost:11434/api/generate",
                data=data_bytes,
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                resp_text = r.read().decode("utf-8", errors="ignore")
                try:
                    data = json.loads(resp_text)
                    full_text = data.get("response", "") or ""
                except json.JSONDecodeError:
                    full_text = ""

        return full_text.strip()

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
    """
    Scale so max(h,w) -> dim (keep aspect), then pad on RIGHT/BOTTOM to reach dim x dim.
    Returns: (canvas_rgb, scale, pad_right, pad_bottom)
    """
    h, w = img.shape[:2]
    scale = dim / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_r = dim - nw
    pad_b = dim - nh
    canvas = cv2.copyMakeBorder(resized, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return canvas, scale, pad_r, pad_b

def overlay_heatmap_grid(plate_prob: np.ndarray, up: int = 16) -> np.ndarray:
    arr = (np.clip(plate_prob, 0, 1) * 255).astype(np.uint8)
    return cv2.resize(arr, (arr.shape[1] * up, arr.shape[0] * up), interpolation=cv2.INTER_NEAREST)

def draw_dots_and_bbox_on_image(
    rgb: np.ndarray,
    quad_xy: np.ndarray,
    draw_dots: bool = True,
    draw_bbox: bool = True,
    dot_color=(0, 255, 0),       # green
    bbox_color=(255, 0, 0),      # red
    dot_radius: int = 5,
    dot_thickness: int = -1      # filled
) -> Tuple[np.ndarray, Tuple[int,int,int,int]]:
    """
    Draw only GREEN dots at the 4 corners (no connecting lines), and a RED bbox tightly around them.
    Returns the drawn image and the bbox (x1,y1,x2,y2).
    """
    out = rgb.copy()
    q = quad_xy.astype(int)
    xs, ys = q[:, 0], q[:, 1]
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    if draw_dots:
        for (x, y) in q:
            cv2.circle(out, (int(x), int(y)), dot_radius, dot_color, dot_thickness, cv2.LINE_AA)

    if draw_bbox:
        cv2.rectangle(out, (bbox[0], bbox[1]), (bbox[2], bbox[3]), bbox_color, 2, cv2.LINE_AA)

    return out, bbox


# ========================= YOLO (optional) =========================

def maybe_load_yolo(use_yolo: bool, weights: str, device: torch.device):
    """
    Conditionally load YOLOv8 model. Returns a callable (img -> detections) or None.
    If loading fails, returns None (falls back to no-crop).
    """
    if not use_yolo:
        return None
    try:
        from ultralytics import YOLO
        model = YOLO(weights)
        dev_str = "cuda" if (device.type == "cuda") else "cpu"
        def run_yolo(img_rgb: np.ndarray, classes: List[int], imgsz: int):
            return model(img_rgb, classes=classes, imgsz=imgsz, device=dev_str)
        return run_yolo
    except Exception as e:
        print(f"[WARN] YOLO requested but could not be loaded ({e}). Continuing without YOLO.")
        return None

def adaptive_crop_with_yolo(
    img: np.ndarray,
    yolo_runner,                 # callable or None
    yolo_classes: List[int],
    yolo_imgsz: int
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    If yolo_runner is provided: pick the largest vehicle box, crop with padding (biased downwards).
    Otherwise: return original image (no offset).
    Returns (cropped_img_rgb, (x_offset, y_offset)).
    """
    if yolo_runner is None:
        return img, (0, 0)

    try:
        results = yolo_runner(img, yolo_classes, yolo_imgsz)
        best, best_area = None, 0.0
        for r in results:
            boxes = getattr(r, "boxes", None)
            if boxes is None or boxes.data is None:
                continue
            for x1, y1, x2, y2, _, _ in boxes.data.cpu().numpy():
                area = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))
                if area > best_area:
                    best_area, best = area, (x1, y1, x2, y2)
        if best is None:
            return img, (0, 0)
        x1, y1, x2, y2 = best
        w, h = x2 - x1, y2 - y1
        pad_x, pad_y = 0.10 * w, 0.20 * h
        x1 = max(0, int(x1 - pad_x))
        y1 = max(0, int(y1 + 0.30 * h - pad_y))  # bias downwards
        x2 = min(img.shape[1], int(x2 + pad_x))
        y2 = min(img.shape[0], int(y2 + pad_y))
        return img[y1:y2, x1:x2].copy(), (x1, y1)
    except Exception as e:
        print(f"[WARN] YOLO inference failed ({e}). Falling back to no-crop.")
        return img, (0, 0)


# ========================= Decode helpers ==========================

def _cell_center(i: int, j: int, stride: int = STRIDE) -> Tuple[float, float]:
    return (j + 0.5) * stride, (i + 0.5) * stride

def decode_at_cell(affines: torch.Tensor, i: int, j: int, stride: int = STRIDE) -> np.ndarray:
    """
    Decode corners at a specific (i,j) cell using the same affine basis (BASE_GRID).
    Returns (4,2) in canvas pixels.
    """
    base = BASE_GRID.to(affines.device).type_as(affines).view(4, 3)
    ap = affines[0, :, i, j]  # (6,)
    ax, bx, cx, ay, by, cy = ap.unbind(0)
    ax = ax.clamp(min=0.0); ay = ay.clamp(min=0.0)
    row_x = torch.stack([ax, bx, cx])
    row_y = torch.stack([ay, by, cy])
    dx = base @ row_x
    dy = base @ row_y
    cx_img, cy_img = _cell_center(i, j, stride)
    pts = torch.stack([
        torch.tensor(cx_img, device=affines.device) + dx * stride,
        torch.tensor(cy_img, device=affines.device) + dy * stride,
    ], dim=1)
    return pts.detach().cpu().numpy()


# ============================== Core ===============================

def run_on_image(
    img_path: Path,
    model: torch.nn.Module,
    device: torch.device,
    out_root: Path,
    save_heatmap: bool,
    save_rectified: bool,
    pick: str,
    overlay: str,
    # YOLO options
    yolo_runner,
    yolo_classes: List[int],
    yolo_imgsz: int,
    enable_ocr: bool,
) -> Dict[str, Any]:

    ann_dir_out  = out_root / "annotated_images"
    debug_dir_out = out_root / "debug"
    heat_dir_out = out_root / "heatmaps"
    warp_dir_out = out_root / "warped_images"
    for d in (ann_dir_out, debug_dir_out, heat_dir_out, warp_dir_out):
        ensure_dir(d)

    # Read original
    rgb_orig = imread_rgb(img_path)  # HxWx3

    # Optional: ROI via YOLO
    roi_rgb, (x_off, y_off) = adaptive_crop_with_yolo(
        rgb_orig, yolo_runner, yolo_classes, yolo_imgsz
    )

    # Letterbox ROI to INPUT_DIM (top-left anchor)
    canvas, scale, _, _ = letterbox_top_left(roi_rgb, INPUT_DIM)

    # Normalize like training
    x = canvas.astype(np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, dtype=np.float32)[None, None, :]) / \
        np.array(IMAGENET_STD,  dtype=np.float32)[None, None, :]
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device).float()

    # Forward
    model.eval()
    with torch.no_grad():
        logits, affines = model(x)                         # logits: [B,2,Hf,Wf], affines: [B,6,Hf,Wf]
        probs = torch.softmax(logits, dim=1)

    plate_prob = probs[0, 0].detach().cpu().numpy()        # (Hf,Wf)

    # Select decode strategy: argmax (default) or decoder rule
    if pick == "argmax":
        ai, aj = np.unravel_index(int(np.argmax(plate_prob)), plate_prob.shape)
        corners_canvas = decode_at_cell(affines, int(ai), int(aj), STRIDE)
    else:
        corners_canvas = decode_affine_to_corners(
            affines, probs, STRIDE, plate_ch=0
        )[0].detach().cpu().numpy()

    base = img_path.stem

    # Debug (CANVAS) — numbered corner dots (blue)
    dbg = canvas.copy().astype(np.uint8)
    for idx, (xk, yk) in enumerate(corners_canvas.astype(int), start=1):
        cv2.circle(dbg, (xk, yk), 5, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(dbg, str(idx), (xk + 6, yk - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(debug_dir_out / f"{base}_debug.png"), cv2.cvtColor(dbg, cv2.COLOR_RGB2BGR))

    # Heatmap (optional)
    if save_heatmap:
        heat_img = overlay_heatmap_grid(plate_prob, up=16)
        cv2.imwrite(str(heat_dir_out / f"{base}_heatmap.png"), heat_img)

    # Map corners back to ORIGINAL image coords
    # (letterbox anchored top-left → undo by dividing by scale; then add ROI offsets)
    corners_roi = corners_canvas / max(scale, 1e-8)
    corners_orig = corners_roi + np.array([x_off, y_off], dtype=np.float32)

    # Annotated (ORIGINAL) — GREEN corner dots + RED bbox (no lines)
    draw_dots = overlay in ("dots", "both")
    draw_bbox = overlay in ("bbox", "both")
    ann_img, bbox = draw_dots_and_bbox_on_image(
        rgb_orig, corners_orig,
        draw_dots=draw_dots, draw_bbox=draw_bbox,
        dot_color=(0,255,0), bbox_color=(255,0,0),
        dot_radius=6, dot_thickness=-1
    )
    cv2.imwrite(str(ann_dir_out / f"{base}_annotated.jpg"), cv2.cvtColor(ann_img, cv2.COLOR_RGB2BGR))

    # Rectified plate (optional)
    if save_rectified:
        W, H = 220, 70  # adjust to your plate aspect
        src = corners_orig.astype(np.float32)
        dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        rect_bgr = cv2.warpPerspective(cv2.cvtColor(rgb_orig, cv2.COLOR_RGB2BGR), M, (W, H))
        out_rect = (out_root / "warped_images" / f"{base}_rectified.jpg")
        cv2.imwrite(str(out_rect), rect_bgr)

        # ==================== OCR Integration (Qwen2.5-VL) ====================
        # Purpose:
        #   - Apply OCR on the newly rectified (unwarped) license plate using the Qwen2.5-VL model.
        #   - Annotate recognized text on the same image for easy visual validation.
        #   - Save text results into a CSV file for further evaluation.
        
        if enable_ocr:
            try:
                # Run OCR on the rectified LP
                ocr_text = run_qwen_ocr(rect_bgr)
                print(f"[OCR] {base}: {ocr_text}")

                # Draw recognized text directly on the rectified LP image
                annotated = rect_bgr.copy()
                cv2.putText(
                    annotated, ocr_text, (5, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA
                )
                out_annotated = out_root / "warped_images" / f"{base}_ocr.jpg"
                cv2.imwrite(str(out_annotated), annotated)

                # ==================== CSV Logging (path + recognized text) ====================
                # Purpose:
                #   - Save each cropped LP as a standalone image for easy visual comparison.
                #   - Log its file path and recognized text to a CSV file.

                ocr_dir = out_root / "ocr_results" / "plates"
                ocr_dir.mkdir(parents=True, exist_ok=True)

                # Save the cropped LP (before text overlay) for record
                ocr_crop_path = ocr_dir / f"{base}_lp.jpg"
                cv2.imwrite(str(ocr_crop_path), rect_bgr)

                # Write to CSV
                csv_path = out_root / "ocr_results" / "ocr_summary.csv"
                new_file = not csv_path.exists()
                with open(csv_path, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    if new_file:
                        writer.writerow(['cropped_LP_path', 'recognized_text'])
                    writer.writerow([str(ocr_crop_path), ocr_text])

            except Exception as e:
                print(f"[WARN] OCR post-processing failed for {base}: {e}")
        


    # Optional JSON dump (always helpful for debugging)
    dets_json = {
        "image": str(img_path),
        "corners_canvas": corners_canvas.round(2).tolist(),
        "corners_orig": corners_orig.round(2).tolist(),
        "bbox_orig": [int(x) for x in bbox],
        "overlay": overlay,
        "used_yolo": yolo_runner is not None,
        "roi_offset": [int(x_off), int(y_off)],
    }
    with open(out_root / f"{base}_dets.json", "w", encoding="utf-8") as f:
        json.dump(dets_json, f, indent=2)

    return {"image": str(img_path)}


# ============================== CLI ===============================

def load_model(weights: Path, device: torch.device) -> torch.nn.Module:
    net = WPODNet().to(device).float()
    ckpt = torch.load(str(weights), map_location="cpu")
    if isinstance(ckpt, dict):
        sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    else:
        sd = ckpt
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    net.load_state_dict(sd, strict=False)
    net.eval()
    return net

def collect_images(p: Path) -> List[Path]:
    if p.is_file():
        return [p]
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff", "*.webp")
    files = sorted([f for ext in exts for f in p.rglob(ext)])
    if not files:
        raise FileNotFoundError(f"No images found under {p}")
    return files

def parse_args():
    p = argparse.ArgumentParser("WPOD Inference → green corner dots + red bbox (optional YOLO)")
    p.add_argument("--weights", type=Path, required=False,
    default="nofair_iwpod/checkpoints_refactored/wpodnet_thi_tunned_by_ccpd_all_tunnd_by_base_not_frozen_shrink0.3_pars0.9_wclss=0.5_30epo_st16_lr_0.0001_dim416_plateau_ema.pth")
    p.add_argument("--images", type=Path, required=False, default=Path(r"D:\THESIS\Dr.Zimmer\code\Nofair_wpod_pytorch\Dataset\CCPD\ccpd_mix"))
    p.add_argument("--out", type=Path, default=Path("nofair_iwpod/results_refactored"))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--save-heatmap", action="store_true")
    p.add_argument("--save-rectified", action="store_true")
    # Overlay choice: 'dots' (green dots only), 'bbox' (red bbox only), 'both' (default)
    p.add_argument("--overlay", choices=["dots", "bbox", "both"], default="dots")
    p.add_argument("--pick", choices=["argmax", "decoder"], default="argmax",
                   help="Cell selection: argmax over plate prob, or decoder's internal rule.")
    # OCR option
    p.add_argument("--enable-ocr", action="store_true", help="Enable OCR using Qwen2.5-VL. Off by default.")

    # YOLO options (optional)
    p.add_argument("--use-yolo", action="store_true", help="Enable YOLOv8 vehicle ROI cropping.")
    p.add_argument("--yolo-weights", type=str, default="yolov8m.pt",
                   help="YOLOv8 weights path/name (only used if --use-yolo).")
    p.add_argument("--yolo-classes", type=str, default="2",
                   help="COCO class IDs comma-separated (default: 2=car). Example: '2,3,5,7' for car,bus,train,truck.")
    p.add_argument("--yolo-imgsz", type=int, default=640, help="YOLO inference size (default: 640).")
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    ensure_dir(args.out)
    model = load_model(args.weights, device)
    imgs = collect_images(args.images)
    print(f"[INFO] Loaded {len(imgs)} image(s)")

    # Parse YOLO classes
    try:
        yolo_classes = [int(c.strip()) for c in args.yolo_classes.split(",") if c.strip() != ""]
    except Exception:
        yolo_classes = [2]

    # Optional YOLO runner
    yolo_runner = maybe_load_yolo(args.use_yolo, args.yolo_weights, device)
    if args.use_yolo and yolo_runner is None:
        print("[WARN] Proceeding without YOLO (fallback).")

    for i, ip in enumerate(imgs):
        print(f"[RUN] ({i+1}/{len(imgs)}) {ip}")
        run_on_image(
            img_path=ip,
            model=model,
            device=device,
            out_root=args.out,
            save_heatmap=args.save_heatmap,
            save_rectified=args.save_rectified,
            pick=args.pick,
            overlay=args.overlay,
            yolo_runner=yolo_runner,
            yolo_classes=yolo_classes,
            yolo_imgsz=args.yolo_imgsz,
            enable_ocr=args.enable_ocr
        )
    print(f"[DONE] Saved outputs under: {args.out}")

if __name__ == "__main__":
    main()




# #!/usr/bin/env python3
# """
# WPOD-NET — Inference (consistent + float32-safe + selectable decode cell)
# -------------------------------------------------------------------------

# Features
# - Preprocess matches training: LongestMaxSize to INPUT_DIM + PadIfNeeded(position='top_left')
# - ImageNet normalization (mean/std) in float32 to avoid dtype promotion
# - Exact decoder: decoding.decode_affine_to_corners()
# - Choose decode cell:
#     --pick argmax  -> decode at highest-prob cell (default for inference)
#     --pick gt      -> decode at GT cell (requires --ann-dir with per-image JSON)
#     --pick decoder -> defer to your decoder’s internal selection rule
# - Saves: canvas RGB, heatmap overlay, quad overlay, rectified crop (optional), and per-image JSON

# Examples
# --------

#   WPOD-NET — Inference (inspector-consistent) + results_refactored outputs
# Saves to:
#   annotated_images/   -> original image with green quad + green bbox
#   debug/              -> canvas (letterboxed) with indexed corner dots
#   heatmaps/           -> blocky Hf×Wf probability grid (nearest-neighbor upsample)
#   warped_images/      -> rectified plate crop

# ###################################################################
# WPOD-NET — Inference (inspector-consistent) + results_refactored outputs
# Saves to:
#   annotated_images/   -> overlay on ORIGINAL image (quad/bbox per --overlay)
#   debug/              -> canvas (letterboxed) with indexed corner dots
#   heatmaps/           -> blocky Hf×Wf probability grid (nearest-neighbor upsample)
#   warped_images/      -> rectified plate crop

# """



# from __future__ import annotations
# import argparse, json
# from pathlib import Path
# from typing import Any, Dict, List, Optional, Tuple

# import cv2
# import numpy as np
# import torch
# import torch.nn.functional as F

# from model import WPODNet
# from config import INPUT_DIM, STRIDE, IMAGENET_MEAN, IMAGENET_STD
# from decoding import decode_affine_to_corners, BASE_GRID

# # ============================== Utils ==============================

# def ensure_dir(p: Path) -> None:
#     p.mkdir(parents=True, exist_ok=True)

# def imread_rgb(path: Path) -> np.ndarray:
#     img = cv2.imread(str(path), cv2.IMREAD_COLOR)
#     if img is None:
#         raise FileNotFoundError(f"Cannot read image: {path}")
#     return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# def letterbox_top_left(img: np.ndarray, dim: int) -> Tuple[np.ndarray, float, int, int]:
#     """
#     LongestMaxSize + PadIfNeeded(position='top_left'):
#       - scale so max(h,w) -> dim (keep aspect)
#       - pad RIGHT and BOTTOM to reach dim x dim
#     Returns: (canvas_rgb, scale, pad_right, pad_bottom)
#     """
#     h, w = img.shape[:2]
#     scale = dim / max(h, w)
#     nh, nw = int(round(h * scale)), int(round(w * scale))
#     resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
#     pad_r = dim - nw
#     pad_b = dim - nh
#     canvas = cv2.copyMakeBorder(resized, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
#     return canvas, scale, pad_r, pad_b

# def overlay_heatmap_grid(plate_prob: np.ndarray, up: int = 16) -> np.ndarray:
#     """
#     Convert (Hf,Wf) prob to a blocky grid image using nearest-neighbor upsample.
#     Returns uint8 grayscale image.
#     """
#     arr = (np.clip(plate_prob, 0, 1) * 255).astype(np.uint8)
#     return cv2.resize(arr, (arr.shape[1] * up, arr.shape[0] * up), interpolation=cv2.INTER_NEAREST)

# def draw_overlay(
#     rgb: np.ndarray,
#     quad_xy: np.ndarray,
#     mode: str = "quad",
#     quad_color=(0, 255, 0),     # green (RGB)
#     bbox_color=(255, 0, 0),   # cyan (RGB) so it's visually distinct
# ) -> Tuple[np.ndarray, Tuple[int,int,int,int]]:
#     """
#     Draw quad and/or axis-aligned bbox depending on `mode` ('quad' | 'bbox' | 'both').
#     Returns the drawn image and the bbox tuple (x1,y1,x2,y2).
#     """
#     out = rgb.copy()
#     q = quad_xy.astype(int)
#     xs, ys = q[:, 0], q[:, 1]
#     bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

#     if mode in ("quad", "both"):
#         for i in range(4):
#             p1 = tuple(q[i]); p2 = tuple(q[(i + 1) % 4])
#             cv2.line(out, p1, p2, quad_color, 2, cv2.LINE_AA)
#             cv2.circle(out, p1, 2, (255, 255, 255), -1, cv2.LINE_AA)

#     if mode in ("bbox", "both"):
#         cv2.rectangle(out, (bbox[0], bbox[1]), (bbox[2], bbox[3]), bbox_color, 2, cv2.LINE_AA)

#     return out, bbox

# # ========================= Decode helpers ==========================

# def _cell_center(i: int, j: int, stride: int = STRIDE) -> Tuple[float, float]:
#     return (j + 0.5) * stride, (i + 0.5) * stride

# def decode_at_cell(affines: torch.Tensor, i: int, j: int, stride: int = STRIDE) -> np.ndarray:
#     """
#     Decode corners at a specific (i,j) cell using the same affine basis (BASE_GRID).
#     Returns (4,2) in canvas pixels.
#     """
#     base = BASE_GRID.to(affines.device).type_as(affines).view(4, 3)
#     ap = affines[0, :, i, j]  # (6,)
#     ax, bx, cx, ay, by, cy = ap.unbind(0)
#     ax = ax.clamp(min=0.0); ay = ay.clamp(min=0.0)
#     row_x = torch.stack([ax, bx, cx])
#     row_y = torch.stack([ay, by, cy])
#     dx = base @ row_x
#     dy = base @ row_y
#     cx_img, cy_img = _cell_center(i, j, stride)
#     pts = torch.stack([
#         torch.tensor(cx_img, device=affines.device) + dx * stride,
#         torch.tensor(cy_img, device=affines.device) + dy * stride,
#     ], dim=1)
#     return pts.detach().cpu().numpy()

# def find_gt_cell_from_quad(quad_xy: np.ndarray, stride: int, Hf: int, Wf: int) -> Tuple[int, int]:
#     c = quad_xy.mean(axis=0)
#     j = int(np.clip(c[0] / stride, 0, Wf - 1))
#     i = int(np.clip(c[1] / stride, 0, Hf - 1))
#     return i, j

# def load_quad_from_json(json_path: Path) -> Optional[np.ndarray]:
#     if not json_path or not json_path.exists():
#         return None
#     try:
#         with open(json_path, "r", encoding="utf-8") as f:
#             data = json.load(f)
#         for key in ("keypoints", "quad", "points", "corners"):
#             if key in data:
#                 arr = np.asarray(data[key], dtype=np.float32).reshape(-1)
#                 if arr.size >= 8:
#                     return arr[:8].reshape(4, 2)
#         anns = data.get("annotations") or data.get("shapes")
#         if isinstance(anns, list):
#             for a in anns:
#                 for key in ("keypoints", "points", "quad", "corners"):
#                     if key in a:
#                         arr = np.asarray(a[key], dtype=np.float32).reshape(-1)
#                         if arr.size >= 8:
#                             return arr[:8].reshape(4, 2)
#     except Exception:
#         return None
#     return None

# # ============================== Core ===============================

# def run_on_image(
#     img_path: Path,
#     model: torch.nn.Module,
#     device: torch.device,
#     out_root: Path,
#     save_heatmap: bool,
#     save_rectified: bool,
#     pick: str,
#     ann_dir: Optional[Path],
#     overlay: str,
#     save_json: bool,
# ) -> Dict[str, Any]:

#     # --- resolve subfolders ---
#     ann_dir_out   = out_root / "annotated_images"
#     debug_dir_out = out_root / "debug"
#     heat_dir_out  = out_root / "heatmaps"
#     warp_dir_out  = out_root / "warped_images"
#     for d in (ann_dir_out, debug_dir_out, heat_dir_out, warp_dir_out):
#         ensure_dir(d)

#     rgb_orig = imread_rgb(img_path)                        # HxWx3
#     canvas, scale, _, _ = letterbox_top_left(rgb_orig, INPUT_DIM)

#     # Normalize like training (float32-safe)
#     x = canvas.astype(np.float32) / 255.0
#     x = (x - np.array(IMAGENET_MEAN, dtype=np.float32)[None, None, :]) / \
#         np.array(IMAGENET_STD,  dtype=np.float32)[None, None, :]
#     x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device).float()

#     # Forward
#     model.eval()
#     with torch.no_grad():
#         logits, affines = model(x)                         # logits: [B,2,Hf,Wf]
#         probs = torch.softmax(logits, dim=1)

#     plate_prob = probs[0, 0].detach().cpu().numpy()        # (Hf,Wf)
#     Hf, Wf = plate_prob.shape

#     # pick cell
#     if pick == "gt" and ann_dir is not None:
#         gt_json = ann_dir / f"{img_path.stem}.json"
#         quad_gt = load_quad_from_json(gt_json)
#         if quad_gt is not None:
#             i, j = find_gt_cell_from_quad(quad_gt, STRIDE, Hf, Wf)
#             corners_canvas = decode_at_cell(affines, int(i), int(j), STRIDE)
#         else:
#             ai, aj = np.unravel_index(int(np.argmax(plate_prob)), plate_prob.shape)
#             corners_canvas = decode_at_cell(affines, int(ai), int(aj), STRIDE)
#     elif pick == "argmax":
#         ai, aj = np.unravel_index(int(np.argmax(plate_prob)), plate_prob.shape)
#         corners_canvas = decode_at_cell(affines, int(ai), int(aj), STRIDE)
#     else:  # 'decoder'
#         corners_canvas = decode_affine_to_corners(affines, probs, STRIDE, plate_ch=0)[0].detach().cpu().numpy()

#     base = img_path.stem

#     # 1) Annotated (ORIGINAL) — draw overlay as requested
#     corners_orig = (corners_canvas / max(scale, 1e-8)).astype(np.float32)
#     ann_img, bbox = draw_overlay(rgb_orig, corners_orig, mode=overlay, quad_color=(0,255,0), bbox_color=(255,0,0))
#     cv2.imwrite(str(ann_dir_out / f"{base}_annotated.jpg"), cv2.cvtColor(ann_img, cv2.COLOR_RGB2BGR))

#     # 2) Debug (CANVAS) — numbered corner dots on canvas
#     dbg = (canvas.copy()).astype(np.uint8)
#     for idx, (xk, yk) in enumerate(corners_canvas.astype(int), start=1):
#         cv2.circle(dbg, (xk, yk), 3, (0, 0, 255), -1, cv2.LINE_AA)
#         cv2.putText(dbg, str(idx), (xk + 4, yk - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
#     cv2.imwrite(str(debug_dir_out / f"{base}_debug.png"), cv2.cvtColor(dbg, cv2.COLOR_RGB2BGR))

#     # 3) Heatmap (Hf×Wf upsampled)
#     if save_heatmap:
#         heat_img = overlay_heatmap_grid(plate_prob, up=16)  # grayscale
#         cv2.imwrite(str(heat_dir_out / f"{base}_heatmap.png"), heat_img)

#     # 4) Warped plate
#     if save_rectified:
#         W, H = 220, 70
#         src = corners_orig.astype(np.float32)
#         dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
#         M = cv2.getPerspectiveTransform(src, dst)
#         rect_bgr = cv2.warpPerspective(cv2.cvtColor(rgb_orig, cv2.COLOR_RGB2BGR), M, (W, H))
#         cv2.imwrite(str(warp_dir_out / f"{base}_rectified.jpg"), rect_bgr)

#     # Optional JSON
#     if save_json:    
#         with open(out_root / f"{base}_dets.json", "w", encoding="utf-8") as f:
#             json.dump({
#                 "image": str(img_path),
#                 "corners_canvas": corners_canvas.round(2).tolist(),
#                 "corners_orig": corners_orig.round(2).tolist(),
#                 "bbox_orig": [int(x) for x in bbox],
#                 "pick": pick,
#                 "overlay": overlay,
#             }, f, indent=2)

#     return {"image": str(img_path)}

# # ============================== CLI ===============================

# def load_model(weights: Path, device: torch.device) -> torch.nn.Module:
#     net = WPODNet().to(device).float()
#     ckpt = torch.load(str(weights), map_location="cpu")
#     if isinstance(ckpt, dict):
#         sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
#     else:
#         sd = ckpt
#     sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
#     net.load_state_dict(sd, strict=False)
#     return net

# def collect_images(p: Path) -> List[Path]:
#     if p.is_file():
#         return [p]
#     exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
#     files = sorted([f for ext in exts for f in p.rglob(ext)])
#     if not files:
#         raise FileNotFoundError(f"No images found under {p}")
#     return files

# def parse_args():
#     p = argparse.ArgumentParser("WPOD Inference → results_refactored folders")
#     p.add_argument("--weights", required=False, type=Path,default="nofair_iwpod/checkpoints_refactored/wpodnet_new_loc_e-4_base_208_str=8.pth")
#     p.add_argument("--images", required=False, type=Path,default="Dataset/CCPD/eu_images")
#     p.add_argument("--out", type=Path, default="nofair_iwpod/results_refactored")
#     p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
#     p.add_argument("--save-heatmap", action="store_true")
#     p.add_argument("--save-rectified", action="store_true")
#     p.add_argument("--pick", choices=["argmax", "gt", "decoder"], default="argmax",
#                    help="Decode at predicted argmax cell, GT cell (requires --ann-dir), or use decoder’s own rule.")
#     p.add_argument("--ann-dir", type=Path, default=None, help="Directory with per-image JSONs (for --pick gt).")
#     p.add_argument("--overlay", choices=["quad","bbox","both"], default="bbox",help="What to draw on annotated image: only quad, only bbox, or both.")
#     p.add_argument("--save-json", action="store_true", help="Write per-image *_dets.json files (off by default).") 

#     return p.parse_args()

# def main():
#     args = parse_args()
#     device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

#     ensure_dir(args.out)
#     model = load_model(args.weights, device)
#     imgs = collect_images(args.images)
#     print(f"[INFO] Loaded {len(imgs)} image(s)")

#     for i, ip in enumerate(imgs):
#         print(f"[RUN] ({i+1}/{len(imgs)}) {ip}")
#         run_on_image(
#             img_path=ip,
#             model=model,
#             device=device,
#             out_root=args.out,
#             save_heatmap=args.save_heatmap,
#             save_rectified=args.save_rectified,
#             pick=args.pick,
#             ann_dir=args.ann_dir,
#             overlay=args.overlay,
#             save_json=args.save_json
#         )
#     print(f"[DONE] Saved outputs under: {args.out}")

# if __name__ == "__main__":
#     main()



# # import os, argparse
# # import numpy as np
# # from PIL import Image, ImageDraw, ImageOps
# # import torch
# # from ultralytics import YOLO

# # from model import WPODNet
# # from config import INPUT_DIM, STRIDE, IMAGENET_MEAN, IMAGENET_STD
# # from decoding import decode_affine_to_corners

# # from torchvision import transforms


# # PLATE_CH = 0  # confirmed by the probe

# # DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# # YOLO_MODEL = YOLO('yolov8n.pt')

# # def letterbox_pil(img: Image.Image, dim: int):
# #     w, h = img.size
# #     scale = dim / max(w, h)
# #     new_w, new_h = int(w * scale), int(h * scale)
# #     resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
# #     pad_w = dim - new_w
# #     pad_h = dim - new_h
# #     letterboxed = ImageOps.expand(resized, border=(0,0,pad_w,pad_h), fill=(0,0,0))
# #     return letterboxed, scale, pad_w, pad_h

# # def preprocess_image(img: Image.Image, dim: int):
# #     lb, scale, pad_w, pad_h = letterbox_pil(img, dim)
# #     tf = transforms.Compose([
# #         transforms.ToTensor(),
# #         transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
# #     ])
# #     return tf(lb).unsqueeze(0).to(DEVICE), scale, pad_w, pad_h, lb

# # def adaptive_crop(img: Image.Image):
# #     results = YOLO_MODEL(img, classes=[2], imgsz=640, device=str(DEVICE))
# #     best, best_area = None, 0
# #     for r in results:
# #         for x1,y1,x2,y2,_,_ in r.boxes.data.cpu().numpy():
# #             area = (x2-x1)*(y2-y1)
# #             if area > best_area:
# #                 best_area, best = area, (x1,y1,x2,y2)
# #     if best is None:
# #         return img, (0,0)
# #     x1,y1,x2,y2 = best
# #     w, h = x2-x1, y2-y1
# #     pad_x, pad_y = w*0.1, h*0.2
# #     x1 = max(0, int(x1 - pad_x))
# #     y1 = max(0, int(y1 + h*0.3 - pad_y))
# #     x2 = min(img.width,  int(x2 + pad_x))
# #     y2 = min(img.height, int(y2 + pad_y))
# #     return img.crop((x1,y1,x2,y2)), (x1, y1)

# # def main():
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument('--weights', required=False, default="nofair_iwpod/checkpoints_refactored/wpodnet_test_new_loc.pth")
# #     parser.add_argument('--source',  required=False, default="Dataset/CCPD/ccpd_test")
# #     parser.add_argument('--out_dir', default='nofair_iwpod/results_refactored')
# #     args = parser.parse_args()

# #     os.makedirs(args.out_dir, exist_ok=True)
# #     ann_dir   = os.path.join(args.out_dir, 'annotated_images')
# #     warp_dir  = os.path.join(args.out_dir, 'warped_images')
# #     debug_dir = os.path.join(args.out_dir, 'debug')
# #     for d in (ann_dir, warp_dir, debug_dir): os.makedirs(d, exist_ok=True)

# #     model = WPODNet().to(DEVICE)
# #     ckpt = torch.load(args.weights, map_location=DEVICE)
# #     model.load_state_dict(ckpt.get('model_state_dict', ckpt))
# #     model.eval()

# #     for fname in os.listdir(args.source):
# #         if not fname.lower().endswith(('.jpg','.png','.jpeg')): continue
# #         path = os.path.join(args.source, fname)

# #         orig = Image.open(path).convert('RGB')
# #         roi, (x_off, y_off) = adaptive_crop(orig)

# #         inp, scale, pad_w, pad_h, lb = preprocess_image(roi, INPUT_DIM)
# #         with torch.no_grad():
# # #            cls_pred, aff_pred = model(inp)
# # #            cls_pred, aff_pred = cls_pred.cpu(), aff_pred.cpu()
# # #        corners_resized = decode_affine_to_corners(aff_pred, cls_pred, STRIDE)[0].numpy()

# #             logits, aff_pred = model(inp)          # logits
# #             probs = torch.softmax(logits, dim=1)   # convert only for decoding/thresholds
    
# # #        corners_resized = decode_affine_to_corners(aff_pred, probs, STRIDE, plate_ch=PLATE_CH)[0].numpy()        
# #         corners_resized = decode_affine_to_corners(aff_pred, probs, STRIDE,
# #                     plate_ch=PLATE_CH)[0].detach().cpu().numpy() #always use .detach().cpu().numpy() when moving tensors from GPU → NumPy.


# #         # debug overlay
# #         d = ImageDraw.Draw(lb)
# #         for x,y in corners_resized: d.ellipse((x-3,y-3,x+3,y+3), outline='red', width=2)
# #         base = os.path.splitext(os.path.basename(path))[0]
# #         lb.save(os.path.join(debug_dir, f'{base}_letterbox.png'))

# #         corners_roi = corners_resized / scale  # right/bottom padding assumed
# #         corners_full = corners_roi + np.array([x_off, y_off])

# #         # draw bbox on original
# #         draw = ImageDraw.Draw(orig)
# #         xs, ys = corners_full[:,0], corners_full[:,1]
# #         bbox = [(int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max()))]
# #         draw.rectangle(bbox, outline='red', width=3)

# #         orig.save(os.path.join(ann_dir,  f"{base}_ann.jpg"))
# #         # (Optional) Save plate warp using your OCR pipeline next

# #         print(f"Processed {fname}")

# # if __name__ == '__main__':
# #     main()
