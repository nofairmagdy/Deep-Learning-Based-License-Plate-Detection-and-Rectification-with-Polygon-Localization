#!/usr/bin/env python3
import os
import cv2
import json
import torch
import argparse
import numpy as np
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm

# -----------------------------
# Project imports
# -----------------------------
from config import INPUT_DIM, IMAGENET_MEAN, IMAGENET_STD

from model import WPODNet as WPODNetBase
from model_fpn_str8 import WPODNet as WPODNetFPNStr8
from model_fpn_str16 import WPODNet as WPODNetFPNStr16

from decoding_top_k import decode_affine_to_corners


# -----------------------------
# Model factory
# -----------------------------
def build_model(arch: str):
    arch = arch.lower()
    if arch == "base":
        return WPODNetBase(), 8  # model.py replaces the last pool with Identity -> 26x26 grid at 208 px
    if arch == "fpn-str8":
        return WPODNetFPNStr8(), 8
    if arch == "fpn-str16":
        return WPODNetFPNStr16(), 16
    raise ValueError(f"Unknown --arch '{arch}'. Use: base | fpn-str8 | fpn-str16")


# -----------------------------
# I/O helpers
# -----------------------------
def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def is_image_file(p: Path) -> bool:
    return p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect_images(path: Path):
    if path.is_file():
        if not is_image_file(path):
            raise ValueError(f"Not an image file: {path}")
        return [path]
    return sorted([p for p in path.rglob("*") if p.is_file() and is_image_file(p)])


# -----------------------------
# Preprocessing / postprocessing
# -----------------------------
def letterbox_top_left(img_bgr: np.ndarray, dim: int):
    h, w = img_bgr.shape[:2]
    scale = dim / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))

    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((dim, dim, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized  # top-left anchor, pad right/bottom

    return canvas, scale, nw, nh


def preprocess_image(img_bgr: np.ndarray, dim: int):
    canvas, scale, nw, nh = letterbox_top_left(img_bgr, dim)
    x = canvas.astype(np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, dtype=np.float32)[None, None, :]) / \
        np.array(IMAGENET_STD, dtype=np.float32)[None, None, :]
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)
    return x, canvas, scale, nw, nh


def canvas_corners_to_original(corners_canvas: np.ndarray, scale: float):
    return corners_canvas / max(scale, 1e-8)


# -----------------------------
# Visualization
# -----------------------------
def draw_polygon_and_bbox(img_bgr: np.ndarray, pts_xy: np.ndarray, score: float = None):
    out = img_bgr.copy()
    pts = pts_xy.astype(np.int32).reshape(-1, 1, 2)

    cv2.polylines(out, [pts], isClosed=True, color=(0, 255, 0), thickness=2, lineType=cv2.LINE_AA)

    for p in pts_xy.astype(np.int32):
        cv2.circle(out, tuple(p), 4, (0, 255, 0), -1, lineType=cv2.LINE_AA)

    xs = pts_xy[:, 0]
    ys = pts_xy[:, 1]
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 2, lineType=cv2.LINE_AA)

    if score is not None:
        txt = f"{score:.3f}"
        cv2.putText(out, txt, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

    return out, (x1, y1, x2, y2)


def warp_plate(img_bgr: np.ndarray, pts_xy: np.ndarray, out_size=(220, 70)):
    src = pts_xy.astype(np.float32)
    w, h = out_size
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img_bgr, M, (w, h))
    return warped


def make_heatmap_image(plate_prob: np.ndarray, out_hw):
    heat = np.clip(plate_prob, 0.0, 1.0)
    heat = (heat * 255).astype(np.uint8)
    heat = cv2.resize(heat, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_NEAREST)
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    return heat


# -----------------------------
# Inference core
# -----------------------------
@torch.no_grad()
def infer_single_image(model, img_bgr, device, dim, stride, plate_ch, topk):
    x, canvas, scale, _, _ = preprocess_image(img_bgr, dim)
    x = x.to(device).float()

    logits, affines = model(x)
    probs = F.softmax(logits, dim=1)

    corners_topk, scores_topk, _ = decode_affine_to_corners(
        aff_pred=affines,
        cls_prob=probs,
        stride=stride,
        plate_ch=plate_ch,
        clamp_scale=True,
        topk=topk,
    )

    corners_topk = corners_topk[0].detach().cpu().numpy()
    scores_topk = scores_topk[0].detach().cpu().numpy()
    best_idx = int(np.argmax(scores_topk))

    corners_canvas = corners_topk[best_idx]
    best_score = float(scores_topk[best_idx])
    corners_orig = canvas_corners_to_original(corners_canvas, scale)

    plate_prob = probs[0, plate_ch].detach().cpu().numpy()

    return {
        "canvas": canvas,
        "corners_canvas": corners_canvas,
        "corners_orig": corners_orig,
        "best_score": best_score,
        "plate_prob": plate_prob,
    }


# -----------------------------
# Image mode
# -----------------------------
def run_on_images(args, model, device):
    input_path = Path(args.images)
    image_paths = collect_images(input_path)

    out_root = Path(args.out)
    ann_dir = out_root / "annotated_images"
    warp_dir = out_root / "warped_images"
    heat_dir = out_root / "heatmaps"
    json_dir = out_root / "predictions_json"

    ensure_dir(ann_dir)
    ensure_dir(warp_dir)
    if args.save_heatmap:
        ensure_dir(heat_dir)
    ensure_dir(json_dir)

    summary = []

    for img_path in tqdm(image_paths, desc="Images", unit="img"):
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            print(f"[WARN] Could not read image: {img_path}")
            continue

        pred = infer_single_image(
            model=model,
            img_bgr=img_bgr,
            device=device,
            dim=args.dim,
            stride=args.stride,
            plate_ch=args.plate_ch,
            topk=args.topk,
        )

        annotated, bbox = draw_polygon_and_bbox(img_bgr, pred["corners_orig"], pred["best_score"])
        warped = warp_plate(img_bgr, pred["corners_orig"], out_size=(args.warp_width, args.warp_height))

        out_name = img_path.stem
        cv2.imwrite(str(ann_dir / f"{out_name}_annotated.jpg"), annotated)
        cv2.imwrite(str(warp_dir / f"{out_name}_warped.jpg"), warped)

        if args.save_heatmap:
            heat = make_heatmap_image(pred["plate_prob"], img_bgr.shape[:2])
            cv2.imwrite(str(heat_dir / f"{out_name}_heatmap.jpg"), heat)

        item = {
            "image": str(img_path),
            "score": pred["best_score"],
            "corners_orig": pred["corners_orig"].round(2).tolist(),
            "bbox": list(map(int, bbox)),
        }
        summary.append(item)

        with open(json_dir / f"{out_name}.json", "w", encoding="utf-8") as f:
            json.dump(item, f, indent=2)

    with open(out_root / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[DONE] Saved image results to: {out_root}")


# -----------------------------
# Video mode
# -----------------------------
def run_on_video(args, model, device):
    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_root = Path(args.out)
    ensure_dir(out_root)
    frames_dir = out_root / "video_frames"
    warps_dir = out_root / "video_warped_frames"

    if args.save_video_frames:
        ensure_dir(frames_dir)
        ensure_dir(warps_dir)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1e-6:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else -1

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_video_path = out_root / "annotated_video.mp4"
    out_writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))

    warp_writer = None
    if args.save_warp_video:
        warp_video_path = out_root / "warped_video.mp4"
        warp_writer = cv2.VideoWriter(
            str(warp_video_path),
            fourcc,
            fps,
            (args.warp_width, args.warp_height)
        )

    frame_results = []
    frame_idx = 0

    pbar_total = total_frames if total_frames > 0 else None
    with tqdm(total=pbar_total, desc="Video", unit="frame") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if args.frame_step > 1 and (frame_idx % args.frame_step != 0):
                frame_idx += 1
                pbar.update(1)
                continue

            pred = infer_single_image(
                model=model,
                img_bgr=frame,
                device=device,
                dim=args.dim,
                stride=args.stride,
                plate_ch=args.plate_ch,
                topk=args.topk,
            )

            annotated, bbox = draw_polygon_and_bbox(frame, pred["corners_orig"], pred["best_score"])
            warped = warp_plate(frame, pred["corners_orig"], out_size=(args.warp_width, args.warp_height))

            out_writer.write(annotated)
            if warp_writer is not None:
                warp_writer.write(warped)

            if args.save_video_frames:
                cv2.imwrite(str(frames_dir / f"frame_{frame_idx:06d}.jpg"), annotated)
                cv2.imwrite(str(warps_dir / f"frame_{frame_idx:06d}.jpg"), warped)

            frame_results.append({
                "frame_index": frame_idx,
                "score": pred["best_score"],
                "corners_orig": pred["corners_orig"].round(2).tolist(),
                "bbox": list(map(int, bbox)),
            })

            frame_idx += 1
            pbar.update(1)

    cap.release()
    out_writer.release()
    if warp_writer is not None:
        warp_writer.release()

    with open(out_root / "video_predictions.json", "w", encoding="utf-8") as f:
        json.dump(frame_results, f, indent=2)

    print(f"[DONE] Saved annotated video to: {out_video_path}")
    if args.save_warp_video:
        print(f"[DONE] Saved warped video to: {out_root / 'warped_video.mp4'}")


# -----------------------------
# Checkpoint loading
# -----------------------------
def load_model_weights(model, weights_path, device):
    ckpt = torch.load(weights_path, map_location=device)

    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt

    state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    return model


# -----------------------------
# Main
# -----------------------------
def parse_args():
    parser = argparse.ArgumentParser("GitHub-ready WPOD-Net demo with image + video support")

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", type=str, help="Path to image folder or single image")
    src.add_argument("--video", type=str, help="Path to input video")

    parser.add_argument("--weights", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--out", type=str, default="demo_results", help="Output directory")

    parser.add_argument("--arch", type=str, default="fpn-str8",
                        choices=["base", "fpn-str8", "fpn-str16"],
                        help="Model architecture")
    parser.add_argument("--dim", type=int, default=INPUT_DIM, help="Input canvas size")
    parser.add_argument("--plate-ch", type=int, default=0, help="Plate class channel")
    parser.add_argument("--topk", type=int, default=5, help="Top-k decoded candidates")

    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--save-heatmap", action="store_true", help="Save heatmaps for image mode")

    parser.add_argument("--warp-width", type=int, default=220)
    parser.add_argument("--warp-height", type=int, default=70)

    parser.add_argument("--frame-step", type=int, default=1,
                        help="Process every Nth frame in video mode")
    parser.add_argument("--save-video-frames", action="store_true",
                        help="Also save individual annotated and warped video frames")
    parser.add_argument("--save-warp-video", action="store_true",
                        help="Save a second video containing only rectified plate crops")

    return parser.parse_args()


def main():
    args = parse_args()

    model, stride = build_model(args.arch)
    args.stride = stride

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    model = model.to(device)
    model = load_model_weights(model, args.weights, device)
    model.eval()

    print(f"[INFO] Architecture: {args.arch}")
    print(f"[INFO] Automatic stride: {args.stride}")
    print(f"[INFO] Input size: {args.dim}")

    if args.images:
        run_on_images(args, model, device)
    else:
        run_on_video(args, model, device)


if __name__ == "__main__":
    main()