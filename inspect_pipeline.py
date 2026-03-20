import os
import sys
import argparse
import traceback
from pathlib import Path
from typing import Any, Dict, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
plt.switch_backend("Agg")

import torch
from torch.utils.data import DataLoader

# Try OpenCV for warps
try:
    import cv2
except Exception:
    cv2 = None

_THIS = Path(__file__).resolve()
sys.path.append(str(_THIS.parent))
sys.path.append(str(_THIS.parent.parent))

MODULE_CONFIG        = "config"
MODULE_DATA_JSON     = "dataset_json"
MODULE_DATA_TXT      = "dataset_txt"
MODULE_MODEL         = "model"
MODULE_DECODING      = "decoding"

DEFAULT_DATASET_BACKEND = "json"
TRY_MODEL_FORWARD = True
#PLATE_CH = 0   # which channel corresponds to 'plate' in logits/probs
SWAP_XY  = False  # if True, interpret keypoints as (y,x) and swap for drawing
PICK_MODE = "argmax"  # 'argmax' or 'gt'

# ---- import BASE_GRID so we can decode at a *chosen* cell ----
from decoding import BASE_GRID

# --------------------- Small utils ---------------------
def to_numpy_img(t: torch.Tensor) -> np.ndarray:
    x = t.detach().cpu().float()
    if x.ndim == 4 and x.shape[0] == 1:
        x = x[0]
    assert x.ndim == 3, f"Expected CHW or BCHW (B=1), got {tuple(x.shape)}"
    vmin, vmax = float(x.min()), float(x.max())
    if 0.0 <= vmin and vmax <= 1.0:
        x01 = x
    elif -1.0 <= vmin and vmax <= 1.0:
        x01 = (x + 1.0) * 0.5
    else:
        x01 = (x - x.min()) / (x.max() - x.min() + 1e-8)
    if x01.shape[0] == 1:
        x01 = x01.repeat(3,1,1)
    return (x01.permute(1,2,0).numpy()*255.0).clip(0,255).astype(np.uint8)

def draw_quad(ax, quad, color='red', lw=3, z=10, with_points=True, label=None):
    q = np.asarray(quad, float).reshape(4,2)
    closed = np.vstack([q, q[0]])
    ax.plot(closed[:,0], closed[:,1], color=color, linewidth=lw, zorder=z, label=label)
    if with_points:
        ax.scatter(q[:,0], q[:,1], s=30, c=color, edgecolors='white', linewidths=1.5, zorder=z+1)

def summarize_tensor(name: str, t: torch.Tensor) -> Dict[str, Any]:
    x = t.detach().cpu().float().reshape(-1)
    fin = torch.isfinite(x)
    n_nan = int(torch.isnan(x).sum())
    n_inf = int(torch.isinf(x).sum())
    if int(fin.sum()) > 0:
        xf = x[fin]
        s = dict(min=float(xf.min()), max=float(xf.max()), mean=float(xf.mean()), std=float(xf.std(unbiased=False)))
    else:
        s = dict(min=float('nan'), max=float('nan'), mean=float('nan'), std=float('nan'))
    return dict(name=name, shape=tuple(t.shape), dtype=str(t.dtype), n_nan=n_nan, n_inf=n_inf, **s)

def print_table(rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in keys}
    print(" | ".join(k.ljust(widths[k]) for k in keys))
    print("-+-".join("-" * widths[k] for k in keys))
    for r in rows:
        print(" | ".join(str(r[k]).ljust(widths[k]) for k in keys))


PREFERRED_IMAGE_KEYS = ["image","img","x","data","image_tensor"]
PREFERRED_QUAD_KEYS  = ["keypoints","quad","kpts","corners","pts","plate_quad"]

def guess_image(sample: Dict[str,Any]) -> Optional[torch.Tensor]:
    for k in PREFERRED_IMAGE_KEYS:
        v = sample.get(k)
        if isinstance(v, torch.Tensor) and v.ndim==3:
            return v
    for v in sample.values():
        if isinstance(v, torch.Tensor) and v.ndim==3:
            return v
    return None

def guess_quad(sample: Dict[str,Any]) -> Optional[np.ndarray]:
    for k in PREFERRED_QUAD_KEYS:
        v = sample.get(k)
        if v is None: continue
        if isinstance(v, torch.Tensor): v = v.detach().cpu().numpy()
        arr = np.asarray(v).reshape(-1)
        if arr.size >= 8:
            return arr[:8].reshape(4,2)
    return None

# --------------------- Config + dataset ---------------------
def get_dim_stride_from_config(cfg, fallback_dim=320, fallback_stride=16):
    dim = None
    for name in ("DIM","INPUT_DIM","input_size","INPUTSIZE","SIZE"):
        if cfg is not None and hasattr(cfg, name):
            dim = int(getattr(cfg, name)); break
    if dim is None: dim = fallback_dim

    stride = None
    for name in ("STRIDE","stride"):
        if cfg is not None and hasattr(cfg, name):
            stride = int(getattr(cfg, name)); break
    if stride is None: stride = fallback_stride
    return dim, stride

def build_dataset(args, cfg):
    backend = args.dataset_backend
    dim, stride = get_dim_stride_from_config(cfg, fallback_dim=args.dim, fallback_stride=16)
    augment = args.augment  # visualize augmented inputs (can disable with --no-augment)

    if backend == "json":
        ds_mod = __import__(MODULE_DATA_JSON, fromlist=['*'])
        ds = ds_mod.WPODJsonDataset(
            image_dir=args.data_root,
            annotation_dir=args.ann_file,
            dim=dim,
            stride=stride,
            augment=augment,
        )
        print(f"[INFO] Built dataset WPODJsonDataset(image_dir='{args.data_root}', annotation_dir='{args.ann_file}', dim={dim}, stride={stride}, augment={augment})")
        return ds
    elif backend == "txt":
        ds_mod = __import__(MODULE_DATA_TXT, fromlist=['*'])
        ds = ds_mod.WPODTxtDataset(
            image_dir=args.data_root,
            list_file=args.ann_file,
            dim=dim,
            stride=stride,
            augment=augment,
        )
        print(f"[INFO] Built dataset WPODTxtDataset(image_dir='{args.data_root}', list_file='{args.ann_file}', dim={dim}, stride={stride}, augment={augment})")
        return ds
    else:
        raise SystemExit(f"Unknown backend: {backend}")

# --------------------- Model / decoding helpers ---------------------
_MODEL_CACHE = None
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _load_state_dict_flex(model, ckpt):
    # handle various checkpoint formats
    if isinstance(ckpt, dict):
        for k in ("model_state_dict", "state_dict", "model"):
            if k in ckpt:
                ckpt = ckpt[k]
                break
    # strip 'module.' if saved via DataParallel
    ckpt = {k.replace("module.", "", 1): v for k, v in ckpt.items()}
    missing, unexpected = model.load_state_dict(ckpt, strict=False)
    if missing or unexpected:
        print(f"[WARN] load_state_dict: missing={missing} unexpected={unexpected}")

def get_model(weights_path=None):
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    mdl = __import__("model", fromlist=["*"])
    Model = getattr(mdl, "WPODNet", None) or getattr(mdl, "Model", None) or getattr(mdl, "Net", None)
    model = Model() if Model else getattr(mdl, "build_model")()

    model.eval().to(_DEVICE)

    if weights_path:
        if os.path.exists(weights_path):
            ckpt = torch.load(weights_path, map_location=_DEVICE)
            _load_state_dict_flex(model, ckpt)
            print(f"[INFO] Loaded weights from {weights_path}")
        else:
            print(f"[WARN] --weights path not found: {weights_path}")

    _MODEL_CACHE = model
    return model



def decode_pred_corners(affines: torch.Tensor, logits: torch.Tensor, stride: int) -> Optional[np.ndarray]:
    """Use original decoding to get corners for the most confident cell (argmax over probs)."""
    try:
        dec = __import__(MODULE_DECODING, fromlist=['*'])
        fn = getattr(dec, "decode_affine_to_corners", None)
        if fn is None:
            return None
        corners = fn(affines, logits, stride=stride, plate_ch=PLATE_CH)  # (B,4,2)
        return corners[0].detach().cpu().numpy()
    except Exception as e:
        print(f"[WARN] decode_affine_to_corners failed: {e}")
        return None

# ---- NEW: decode corners at a SPECIFIC cell (i,j) ----
def cell_center_ij_to_xy(i: int, j: int, stride: int) -> Tuple[float, float]:
    return (j + 0.5) * stride, (i + 0.5) * stride

def decode_at_cell(affines: torch.Tensor, i: int, j: int, stride: int) -> np.ndarray:
    """
    Decode 4 corners at a chosen cell (i,j) using the same affine basis (BASE_GRID).
    affines: (1,6,Hf,Wf) or (B,6,Hf,Wf) – we use the first sample.
    Returns (4,2) in image pixels.
    """
    if affines.ndim != 4:
        raise ValueError(f"affines must be (B,6,Hf,Wf), got {tuple(affines.shape)}")
    B, C, Hf, Wf = affines.shape
    assert C == 6, f"Expected 6 affine channels, got {C}"
    base = BASE_GRID.to(affines.device).type_as(affines).view(4,3)
    ap   = affines[0, :, i, j]  # (6,)
    ax, bx, cx, ay, by, cy = ap.unbind(0)
    # clamp positive scales (mirrors training-time convention)
    ax = ax.clamp(min=0); ay = ay.clamp(min=0)
    row_x = torch.stack([ax, bx, cx])  # (3,)
    row_y = torch.stack([ay, by, cy])  # (3,)
    dx = base @ row_x  # (4,)
    dy = base @ row_y  # (4,)
    cx_img, cy_img = cell_center_ij_to_xy(i, j, stride)
    pts = torch.stack([
        torch.tensor(cx_img, device=affines.device) + dx * stride,
        torch.tensor(cy_img, device=affines.device) + dy * stride
    ], dim=1)  # (4,2)
    return pts.detach().cpu().numpy()

# ---- NEW: choose GT cell (closest to centroid; fallback to nearest positive) ----
def find_gt_cell_from_centroid(obj_mask: torch.Tensor, keypoints: torch.Tensor, stride: int) -> Tuple[int, int]:
    """
    Choose the (i,j) cell closest to GT centroid; if that cell isn't positive,
    pick the nearest positive cell in obj_mask. Falls back to clamped centroid.
    """
    Hf, Wf = obj_mask.shape
    kp = keypoints.detach().cpu().numpy().astype(np.float32)
    if SWAP_XY:
        kp = kp[:, [1,0]]
    cx, cy = float(kp[:,0].mean()), float(kp[:,1].mean())
    j = int(np.clip(cx / stride, 0, Wf-1))
    i = int(np.clip(cy / stride, 0, Hf-1))
    if float(obj_mask[i, j]) >= 0.5:
        return i, j
    ys, xs = torch.where(obj_mask > 0.5)
    if len(ys) == 0:
        return i, j
    centers_x = (xs.float() + 0.5) * stride
    centers_y = (ys.float() + 0.5) * stride
    d2 = (centers_x - cx)**2 + (centers_y - cy)**2
    k = int(torch.argmin(d2))
    return int(ys[k]), int(xs[k])

# --------------------- Warping ---------------------
def warp_plate(img_rgb: np.ndarray, quad_xy: np.ndarray, out_wh=(208, 64)) -> Optional[np.ndarray]:
    # Perspective warp of the plate region to a rect (W,H). Needs cv2.
    if cv2 is None: return None
    quad = np.asarray(quad_xy, dtype=np.float32).reshape(4,2)
    # Order points roughly TL, TR, BR, BL using centroid angle sort
    c = quad.mean(axis=0)
    ang = np.arctan2(quad[:,1]-c[1], quad[:,0]-c[0])
    order = np.argsort(ang)
    quad = quad[order]

    W, H = out_wh
    dst = np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    patch = cv2.warpPerspective(img_bgr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)

# --------------------- Visualization per sample ---------------------
def visualize_sample(idx: int, sample: Dict[str, Any], out_dir: Path, stride: int, render_plate_prob: bool = True, weights_path: Optional[str] = None):
    img_t = guess_image(sample)
    if img_t is None:
        print(f"[WARN] Sample {idx}: no image tensor among {list(sample.keys())}")
        return
    img = to_numpy_img(img_t)
    H, W = img.shape[:2]

    # Build a wide figure with multiple panels
    fig = plt.figure(figsize=(18, 10))
    grid = fig.add_gridspec(2, 3, wspace=0.05, hspace=0.15)

    # (1) Image + obj_mask + GT quad
    ax1 = fig.add_subplot(grid[0, 0])
    ax1.set_title("image + obj_mask + GT quad")
    ax1.imshow(img)

    # obj_mask overlay
    m = sample.get("obj_mask", None)
    Hf = Wf = None
    if isinstance(m, torch.Tensor):
        mm = m.detach().cpu().float().numpy()
        Hf, Wf = mm.shape
        ax1.imshow(mm, interpolation="nearest", alpha=0.35, extent=[0, W, H, 0], zorder=2)
        # grid centers
        for i in range(Hf):
            for j in range(Wf):
                cx = (j + 0.5) * stride
                cy = (i + 0.5) * stride
                ax1.plot(cx, cy, marker='.', markersize=1.0, color='white', zorder=3)

    # GT quad
    gt_quad = guess_quad(sample)
    if gt_quad is not None:
        if SWAP_XY:
            gt_quad = gt_quad[:, [1,0]]
        draw_quad(ax1, gt_quad, color='red', lw=3, z=10, with_points=True, label="GT")
    ax1.axis("off")

    # Prepare model outputs for pred overlays and prob heatmap
    model = get_model( weights_path)
    pred_quad = None
    plate_prob = None
    argmax_ij = None
    gt_ij = None

    if render_plate_prob and (model is not None):
        try:
            with torch.no_grad():
                x = img_t.unsqueeze(0).to(_DEVICE).float()
                logits, aff = model(x)  # [1,2,Hf,Wf], [1,6,Hf,Wf]
                probs = torch.softmax(logits, dim=1)[0]  # [2,Hf,Wf]
                plate_prob = probs[PLATE_CH].detach().cpu().numpy()

                # ---- print plate heatmap stats ----
                print(f"[SAMPLE {idx}] plate_prob: max={plate_prob.max():.4f} mean={plate_prob.mean():.4f}")

                # argmax cell
                ai, aj = np.unravel_index(int(np.argmax(plate_prob)), plate_prob.shape)
                argmax_ij = (int(ai), int(aj))

                # GT cell (nearest to centroid / nearest positive)
                if isinstance(m, torch.Tensor) and ("keypoints" in sample):
                    gt_ij = find_gt_cell_from_centroid(sample["obj_mask"], sample["keypoints"], stride)

                # ---- decode at chosen cell or via original decoder ----
                if PICK_MODE == "gt" and gt_ij is not None:
                    pred_quad = decode_at_cell(aff, gt_ij[0], gt_ij[1], stride)
                elif PICK_MODE == "argmax" and argmax_ij is not None:
                    pred_quad = decode_at_cell(aff, argmax_ij[0], argmax_ij[1], stride)
                else:
                    # fallback to original behavior (decode from global argmax over probs inside decoder)
                    pred_quad = decode_pred_corners(aff, logits, stride=stride)

        except Exception as e:
            print(f"[WARN] forward/decode failed on sample {idx}: {e}")

    # (2) GT vs Pred overlay + rings
    ax2 = fig.add_subplot(grid[0, 1])
    ax2.set_title(f"GT (red) vs Pred (cyan)  | pick={PICK_MODE}")
    ax2.imshow(img)
    if gt_quad is not None:
        draw_quad(ax2, gt_quad, color='red', lw=3, z=10, with_points=True, label="GT")
    if pred_quad is not None:
        draw_quad(ax2, pred_quad, color='cyan', lw=2, z=11, with_points=True, label="Pred")

    # yellow ring = argmax cell, blue ring = GT-positive cell
    if argmax_ij is not None:
        ycx, ycy = cell_center_ij_to_xy(argmax_ij[0], argmax_ij[1], stride)
        ax2.plot(ycx, ycy, 'o', markersize=6, fillstyle='none', mec='yellow', mew=2, zorder=12)
        ax2.text(ycx+5, ycy-5, f"[{argmax_ij[0]},{argmax_ij[1]}]", color="yellow", fontsize=8, zorder=12)
    if gt_ij is not None:
        gcx, gcy = cell_center_ij_to_xy(gt_ij[0], gt_ij[1], stride)
        ax2.plot(gcx, gcy, 'o', markersize=6, fillstyle='none', mec='blue', mew=2, zorder=12)
        ax2.text(gcx+5, gcy-5, f"[{gt_ij[0]},{gt_ij[1]}]", color="blue", fontsize=8, zorder=12)

    ax2.legend(loc="lower right", fontsize=8)
    ax2.axis("off")

    # (3) Per-cell heatmaps: obj_mask and plate probability
    ax3 = fig.add_subplot(grid[0, 2])
    ax3.set_title("obj_mask (gray) + plate prob (viridis)")
    ax3.imshow(img, alpha=0.5)
    if isinstance(m, torch.Tensor):
        ax3.imshow(mm, cmap='gray', alpha=0.35, extent=[0, W, H, 0], interpolation='nearest')
    if plate_prob is not None:
        ax3.imshow(plate_prob, cmap='viridis', alpha=0.6, extent=[0, W, H, 0], interpolation='nearest')
        # mark both cells on the heatmap overlay (in image coords)
        if argmax_ij is not None:
            ycx, ycy = cell_center_ij_to_xy(argmax_ij[0], argmax_ij[1], stride)
            ax3.plot(ycx, ycy, 'x', markersize=8, color='yellow')
        if gt_ij is not None:
            gcx, gcy = cell_center_ij_to_xy(gt_ij[0], gt_ij[1], stride)
            ax3.plot(gcx, gcy, '+', markersize=8, color='blue')
    ax3.axis("off")

    # (4) Warped GT patch
    ax4 = fig.add_subplot(grid[1, 0])
    ax4.set_title("Warped GT patch")
    if gt_quad is not None and cv2 is not None:
        gt_patch = warp_plate(img, gt_quad, out_wh=(208, 64))
        ax4.imshow(gt_patch)
    else:
        ax4.text(0.5,0.5,"(no GT or no OpenCV)", ha='center', va='center')
    ax4.axis("off")

    # (5) Warped Pred patch
    ax5 = fig.add_subplot(grid[1, 1])
    ax5.set_title("Warped Pred patch")
    if pred_quad is not None and cv2 is not None:
        pred_patch = warp_plate(img, pred_quad, out_wh=(208, 64))
        ax5.imshow(pred_patch)
    else:
        ax5.text(0.5,0.5,"(no Pred or no OpenCV)", ha='center', va='center')
    ax5.axis("off")

    # (6) Raw plate prob grid (Hf×Wf) with points in (j,i) coordinates
    ax6 = fig.add_subplot(grid[1, 2])
    ax6.set_title("plate prob grid (Hf×Wf)")
    if plate_prob is not None:
        ax6.imshow(plate_prob, interpolation='nearest', origin='upper')
        if argmax_ij is not None:
            ax6.plot(argmax_ij[1], argmax_ij[0], 'yo', markersize=6)
        if gt_ij is not None:
            ax6.plot(gt_ij[1], gt_ij[0], 'bo', markersize=6)
        ax6.set_xlabel('Wf (j)'); ax6.set_ylabel('Hf (i)')
    else:
        ax6.text(0.5,0.5,"(no prob)", ha='center', va='center')
    ax6.axis("off")

    for a in fig.axes: a.axis("off")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"sample_{idx:04d}.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")

# --------------------- Batch/model summaries ---------------------
def maybe_model_forward(batch_images: torch.Tensor, weights_path: Optional[str]):
    model = get_model( weights_path)
    if model is None:
        print("[WARN] No model to run forward on.")
        return
    model.eval()
    with torch.no_grad():
        try:
            out = model(batch_images.to(_DEVICE).float())
        except Exception as e:
            print(f"[WARN] forward() failed: {e}")
            traceback.print_exc()
            return

    stats = []
    if isinstance(out, dict):
        for k, v in out.items():
            if isinstance(v, torch.Tensor): stats.append(summarize_tensor(k, v))
    elif isinstance(out, (list, tuple)):
        for i, v in enumerate(out):
            if isinstance(v, torch.Tensor): stats.append(summarize_tensor(f"out[{i}]", v))
    elif isinstance(out, torch.Tensor):
        stats.append(summarize_tensor("out", out))

    if stats:
        print("\n[MODEL OUTPUT SHAPES/RANGES]")
        print_table(stats)
    else:
        print("[INFO] Model produced no tensor outputs to summarize.]")

# --------------------- Main ---------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=r"D:\THESIS\Dr.Zimmer\code\Nofair_wpod_pytorch\Dataset\thi-dataset\filter\Day\Day0102_test")
    ap.add_argument("--ann-file",  type=str, default=r"D:\THESIS\Dr.Zimmer\code\Nofair_wpod_pytorch\Dataset\thi-dataset\filter\Day\day0102_test_annotations")
    ap.add_argument("--dataset-backend", choices=["json","txt"], default=DEFAULT_DATASET_BACKEND)
    ap.add_argument("--dim", type=int, default=320, help="fallback DIM if config missing")
    ap.add_argument("--num-samples", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--out-dir", type=str, default="debug_inspect")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--weights", type=str, default=r"D:\THESIS\Dr.Zimmer\code\Nofair_wpod_pytorch\nofair_iwpod\checkpoints_refactored\wpodnet.pth")
    # plate channel and coord handling
    ap.add_argument("--plate-ch", type=int, default=0, help="Index of plate channel in logits (0 if [plate,bg])")
    ap.add_argument("--swap-xy", action="store_true", help="Treat loaded keypoints as (y,x) and swap for drawing")
    # NEW: pick decode location
    ap.add_argument("--pick", choices=["argmax","gt"], default="argmax",
                    help="Decode corners at the predicted argmax cell or the GT-positive cell")
    # augmentation toggle
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--augment", dest="augment", action="store_true", help="Enable input augmentation")
    g.add_argument("--no-augment", dest="augment", action="store_false", help="Disable input augmentation")
    ap.set_defaults(augment=True)
    args = ap.parse_args()

    np.random.seed(args.seed); torch.manual_seed(args.seed)

    # set globals for visualization/decoding
    global PLATE_CH, SWAP_XY, PICK_MODE
    PLATE_CH  = args.plate_ch
    SWAP_XY   = args.swap_xy
    PICK_MODE = args.pick

    # import config for stride/dim
    try:
        cfg = __import__(MODULE_CONFIG, fromlist=['*'])
    except Exception as e:
        print(f"[WARN] Could not import config: {e}")
        cfg = None

    ds = build_dataset(args, cfg)
    print(f"[INFO] Dataset length: {len(ds)}")

    # stride for grid overlay
    _, stride = get_dim_stride_from_config(cfg, fallback_dim=args.dim, fallback_stride=16)

    # Visualize samples
    out_samples = Path(args.out_dir) / "samples"
    ns = min(args.num_samples, len(ds))
    for i in range(ns):
        try:
            sample = ds[i]
        except Exception as e:
            print(f"[ERROR] __getitem__ failed at {i}: {e}")
            traceback.print_exc(); break

        # per-sample stats
        stats = []
        for k, v in sample.items():
            if isinstance(v, torch.Tensor):
                stats.append(summarize_tensor(k, v))
        print(f"\n[SAMPLE {i}]")
        print_table(stats)

        visualize_sample(i, sample, out_dir=out_samples, stride=stride, render_plate_prob=True, weights_path=args.weights)

    # Batch sanity
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    try:
        batch = next(iter(loader))
    except Exception as e:
        print(f"[ERROR] DataLoader failed: {e}")
        traceback.print_exc(); sys.exit(1)

    if isinstance(batch, dict):
        bstats = [summarize_tensor(k, v) for k, v in batch.items() if isinstance(v, torch.Tensor)]
    else:
        bstats = []
    print("\n[BATCH TENSORS]")
    print_table(bstats)

    # Optional forward summary on the batch
    if TRY_MODEL_FORWARD:
        x = None
        if isinstance(batch, dict):
            for k in PREFERRED_IMAGE_KEYS:
                if isinstance(batch.get(k), torch.Tensor) and batch[k].ndim==4:
                    x = batch[k]; break
        if x is None:
            print("[WARN] No BCHW image tensor found in batch for forward() test.")
        else:
            maybe_model_forward(x, weights_path=args.weights)

    print("\n[DONE] Visualizations saved under:", str(Path(args.out_dir).resolve()))
    print("      Review the images and the printed shape/range tables for anomalies.")

if __name__ == "__main__":
    main()
