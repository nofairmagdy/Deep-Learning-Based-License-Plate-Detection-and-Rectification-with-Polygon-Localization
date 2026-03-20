# data_transforms.py
import cv2
from typing import Dict, Tuple
from pathlib import Path
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from shapely.geometry import Point, Polygon
from config import STRIDE, INPUT_DIM, IMAGENET_MEAN, IMAGENET_STD, shrink_alpha


# this function uses 
# A.LongestMaxSize(max_size=dim) .
# Then to a square A.PadIfNeeded(min_height=dim, min_width=dim, ...).  

def make_transforms(dim: int = INPUT_DIM, augment: bool = True) -> A.Compose:
    """
    Option A:
    - Resize so the LONGER side becomes `dim` (LongestMaxSize)
    - Then pad to a square `dim x dim`, with padding placed to the RIGHT/BOTTOM
      by anchoring the content at the TOP-LEFT (position='top_left').
    - Optional augs
    - Normalize (ImageNet) + ToTensorV2
    """
       # ...existing code...
    import inspect
    
    # safe cv2 constants fallback so both linters and runtime work without opencv installed
    try:
        import cv2
        INTER_LINEAR = cv2.INTER_LINEAR
        BORDER_CONSTANT = cv2.BORDER_CONSTANT
    except Exception:
        INTER_LINEAR = 1  # cv2.INTER_LINEAR fallback
        BORDER_CONSTANT = 0  # cv2.BORDER_CONSTANT fallback
    
    # detect which kwarg pad arg name the installed albumentations expects
    _pad_kw = {}
    sig = inspect.signature(A.PadIfNeeded.__init__)
    if "value" in sig.parameters:
        _pad_kw["value"] = (0, 0, 0)
    elif "pad_value" in sig.parameters:
        _pad_kw["pad_value"] = (0, 0, 0)
    elif "border_value" in sig.parameters:
        _pad_kw["border_value"] = (0, 0, 0)
    else:
        # final fallback — no kw, rely on positional args (less ideal)
        _pad_kw["value"] = (0, 0, 0)
    
    t = [
        A.LongestMaxSize(max_size=dim, interpolation=INTER_LINEAR),
        A.PadIfNeeded(
            min_height=dim,
            min_width=dim,
            border_mode=BORDER_CONSTANT,  # opencv border constant or fallback
            position="top_left",
            **_pad_kw,
        ),
    ]
    # ...existing code...

    # if augment:
    #     t += [A.Resize(height=INPUT_DIM, width=INPUT_DIM, interpolation=cv2.INTER_LINEAR),
    #         # Keep aug ranges modest to avoid invalidating keypoints
    #         A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, border_value=(0, 0, 0), p=0.5),
    #         A.Perspective(scale=(0.05, 0.10), p=0.5),
    #         A.RandomBrightnessContrast(p=0.5),
    #         A.MotionBlur(p=0.2),
    #     ]

    # ...existing code...
    import inspect
    
    # safe cv2 constants fallbacks for linters / stubs that don't provide members
    try:
        import cv2
        INTER_LINEAR = cv2.INTER_LINEAR
        BORDER_CONSTANT = cv2.BORDER_CONSTANT
    except Exception:
        INTER_LINEAR = 1  # cv2.INTER_LINEAR
        BORDER_CONSTANT = 0  # cv2.BORDER_CONSTANT
    
    # choose the right border kw name accepted by your albumentations version
    _rotate_border_kw = {}
    sig = inspect.signature(A.Rotate.__init__)
    if "value" in sig.parameters:
        _rotate_border_kw["value"] = (0, 0, 0)
    elif "border_value" in sig.parameters:
        _rotate_border_kw["border_value"] = (0, 0, 0)
    elif "pad_value" in sig.parameters:
        _rotate_border_kw["pad_value"] = (0, 0, 0)
    
    if augment:
        t += [
            # use INTER_LINEAR constant or fallback integer
            A.Resize(height=INPUT_DIM, width=INPUT_DIM, interpolation=INTER_LINEAR),
    
            # use the kw detected above
            A.Rotate(limit=8, border_mode=BORDER_CONSTANT, p=0.35, **_rotate_border_kw),
            A.Perspective(scale=(0.02, 0.05), p=0.30),
    
            A.RandomBrightnessContrast(brightness_limit=0.08, contrast_limit=0.08, p=0.30),
            A.CLAHE(clip_limit=2.0, tile_grid_size=(4,4), p=0.25),
            A.MotionBlur(blur_limit=3, p=0.10),
    
            # Use GaussNoise which is supported in most albumentations versions
            A.GaussNoise(var_limit=(5.0, 15.0), p=0.15),
        ]
    # ...existing code...


    t += [
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ]

    return A.Compose(
        t,
        keypoint_params=A.KeypointParams(format='xy', remove_invisible=False)
    )



# this function Uses A.SmallestMaxSize(max_size=dim) (you literally have SmallestMaxSize in that file).
# Then A.PadIfNeeded(min_height=dim, min_width=dim, ...).
# What this means in practice:
# The shorter side is scaled up to dim. The longer side becomes >= dim.
# Often no padding happens, so the tensor height/width can be non-square (e.g., 320×516).

# def make_transforms(dim: int = INPUT_DIM, augment: bool = True) -> A.Compose:
#     """
#     Aspect-ratio preserving resize on the shorter side + pad to square,
#     optional geometric/photometric augs, then Normalize+ToTensorV2.
#     """
#     t = [
#         A.SmallestMaxSize(dim),
#         A.PadIfNeeded(min_height=dim, min_width=dim, border_mode=0),
#     ]
#     if augment:
#         t += [
#             A.Rotate(limit=15, p=0.5),
#             A.Perspective(scale=(0.05, 0.10), p=0.5),
#             A.RandomBrightnessContrast(p=0.5),
#             A.MotionBlur(p=0.2),
#         ]
#     t += [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]
#     return A.Compose(t, keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))


def shrink_polygon_xy(pts_xy: np.ndarray, alpha: float) -> np.ndarray:
    """Optionally shrink polygon toward centroid (alpha<=1)."""
    if alpha >= 0.999:
        return pts_xy
    c = pts_xy.mean(axis=0, keepdims=True)
    return (c + alpha * (pts_xy - c)).astype(np.float32)

def build_targets(
    keypoints_xy: np.ndarray,  # (4,2) in canvas/image coords [TL,TR,BR,BL]
    img_hw: Tuple[int, int],   # (H_img, W_img)
    stride: int = STRIDE,
    shrink_alpha: float = shrink_alpha,
    centroid_fallback: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Build obj_mask, y_true_corners (4,2,Hf,Wf), y_true_cls (2,Hf,Wf)
    to match the training loop. Mirrors your current logic. 
    """
    H_img, W_img = img_hw
    Hf, Wf = H_img // stride, W_img // stride

    poly_pts = keypoints_xy.astype(np.float32)              # (4,2)
    poly_pts_shrunk = shrink_polygon_xy(poly_pts, shrink_alpha)
    poly = Polygon(poly_pts_shrunk.tolist())

    obj_mask       = torch.zeros(Hf, Wf, dtype=torch.float32)
    y_true_corners = torch.zeros(4, 2, Hf, Wf, dtype=torch.float32)

    for i in range(Hf):
        cy = (i + 0.5) * stride
        for j in range(Wf):
            cx = (j + 0.5) * stride
            if poly.contains(Point(cx, cy)):
                obj_mask[i, j] = 1.0
                for k, (xk, yk) in enumerate(poly_pts.tolist()):
                    y_true_corners[k, 0, i, j] = (xk - cx) / stride
                    y_true_corners[k, 1, i, j] = (yk - cy) / stride

    if centroid_fallback and obj_mask.sum() == 0:
        cx, cy = poly_pts.mean(axis=0)
        j = int(np.clip(cx / stride, 0, Wf - 1))
        i = int(np.clip(cy / stride, 0, Hf - 1))
        obj_mask[i, j] = 1.0
        cx_cell = (j + 0.5) * stride; cy_cell = (i + 0.5) * stride
        for k, (xk, yk) in enumerate(poly_pts.tolist()):
            y_true_corners[k, 0, i, j] = (xk - cx_cell) / stride
            y_true_corners[k, 1, i, j] = (yk - cy_cell) / stride

    # # 1) Compute centroid of polygon
    # poly_pts = keypoints_xy.astype(np.float32)
    # cx, cy = poly_pts[:, 0].mean(), poly_pts[:, 1].mean()

    # # 2) Convert centroid to feature-map cell indices
    # j = int(cx // stride)
    # i = int(cy // stride)

    # # clamp to valid bounds
    # i = max(0, min(Hf - 1, i))
    # j = max(0, min(Wf - 1, j))

    # # 3) Mark that single cell as positive
    # obj_mask = torch.zeros(Hf, Wf, dtype=torch.float32)
    # obj_mask[i, j] = 1.0

    # # 4) Compute corner offsets (same as your preprocess.py implementation)
    # y_true_corners = torch.zeros(4, 2, Hf, Wf, dtype=torch.float32)

    # cell_cx = (j + 0.5) * stride
    # cell_cy = (i + 0.5) * stride

    # for k, (xk, yk) in enumerate(poly_pts.tolist()):
    #     y_true_corners[k, 0, i, j] = (xk - cell_cx) / stride
    #     y_true_corners[k, 1, i, j] = (yk - cell_cy) / stride

    # y_true_cls = torch.stack([obj_mask, 1.0 - obj_mask], dim=0)
    y_true_cls = torch.stack([obj_mask, 1.0 - obj_mask], dim=0)  # (2,Hf,Wf)
    return {
        "y_true_cls": y_true_cls,
        "y_true_corners": y_true_corners,
        "obj_mask": obj_mask,
    }
