"""Pure NumPy/OpenCV geometry for the serving path.

``letterbox_top_left`` and ``decode_topk`` re-implement the thesis code
(``research/infer_top_k.py`` and ``research/decoding_top_k.py``) without PyTorch so
the API image does not need it. ``tests/test_decoder_parity.py`` checks them
against the thesis implementations.
"""
from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
IMAGENET_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)

# Unit square corners in (u, v, 1): TL, TR, BR, BL — same as research BASE_GRID.
BASE_GRID = np.array(
    [[-0.5, -0.5, 1.0], [0.5, -0.5, 1.0], [0.5, 0.5, 1.0], [-0.5, 0.5, 1.0]], dtype=np.float32
)

ClampMode = Literal["thesis", "loss", "none"]


def letterbox_top_left(img: np.ndarray, dim: int) -> tuple[np.ndarray, float]:
    """Resize so the longer side equals ``dim`` and pad right/bottom with zeros."""
    h, w = img.shape[:2]
    scale = dim / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = cv2.copyMakeBorder(resized, 0, dim - nh, 0, dim - nw, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return canvas, scale


def to_model_input(canvas_rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB HxWx3 -> float32 1x3xHxW, ImageNet-normalised."""
    x = canvas_rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def softmax(logits: np.ndarray, axis: int = 1) -> np.ndarray:
    z = logits - logits.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def decode_topk(
    plate_prob: np.ndarray,
    affines: np.ndarray,
    stride: int,
    topk: int = 1,
    clamp: ClampMode = "loss",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode the ``topk`` highest-scoring cells into quadrilaterals.

    Args:
        plate_prob: (Hf, Wf) plate probability map.
        affines: (6, Hf, Wf) with channel order ax, bx, cx, ay, by, cy where
            x = ax*u + bx*v + cx and y = ay*u + by*v + cy (in cells).
        clamp: which affine terms are clamped to >= 0 (see ``Settings.decoder_clamp``).

    Returns:
        corners (K, 4, 2) in canvas pixels [TL, TR, BR, BL], scores (K,), cells (K, 2) as (i, j).
    """
    hf, wf = plate_prob.shape
    k = min(topk, hf * wf)
    flat = plate_prob.reshape(-1)
    order = np.argsort(-flat, kind="stable")[:k]
    ii, jj = np.divmod(order, wf)

    a = affines[:, ii, jj].astype(np.float32).copy()  # (6, K)
    if clamp == "thesis":
        a[0] = np.maximum(a[0], 0.0)
        a[3] = np.maximum(a[3], 0.0)
    elif clamp == "loss":
        a[0] = np.maximum(a[0], 0.0)
        a[4] = np.maximum(a[4], 0.0)
    elif clamp != "none":
        raise ValueError(f"unknown clamp mode: {clamp}")

    dx = BASE_GRID @ a[0:3]  # (4, K)
    dy = BASE_GRID @ a[3:6]
    cx = (jj + 0.5) * stride
    cy = (ii + 0.5) * stride
    corners = np.stack([cx[None] + dx * stride, cy[None] + dy * stride], axis=-1)  # (4, K, 2)
    return corners.transpose(1, 0, 2).astype(np.float32), flat[order].astype(np.float32), np.stack([ii, jj], axis=1)


def canonical_corner_order(quad: np.ndarray) -> tuple[np.ndarray, int]:
    """Reorder four corners to TL, TR, BR, BL using geometry only.

    The network's affine output does not guarantee a corner order: the same
    quadrilateral can come out rotated by one position or mirrored, which would
    rotate or flip the rectified crop. Corners are sorted clockwise around the
    centroid and the cycle is started so that the first edge is the one pointing
    most strongly to the right (the top edge of an upright plate, valid for
    tilts below 45 degrees).

    Returns (ordered quad, shift) where shift is 0 if the input was already
    canonical, 1-3 (position of the top-left corner in the input) for a cyclic
    rotation and -1 if the winding had to be reversed.
    """
    centre = quad.mean(axis=0)
    angles = np.arctan2(quad[:, 1] - centre[1], quad[:, 0] - centre[0])
    order = np.argsort(angles, kind="stable")  # clockwise on screen (y points down)
    pts = quad[order]
    dx = np.roll(pts[:, 0], -1) - pts[:, 0]
    start = int(np.argmax(dx))
    order = np.roll(order, -start)
    if np.array_equal(order, np.arange(4)):
        shift = 0
    elif any(np.array_equal(order, np.roll(np.arange(4), -k)) for k in (1, 2, 3)):
        shift = int(order[0])
    else:
        shift = -1
    return quad[order].astype(np.float32), shift


def quad_area(quad: np.ndarray) -> float:
    """Signed shoelace area; positive for TL,TR,BR,BL order in image coordinates."""
    x, y = quad[:, 0], quad[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def is_convex(quad: np.ndarray) -> bool:
    d = np.roll(quad, -1, axis=0) - quad
    cross = d[:, 0] * np.roll(d[:, 1], -1) - d[:, 1] * np.roll(d[:, 0], -1)
    return bool(np.all(cross > 0) or np.all(cross < 0))


def quad_side_lengths(quad: np.ndarray) -> tuple[float, float]:
    """Mean width (top/bottom edges) and mean height (left/right edges)."""
    tl, tr, br, bl = quad
    width = 0.5 * (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl))
    height = 0.5 * (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr))
    return float(width), float(height)


def polygon_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two quadrilaterals via their convex hulls (same idea as research/metrics.py)."""
    ha = cv2.convexHull(a.reshape(-1, 1, 2).astype(np.float32))
    hb = cv2.convexHull(b.reshape(-1, 1, 2).astype(np.float32))
    area_a, area_b = abs(cv2.contourArea(ha)), abs(cv2.contourArea(hb))
    if area_a <= 0 or area_b <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(ha, hb)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def nms_quads(corners: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy polygon NMS. ``scores`` must be sorted descending. Also suppresses a
    candidate whose centre lies inside an already-kept quadrilateral (neighbouring
    cells of one plate often predict slightly different sizes)."""
    keep: list[int] = []
    for i in range(len(scores)):
        centre = corners[i].mean(axis=0)
        duplicate = False
        for j in keep:
            hull = cv2.convexHull(corners[j].reshape(-1, 1, 2).astype(np.float32))
            if cv2.pointPolygonTest(hull, (float(centre[0]), float(centre[1])), False) >= 0:
                duplicate = True
                break
            if polygon_iou(corners[i], corners[j]) > iou_threshold:
                duplicate = True
                break
        if not duplicate:
            keep.append(i)
    return keep


def rectify_output_size(
    quad: np.ndarray,
    mode: str,
    fixed_wh: tuple[int, int],
    target_height: int,
    min_aspect: float,
    max_aspect: float,
) -> tuple[int, int]:
    if mode == "fixed":
        return fixed_wh
    width, height = quad_side_lengths(quad)
    aspect = float(np.clip(width / max(height, 1e-6), min_aspect, max_aspect))
    return max(8, int(round(target_height * aspect))), target_height


def rectify(image: np.ndarray, quad: np.ndarray, out_wh: tuple[int, int]) -> np.ndarray:
    """Perspective-warp ``quad`` (TL, TR, BR, BL) to an upright ``out_wh`` crop."""
    w, h = out_wh
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(image, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def sharpness(image: np.ndarray) -> float:
    """Variance of the Laplacian of the grey image (higher = sharper)."""
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())
