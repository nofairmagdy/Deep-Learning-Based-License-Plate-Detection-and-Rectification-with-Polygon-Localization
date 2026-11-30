# dataset_txt.py
from pathlib import Path
from typing import Dict
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data_transformers import make_transforms, build_targets
from config import INPUT_DIM, STRIDE, IMAGENET_MEAN, IMAGENET_STD


def _order_tl_tr_br_bl(pts_xy: np.ndarray) -> np.ndarray:
    """Reorder 4 points in arbitrary order into [TL, TR, BR, BL]."""
    pts = np.asarray(pts_xy, dtype=np.float32)
    idx_y = np.argsort(pts[:, 1])
    top = pts[idx_y[:2]]; bot = pts[idx_y[2:]]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bot[np.argsort(bot[:, 0])]
    return np.stack([tl, tr, br, bl], axis=0).astype(np.float32)

def _read_txt_points_to_pixels(txt_path: Path, img_w: int, img_h: int) -> np.ndarray:
    """
    Accepts 8 numbers x1 y1 x2 y2 x3 y3 x4 y4
    (spaces/commas/newlines). Auto-detects normalized [0..1] vs. pixels.
    Returns (4,2) TL,TR,BR,BL in absolute pixels.
    """
    txt = txt_path.read_text(encoding="utf-8", errors="ignore")
    toks = txt.replace(",", " ").split()
    vals = []
    for t in toks:
        try:
            vals.append(float(t))
            if len(vals) == 8:
                break
        except ValueError:
            pass
    if len(vals) < 8:
        raise ValueError(f"Could not parse 8 coordinates from {txt_path}")
    pts = np.array(vals, dtype=np.float32).reshape(4, 2)  # (x,y)
    # normalized?
    if np.mean(pts <= 1.001) > 0.75:
        pts[:, 0] *= img_w
        pts[:, 1] *= img_h
    return _order_tl_tr_br_bl(pts)

class WPODTxtDataset(Dataset):
    """
    Reads per-image .txt alongside images and returns the training dict.
    """
    def __init__(
        self,
        image_dir,
        dim: int = INPUT_DIM,
        limit: int = None,
        shuffle_data: bool = False,
        augment: bool = True,
        stride: int = STRIDE,
        shrink_alpha: float = 1.0,
        centroid_fallback: bool = False,
    ):
        self.image_dir = Path(image_dir)
        all_images = list(self.image_dir.glob("*.jpg"))
        # keep only those that have a sibling .txt
        self.image_files = [p for p in all_images if p.with_suffix(".txt").exists()]
        if shuffle_data:
            from random import shuffle; shuffle(self.image_files)
        if limit is not None:
            self.image_files = self.image_files[:int(limit)]

        self.dim = dim
        self.stride = stride
        self.shrink_alpha = float(shrink_alpha)
        self.centroid_fallback = bool(centroid_fallback)

        self.transform = make_transforms(dim=self.dim, augment=augment)
        print(f"[INFO] WPODTxtDataset: {len(self.image_files)} images with .txt in {self.image_dir}")

    def __len__(self): return len(self.image_files)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        img_path = self.image_files[idx]
        image = np.array(Image.open(img_path).convert("RGB"))
        h, w = image.shape[:2]
        pts_xy = _read_txt_points_to_pixels(img_path.with_suffix(".txt"), img_w=w, img_h=h)  # (4,2) TL,TR,BR,BL

        t = self.transform(image=image, keypoints=pts_xy.tolist())
        image_tensor = t["image"]                                    # (3,H,W)
        keypoints    = torch.tensor(t["keypoints"], dtype=torch.float32)  # (4,2)

        targets = build_targets(
            keypoints.numpy(),
            (image_tensor.shape[1], image_tensor.shape[2]),
            stride=self.stride,
            shrink_alpha=self.shrink_alpha,
            centroid_fallback=self.centroid_fallback,
        )
        return {
            "image": image_tensor,
            "keypoints": keypoints,
            **targets
        }
