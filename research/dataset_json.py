# dataset_json.py
import json
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data_transformers import make_transforms, build_targets
from config import INPUT_DIM, STRIDE, shrink_alpha

def _is_ccpd_format(raw_pts: List[Tuple[float, float]]) -> bool:
    """
    Detect CCPD order [BR, BL, TL, TR] by checking if the first point
    (BR) has the largest x+y sum (your existing heuristic).
    """
    sums = [x + y for x, y in raw_pts]
    return sums[0] == max(sums)  # same as your current function
    # (kept local to avoid cross-file import loops)
    # ref: current wpod_dataset_prep.py
    # CCPD remap → canonical [TL,TR,BR,BL]. 

class WPODJsonDataset(Dataset):
    """
    Reads per-image JSONs with {"points":[[x,y]×4]} and returns
    the same dict keys your training loop expects.
    """
    def __init__(
        self,
        image_dir,
        annotation_dir,
        dim: int = INPUT_DIM,
        limit: int = None,
        shuffle_data: bool = False,
        augment: bool = True,
        stride: int = STRIDE,
        shrink_alpha: float = shrink_alpha,
        centroid_fallback: bool = False,
    ):

        # print(f"[INFO] WPODJsonDataset: {len(self.image_files)} images from {self.image_dir}")
        self.image_dir = Path(image_dir)
        self.annotation_dir = Path(annotation_dir)

        # all images
        all_images = sorted(self.image_dir.glob("*.jpg"))

        # all annotation stems (e.g. Day01.MOV_5230_16)
        ann_stems = {p.stem for p in self.annotation_dir.glob("*.json")}

        # keep only images that have a matching JSON
        self.image_files = [p for p in all_images if p.stem in ann_stems]

        num_dropped = len(all_images) - len(self.image_files)
        if shuffle_data:
            from random import shuffle; shuffle(self.image_files)
        if limit is not None:
            self.image_files = self.image_files[:int(limit)]

        self.dim = dim
        self.stride = stride
        self.shrink_alpha = float(shrink_alpha)
        self.centroid_fallback = bool(centroid_fallback)

        self.transform = make_transforms(dim=self.dim, augment=augment)

        print(f"[INFO] WPODJsonDataset: {len(self.image_files)} images from {self.image_dir}")
        if num_dropped > 0:
            print(f"[WARN] WPODJsonDataset: skipped {num_dropped} images without annotations")



    def __len__(self): return len(self.image_files)

    def _load_points_canonical(self, img_path: Path) -> np.ndarray:
        with open(self.annotation_dir / (img_path.stem + ".json"), encoding="utf-8") as f:
            ann = json.load(f)
        raw_pts = [(float(x), float(y)) for x, y in ann["points"]]
        if _is_ccpd_format(raw_pts):
            # CCPD [BR, BL, TL, TR] → canonical [TL, TR, BR, BL]
            pts = [raw_pts[2], raw_pts[3], raw_pts[0], raw_pts[1]]
        else:
            # assume Labelme already canonical
            pts = raw_pts
        return np.array(pts, dtype=np.float32)  # (4,2)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        img_path = self.image_files[idx]
        image = np.array(Image.open(img_path).convert("RGB"))
        pts_xy = self._load_points_canonical(img_path)  # (4,2)

#        print("Image shape before transform:", image.shape)

        t = self.transform(image=image, keypoints=pts_xy.tolist())
        image_tensor = t["image"]                                    # (3,H,W)
        keypoints    = torch.tensor(t["keypoints"], dtype=torch.float32)  # (4,2)
        targets = build_targets(
            keypoints.numpy(),            # (4,2)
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
