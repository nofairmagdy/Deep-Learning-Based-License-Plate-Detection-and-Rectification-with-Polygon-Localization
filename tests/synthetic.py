"""Synthetic test images. No real licence plates are stored in this repository
(plates are personal data); tests draw their own."""

from __future__ import annotations

import cv2
import numpy as np


def draw_plate(text: str = "IN AB 1234", width: int = 260, height: int = 55) -> np.ndarray:
    """A plain EU-style plate: white field, black border, blue band, black text (RGB)."""
    img = np.full((height, width, 3), 245, np.uint8)
    cv2.rectangle(img, (0, 0), (width - 1, height - 1), (20, 20, 20), 2)
    cv2.rectangle(img, (2, 2), (int(width * 0.085), height - 3), (0, 51, 153), -1)
    scale = height / 42.0
    cv2.putText(
        img, text, (int(width * 0.11), int(height * 0.74)), cv2.FONT_HERSHEY_DUPLEX, scale, (15, 15, 15), 2, cv2.LINE_AA
    )
    return img


def scene_with_plate(
    text: str = "IN AB 1234",
    size: tuple[int, int] = (640, 480),
    plate_width: int = 220,
    angle_deg: float = 0.0,
    center: tuple[int, int] | None = None,
    seed: int = 0,
):
    """A grey 'vehicle rear' with one plate. Returns (RGB image, plate quad TL,TR,BR,BL)."""
    w, h = size
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 120, np.uint8)
    img[: h // 3] = (150, 165, 180)
    cv2.rectangle(img, (w // 8, h // 4), (w - w // 8, h - h // 8), (70, 72, 78), -1)
    cv2.rectangle(img, (w // 5, h // 4 + 10), (w - w // 5, h // 2), (40, 44, 52), -1)
    img = np.clip(img.astype(np.int16) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)
    ph = int(round(plate_width * 110 / 520))
    plate = draw_plate(text, plate_width, ph)
    cx, cy = center or (w // 2, int(h * 0.72))
    src = np.array([[0, 0], [plate_width - 1, 0], [plate_width - 1, ph - 1], [0, ph - 1]], np.float32)
    rot = cv2.getRotationMatrix2D((0, 0), -angle_deg, 1.0)
    quad = (src - [plate_width / 2, ph / 2]) @ rot[:, :2].T + [cx, cy]
    m = cv2.getPerspectiveTransform(src, quad.astype(np.float32))
    warped = cv2.warpPerspective(plate, m, (w, h))
    mask = cv2.warpPerspective(np.full((ph, plate_width), 255, np.uint8), m, (w, h))
    img[mask > 127] = warped[mask > 127]
    return img, quad.astype(np.float32)
