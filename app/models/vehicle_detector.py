"""YOLOv8 vehicle detector running on ONNX Runtime.

The thesis code calls Ultralytics directly (``research/infer_top_k.py``). For
serving, the same network is exported once with ``scripts/export_yolo_onnx.py``
and run here with plain NumPy pre/post-processing, so the API image needs neither
PyTorch nor Ultralytics. ``crop_for_plate_search`` reproduces the thesis crop
heuristic (pad the box, drop the top 10 % where plates do not occur).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.models.plate_detector import ModelUnavailableError


@dataclass(frozen=True)
class VehicleBox:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


def _letterbox_center(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, (left, top)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


class VehicleDetector:
    def __init__(
        self,
        onnx_path: Path,
        imgsz: int = 640,
        conf_threshold: float = 0.25,
        nms_iou: float = 0.45,
        class_ids: list[int] | None = None,
        intra_op_threads: int = 0,
    ) -> None:
        if not Path(onnx_path).is_file():
            raise ModelUnavailableError(f"vehicle detector ONNX file not found: {onnx_path}")
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if intra_op_threads > 0:
            opts.intra_op_num_threads = intra_op_threads
        try:
            self._session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise ModelUnavailableError(f"could not load {onnx_path}: {exc}") from exc
        self._input = self._session.get_inputs()[0].name
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        self.nms_iou = nms_iou
        self.class_ids = class_ids or [2, 3, 5, 7]

    def detect(self, image_rgb: np.ndarray) -> list[VehicleBox]:
        """Vehicles in original-image pixel coordinates, largest area first."""
        h, w = image_rgb.shape[:2]
        lb, r, (padx, pady) = _letterbox_center(image_rgb, self.imgsz)
        x = np.ascontiguousarray(lb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        pred = self._session.run(None, {self._input: x})[0][0].T  # (8400, 4 + num_classes)
        cls_scores = pred[:, 4:][:, self.class_ids]
        best = cls_scores.argmax(axis=1)
        scores = cls_scores[np.arange(len(best)), best]
        mask = scores >= self.conf_threshold
        if not mask.any():
            return []
        p, scores, best = pred[mask, :4], scores[mask], best[mask]
        boxes = np.stack(
            [p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], axis=1
        )
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - padx) / r, 0, w)
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pady) / r, 0, h)
        keep = _nms(boxes, scores, self.nms_iou)  # class-agnostic: a car is one vehicle even if also scored as truck
        out = [VehicleBox(*map(float, boxes[i]), float(scores[i]), int(self.class_ids[best[i]])) for i in keep]
        return sorted(out, key=lambda b: b.area, reverse=True)


def crop_for_plate_search(image: np.ndarray, box: VehicleBox) -> tuple[np.ndarray, tuple[int, int]]:
    """Thesis crop heuristic: pad 10 % horizontally, extend 20 % below, cut the top 10 %."""
    h_img, w_img = image.shape[:2]
    w, h = box.x2 - box.x1, box.y2 - box.y1
    pad_x, pad_y = 0.10 * w, 0.20 * h
    x1 = max(0, int(box.x1 - pad_x))
    y1 = max(0, int(box.y1 + 0.30 * h - pad_y))
    x2 = min(w_img, int(box.x2 + pad_x))
    y2 = min(h_img, int(box.y2 + pad_y))
    return image[y1:y2, x1:x2], (x1, y1)
