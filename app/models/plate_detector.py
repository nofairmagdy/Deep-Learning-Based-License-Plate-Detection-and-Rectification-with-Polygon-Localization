"""WPOD-Net plate detector with two interchangeable backends.

* ``OnnxPlateBackend``  – ONNX Runtime, the default for serving (no PyTorch needed).
* ``TorchPlateBackend`` – the original thesis model (``research/model_fpn_str8.py``),
  kept as reference and fallback. PyTorch is imported lazily.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from app.pipeline import geometry as geo


class ModelUnavailableError(RuntimeError):
    """Raised when a model file is missing or a backend cannot be initialised."""


class PlateBackend(Protocol):
    name: str

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x: (B,3,D,D) float32 -> logits (B,2,Hf,Wf), affines (B,6,Hf,Wf)."""


class OnnxPlateBackend:
    name = "onnxruntime"

    def __init__(self, path: Path, intra_op_threads: int = 0) -> None:
        if not Path(path).is_file():
            raise ModelUnavailableError(f"WPOD-Net ONNX file not found: {path}")
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if intra_op_threads > 0:
            opts.intra_op_num_threads = intra_op_threads
        try:
            self._session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        except Exception as exc:  # corrupt file, opset mismatch, ...
            raise ModelUnavailableError(f"could not load {path}: {exc}") from exc
        self._input = self._session.get_inputs()[0].name

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, affines = self._session.run(None, {self._input: x})
        return logits, affines


class TorchPlateBackend:
    name = "torch"

    def __init__(self, weights: Path) -> None:
        if not Path(weights).is_file():
            raise ModelUnavailableError(f"WPOD-Net checkpoint not found: {weights}")
        try:
            import torch

            self._model = load_torch_wpod(weights)
        except ImportError as exc:
            raise ModelUnavailableError(f"PyTorch backend requested but not importable: {exc}") from exc
        self._torch = torch

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with self._torch.no_grad():
            logits, affines = self._model(self._torch.from_numpy(x))
        return logits.numpy(), affines.numpy()


def load_torch_wpod(weights: Path):
    """Load a thesis checkpoint strictly into the FPN stride-8 model (CPU, eval mode).

    ``weights_only=True`` so a checkpoint cannot execute code when loaded."""
    import torch

    from research.model_fpn_str8 import WPODNet

    ckpt = torch.load(str(weights), map_location="cpu", weights_only=True)
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model = WPODNet()
    model.load_state_dict(state, strict=True)
    return model.eval()


@dataclass(frozen=True)
class PlateCandidate:
    quad: np.ndarray  # (4,2) float32 in the coordinates of the image passed to detect()
    score: float
    cell: tuple[int, int]
    corner_order_shift: int = 0  # 0 = network order was already TL,TR,BR,BL


class PlateDetector:
    def __init__(
        self,
        backend: PlateBackend,
        input_dim: int = 208,
        stride: int = 8,
        plate_channel: int = 0,
        det_threshold: float = 0.5,
        topk: int = 20,
        nms_iou: float = 0.3,
        clamp: geo.ClampMode = "loss",
    ) -> None:
        self.backend = backend
        self.input_dim = input_dim
        self.stride = stride
        self.plate_channel = plate_channel
        self.det_threshold = det_threshold
        self.topk = topk
        self.nms_iou = nms_iou
        self.clamp = clamp

    def detect(self, image_rgb: np.ndarray, max_plates: int = 1) -> list[PlateCandidate]:
        """Return up to ``max_plates`` plates, best first. Empty list = no plate above threshold."""
        canvas, scale = geo.letterbox_top_left(image_rgb, self.input_dim)
        logits, affines = self.backend.forward(geo.to_model_input(canvas))
        prob = geo.softmax(logits, axis=1)[0, self.plate_channel]
        corners, scores, cells = geo.decode_topk(prob, affines[0], self.stride, self.topk, self.clamp)
        above = scores >= self.det_threshold
        corners, scores, cells = corners[above], scores[above], cells[above]
        if len(scores) == 0:
            return []
        keep = geo.nms_quads(corners, scores, self.nms_iou)[:max_plates]
        out = []
        for i in keep:
            # The affine output does not guarantee a corner order; fix it geometrically
            # so the rectified crop is never rotated or mirrored.
            quad, shift = geo.canonical_corner_order(corners[i] / max(scale, 1e-8))
            out.append(
                PlateCandidate(
                    quad=quad,
                    score=float(scores[i]),
                    cell=(int(cells[i][0]), int(cells[i][1])),
                    corner_order_shift=shift,
                )
            )
        return out
