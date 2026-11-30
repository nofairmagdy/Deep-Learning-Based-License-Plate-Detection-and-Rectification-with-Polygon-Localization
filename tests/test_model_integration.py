"""Tests against the real model files. Skipped automatically when models/ is empty
(e.g. in CI without artifacts). Images are synthetic; see tests/synthetic.py."""

import numpy as np
import pytest

from app.core.config import Settings
from app.factory import build_plate_detector, build_vehicle_detector
from app.models.ocr_engine import DisabledOcrEngine
from app.models.plate_detector import ModelUnavailableError, OnnxPlateBackend, PlateDetector, TorchPlateBackend
from app.pipeline import geometry as geo
from app.pipeline.recognition_pipeline import RecognitionPipeline
from tests.conftest import MODELS_DIR, FakeOcr
from tests.synthetic import scene_with_plate

WPOD_ONNX = MODELS_DIR / "wpod_fpn_s8.onnx"
WPOD_PTH = MODELS_DIR / "wpod_fpn_s8.pth"
YOLO_ONNX = MODELS_DIR / "yolov8n.onnx"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not WPOD_ONNX.is_file(), reason="models/wpod_fpn_s8.onnx missing"),
]


@pytest.fixture(scope="module")
def backend():
    return OnnxPlateBackend(WPOD_ONNX)


def test_missing_model_file_raises_model_unavailable(tmp_path):
    with pytest.raises(ModelUnavailableError):
        OnnxPlateBackend(tmp_path / "nope.onnx")
    (tmp_path / "bad.onnx").write_bytes(b"not an onnx file")
    with pytest.raises(ModelUnavailableError):
        OnnxPlateBackend(tmp_path / "bad.onnx")


def test_onnx_output_shapes(backend):
    logits, aff = backend.forward(np.zeros((1, 3, 208, 208), np.float32))
    assert logits.shape == (1, 2, 26, 26) and aff.shape == (1, 6, 26, 26)


@pytest.mark.parametrize("angle", [0, 8, -8, 15, -15])
def test_detects_and_localises_synthetic_plate(backend, angle):
    img, gt = scene_with_plate(angle_deg=angle, plate_width=220)
    found = PlateDetector(backend, clamp="loss").detect(img)
    assert found and found[0].score > 0.9
    assert geo.polygon_iou(found[0].quad, gt) > 0.75


def test_loss_consistent_clamp_localises_tilted_plates_better_than_thesis_clamp(backend):
    """research/decoding_top_k.py clamps the y-shear term; research/losses.py and
    research/decoding.py clamp the y-scale term. On tilted plates only the latter
    reproduces the polygon."""
    for angle in (15, -15):
        img, gt = scene_with_plate(angle_deg=angle, plate_width=220)
        loss = PlateDetector(backend, clamp="loss").detect(img)[0].quad
        thesis = PlateDetector(backend, clamp="thesis").detect(img)[0].quad
        assert geo.polygon_iou(loss, gt) > 0.75
        assert geo.polygon_iou(loss, gt) >= geo.polygon_iou(thesis, gt)
    img, gt = scene_with_plate(angle_deg=15, plate_width=220)
    assert geo.polygon_iou(PlateDetector(backend, clamp="thesis").detect(img)[0].quad, gt) < 0.5


def test_corners_are_returned_in_canonical_order_even_when_the_network_rotates_them(backend):
    for angle in (0, 15, -15):
        img, gt = scene_with_plate(angle_deg=angle, plate_width=220)
        cand = PlateDetector(backend).detect(img)[0]
        assert np.abs(cand.quad - gt).max() < 20  # corner i matches ground-truth corner i
    assert PlateDetector(backend).detect(scene_with_plate(angle_deg=15, plate_width=220)[0])[0].corner_order_shift != 0


def test_blank_image_has_no_plate(backend):
    assert PlateDetector(backend).detect(np.full((300, 400, 3), 128, np.uint8)) == []


@pytest.mark.torch
@pytest.mark.skipif(not WPOD_PTH.is_file(), reason="models/wpod_fpn_s8.pth missing")
def test_onnx_matches_pytorch_reference(backend):
    pytest.importorskip("torch")
    ref = TorchPlateBackend(WPOD_PTH)
    for seed, angle in enumerate([0, 10, -10]):
        img, _ = scene_with_plate(angle_deg=angle, seed=seed)
        x = geo.to_model_input(geo.letterbox_top_left(img, 208)[0])
        (ol, oa), (tl, ta) = backend.forward(x), ref.forward(x)
        assert np.abs(ol - tl).max() < 1e-3 and np.abs(oa - ta).max() < 1e-3
        a = PlateDetector(backend).detect(img)[0].quad
        b = PlateDetector(ref).detect(img)[0].quad
        assert np.abs(a - b).max() < 0.01  # pixels


@pytest.mark.skipif(not YOLO_ONNX.is_file(), reason="models/yolov8n.onnx missing")
async def test_full_pipeline_with_real_detectors_and_fake_ocr():
    s = Settings(_env_file=None, wpod_onnx_path=WPOD_ONNX, yolo_onnx_path=YOLO_ONNX, log_level="WARNING")
    pipe = RecognitionPipeline(s, build_plate_detector(s), FakeOcr(), build_vehicle_detector(s))
    img, gt = scene_with_plate("IN AB 1234")
    result = await pipe.run(img)
    assert result.plate_detected and result.best.plate_text == "IN AB 1234"
    assert result.best.decision.status.value == "accepted"
    assert geo.polygon_iou(result.best.quad, gt) > 0.75
    assert result.best.rectified.shape[0] == s.rectify_target_height


@pytest.mark.skipif(not YOLO_ONNX.is_file(), reason="models/yolov8n.onnx missing")
def test_vehicle_detector_runs_and_returns_boxes_inside_image():
    s = Settings(_env_file=None, yolo_onnx_path=YOLO_ONNX)
    det = build_vehicle_detector(s)
    for b in det.detect(np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8)):
        assert 0 <= b.x1 < b.x2 <= 640 and 0 <= b.y1 < b.y2 <= 360


async def test_disabled_ocr_yields_rejected_with_reason():
    s = Settings(_env_file=None, wpod_onnx_path=WPOD_ONNX, vehicle_detection_enabled=False, ocr_backend="disabled")
    pipe = RecognitionPipeline(s, build_plate_detector(s), DisabledOcrEngine(), None)
    result = await pipe.run(scene_with_plate()[0])
    assert result.best.decision.reasons[0] == "ocr_unavailable" and result.best.rectification_successful
