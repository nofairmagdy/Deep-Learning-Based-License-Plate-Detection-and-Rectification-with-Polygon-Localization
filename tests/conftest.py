"""Shared fixtures. API tests use the real pipeline, API, validation, decision and
review code with *fake model backends*, so they need no model files and no Ollama."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.models.ocr_engine import OcrResult, OcrTimeoutError, OcrUnavailableError
from app.models.plate_detector import PlateCandidate
from app.models.vehicle_detector import VehicleBox
from app.pipeline.recognition_pipeline import RecognitionPipeline
from tests.synthetic import scene_with_plate

REVIEW_AUTH = ("reviewer", "test-password")
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


@dataclass
class FakePlateDetector:
    """Returns pre-set quadrilaterals instead of running WPOD-Net."""

    quads: list[np.ndarray] = field(default_factory=list)
    score: float = 0.99
    calls: int = 0

    class backend:  # noqa: N801 - mimics PlateDetector.backend.name
        name = "fake"

    def detect(self, image_rgb: np.ndarray, max_plates: int = 1) -> list[PlateCandidate]:
        self.calls += 1
        return [PlateCandidate(q.astype(np.float32), self.score, (0, 0)) for q in self.quads[:max_plates]]


@dataclass
class FakeVehicleDetector:
    boxes: list[VehicleBox] = field(default_factory=list)

    def detect(self, image_rgb: np.ndarray) -> list[VehicleBox]:
        return list(self.boxes)


@dataclass
class FakeOcr:
    """Scripted OCR results; one entry is consumed per call, the last one repeats."""

    results: list = field(default_factory=lambda: [OcrResult("IN-AB 1234", 0.97, 0.97, 0.99)])
    name: str = "fake"
    calls: int = 0
    healthy: bool = True

    async def read(self, plate_rgb: np.ndarray) -> OcrResult:
        item = self.results[min(self.calls, len(self.results) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return item

    async def health(self) -> dict:
        return {"reachable": self.healthy, "model_available": self.healthy}

    async def aclose(self) -> None:
        return None


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        log_level="WARNING",
        log_json=False,
        database_url=f"sqlite:///{tmp_path / 'alpr.db'}",
        storage_dir=tmp_path / "images",
        review_password=REVIEW_AUTH[1],
        vehicle_detection_enabled=True,
        max_plates_per_vehicle=2,
        wpod_onnx_path=tmp_path / "missing.onnx",
        yolo_onnx_path=tmp_path / "missing-yolo.onnx",
    )


@pytest.fixture
def scene():
    """(RGB image 640x480, plate quad)."""
    return scene_with_plate("IN AB 1234")


@pytest.fixture
def make_client(settings):
    """Factory: build a TestClient around the real pipeline with fake models."""
    clients = []

    def _make(quads, ocr: FakeOcr | None = None, vehicles: list[VehicleBox] | None = None, **overrides):
        s = settings.model_copy(update=overrides)
        plate = FakePlateDetector(list(quads))
        vehicle = FakeVehicleDetector(vehicles if vehicles is not None else [VehicleBox(0, 0, 640, 480, 0.9, 2)])
        ocr = ocr or FakeOcr()
        pipeline = RecognitionPipeline(s, plate, ocr, vehicle)
        client = TestClient(create_app(s, pipeline=pipeline, ocr=ocr))
        client.__enter__()
        clients.append(client)
        return client

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


def png_bytes(image_rgb: np.ndarray) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


def jpg_bytes(image_rgb: np.ndarray) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


def ocr(text: str, confidence: float | None) -> OcrResult:
    return OcrResult(
        text=text,
        confidence=confidence,
        min_token_confidence=confidence,
        mean_token_confidence=confidence,
        readable=bool(text),
    )


__all__ = [
    "FakeOcr",
    "FakePlateDetector",
    "FakeVehicleDetector",
    "OcrTimeoutError",
    "OcrUnavailableError",
    "REVIEW_AUTH",
    "MODELS_DIR",
    "jpg_bytes",
    "ocr",
    "png_bytes",
]
