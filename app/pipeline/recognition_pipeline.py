"""End-to-end recognition: vehicle detection -> plate detection -> polygon decoding
-> quality gates -> rectification -> OCR -> German format validation -> decision.

CPU-bound stages run in a worker thread; OCR is an async HTTP call. The pipeline
never raises for "nothing found" situations; those are reported in the result.
Only infrastructure failures of the detectors raise (``ModelUnavailableError``).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

import numpy as np

from app.core.config import Settings
from app.core.metrics import Metrics
from app.models.ocr_engine import OcrEngine, OcrError, OcrResult, OcrTimeoutError, OcrUnavailableError
from app.models.plate_detector import PlateDetector
from app.models.vehicle_detector import VehicleBox, VehicleDetector, crop_for_plate_search
from app.pipeline import geometry as geo
from app.services.decision import Decision, Status, decide
from app.services.validation import ValidationResult, validate_plate

log = logging.getLogger("alpr.pipeline")


@dataclass
class PlateResult:
    vehicle_index: int | None
    vehicle_box: VehicleBox | None
    quad: np.ndarray
    detection_score: float
    rectification_successful: bool
    rectified: np.ndarray | None = None
    quality: dict = field(default_factory=dict)
    quality_flags: list[str] = field(default_factory=list)
    ocr: OcrResult | None = None
    ocr_error: str | None = None
    validation: ValidationResult | None = None
    decision: Decision = field(default_factory=lambda: Decision(Status.REJECTED, ["not_processed"]))

    @property
    def ocr_successful(self) -> bool:
        return self.ocr is not None and self.ocr.readable

    @property
    def plate_text(self) -> str | None:
        if self.validation and self.validation.canonical:
            return self.validation.canonical
        if self.validation and self.validation.normalized:
            return self.validation.normalized
        return None


@dataclass
class PipelineResult:
    image_width: int
    image_height: int
    vehicles: list[VehicleBox] = field(default_factory=list)
    plates: list[PlateResult] = field(default_factory=list)
    used_full_image: bool = False
    warnings: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def vehicle_detected(self) -> bool:
        return bool(self.vehicles)

    @property
    def plate_detected(self) -> bool:
        return bool(self.plates)

    @property
    def best(self) -> PlateResult | None:
        """Plate reported at the top level: best status first, then detection score."""
        if not self.plates:
            return None
        rank = {Status.ACCEPTED: 0, Status.NEEDS_REVIEW: 1, Status.REJECTED: 2}
        return min(self.plates, key=lambda p: (rank[p.decision.status], -p.detection_score))


class RecognitionPipeline:
    def __init__(
        self,
        settings: Settings,
        plate_detector: PlateDetector,
        ocr_engine: OcrEngine,
        vehicle_detector: VehicleDetector | None = None,
        metrics: Metrics | None = None,
    ) -> None:
        self.s = settings
        self.plate_detector = plate_detector
        self.vehicle_detector = vehicle_detector
        self.ocr = ocr_engine
        self.metrics = metrics

    # ------------------------------------------------------------------ helpers
    def _stage_done(self, result: PipelineResult, stage: str, started: float) -> None:
        seconds = time.perf_counter() - started
        result.timings_ms[stage] = round(result.timings_ms.get(stage, 0.0) + seconds * 1e3, 3)
        if self.metrics:
            self.metrics.observe_stage(stage, seconds)
        log.info("stage_completed", extra={"stage": stage, "duration_ms": round(seconds * 1e3, 2)})

    def _fail(self, stage: str, reason: str) -> None:
        if self.metrics:
            self.metrics.stage_failures.labels(stage=stage, reason=reason).inc()
        log.warning("stage_failed", extra={"stage": stage, "reason": reason})

    def _check_quad(self, quad: np.ndarray, width: int, height: int) -> tuple[bool, dict, list[str]]:
        """Geometric plausibility. Returns (usable, measurements, soft warning flags)."""
        flags: list[str] = []
        w, h = geo.quad_side_lengths(quad)
        area = geo.quad_area(quad)
        aspect = w / max(h, 1e-6)
        outside = int(
            np.sum((quad[:, 0] < 0) | (quad[:, 1] < 0) | (quad[:, 0] > width - 1) | (quad[:, 1] > height - 1))
        )
        info = {
            "width_px": round(w, 1),
            "height_px": round(h, 1),
            "area_px": round(area, 1),
            "aspect_ratio": round(aspect, 2),
            "corners_outside_image": outside,
        }
        if not np.all(np.isfinite(quad)) or not geo.is_convex(quad) or area <= 0:
            return False, info, ["invalid_polygon"]
        if area < self.s.min_plate_area_px or h < 2 or w < 2:
            return False, info, ["polygon_too_small"]
        if outside > self.s.max_border_touch_corners:
            return False, info, ["plate_outside_image"]
        if outside:
            flags.append("plate_truncated_by_image_border")
        if h < self.s.min_plate_height_px:
            flags.append("low_resolution")
        if not self.s.min_quad_aspect <= aspect <= self.s.max_quad_aspect:
            flags.append("unusual_aspect_ratio")
        return True, info, flags

    # ------------------------------------------------------------- CPU stages
    def detect_and_rectify(self, image_rgb: np.ndarray) -> PipelineResult:
        """Synchronous part of the pipeline (no OCR). Safe to call from a worker thread."""
        h_img, w_img = image_rgb.shape[:2]
        result = PipelineResult(image_width=w_img, image_height=h_img)

        regions: list[tuple[int | None, VehicleBox | None, np.ndarray, tuple[int, int]]] = []
        if self.vehicle_detector is not None:
            t = time.perf_counter()
            result.vehicles = self.vehicle_detector.detect(image_rgb)[: self.s.max_vehicles]
            self._stage_done(result, "vehicle_detection", t)
            for idx, box in enumerate(result.vehicles):
                if box.area >= self.s.vehicle_fills_image_ratio * w_img * h_img:
                    crop, offset = image_rgb, (0, 0)
                else:
                    crop, offset = crop_for_plate_search(image_rgb, box)
                if crop.shape[0] >= 8 and crop.shape[1] >= 8:
                    regions.append((idx, box, crop, offset))
            if not result.vehicles:
                result.warnings.append("no_vehicle_detected")

        t = time.perf_counter()
        found: list[PlateResult] = []
        for idx, box, crop, (ox, oy) in regions:
            for cand in self.plate_detector.detect(crop, self.s.max_plates_per_vehicle):
                quad = cand.quad + np.array([ox, oy], dtype=np.float32)
                found.append(PlateResult(idx, box, quad, cand.score, False))
        if not found and (self.vehicle_detector is None or self.s.fallback_to_full_image):
            # No vehicle, or vehicles without a plate: search the whole image
            # (covers inputs that are already tight vehicle crops).
            result.used_full_image = True
            for cand in self.plate_detector.detect(image_rgb, self.s.max_plates_per_vehicle):
                found.append(PlateResult(None, None, cand.quad, cand.score, False))
        self._stage_done(result, "plate_detection", t)

        # The same plate can be found through two overlapping vehicle boxes.
        found.sort(key=lambda p: p.detection_score, reverse=True)
        unique: list[PlateResult] = []
        for p in found:
            if all(geo.polygon_iou(p.quad, q.quad) < self.s.plate_nms_iou for q in unique):
                unique.append(p)
        if not unique:
            result.warnings.append("no_plate_detected")
            self._fail("plate_detection", "no_plate_detected")
            return result
        if len(unique) > 1:
            result.warnings.append("multiple_plates_detected")

        t = time.perf_counter()
        for p in unique:
            usable, p.quality, p.quality_flags = self._check_quad(p.quad, w_img, h_img)
            if not usable:
                p.decision = Decision(Status.REJECTED, list(p.quality_flags))
                self._fail("rectification", p.quality_flags[0])
                continue
            size = geo.rectify_output_size(
                p.quad,
                self.s.rectify_mode,
                (self.s.rectify_fixed_width, self.s.rectify_fixed_height),
                self.s.rectify_target_height,
                self.s.rectify_min_aspect,
                self.s.rectify_max_aspect,
            )
            try:
                p.rectified = geo.rectify(image_rgb, p.quad, size)
            except Exception:  # cv2.error on degenerate input
                p.decision = Decision(Status.REJECTED, ["rectification_failed"])
                self._fail("rectification", "rectification_failed")
                continue
            p.rectification_successful = True
            p.quality["sharpness"] = round(geo.sharpness(p.rectified), 1)
            if p.quality["sharpness"] < self.s.min_sharpness:
                p.quality_flags.append("blurry")
        self._stage_done(result, "rectification", t)
        result.plates = unique
        return result

    # --------------------------------------------------------------- full run
    async def run(self, image_rgb: np.ndarray) -> PipelineResult:
        started = time.perf_counter()
        result = await asyncio.to_thread(self.detect_and_rectify, image_rgb)

        for p in result.plates:
            if not p.rectification_successful or p.rectified is None:
                continue
            t = time.perf_counter()
            try:
                p.ocr = await self.ocr.read(p.rectified)
            except OcrTimeoutError:
                p.ocr_error = "ocr_timeout"
            except OcrUnavailableError:
                p.ocr_error = "ocr_unavailable"
            except OcrError:
                p.ocr_error = "ocr_failed"
            self._stage_done(result, "ocr", t)
            if p.ocr_error:
                self._fail("ocr", p.ocr_error)
                p.decision = Decision(Status.REJECTED, [p.ocr_error] + p.quality_flags)
                continue
            if not p.ocr.readable:
                self._fail("ocr", "unreadable")
                p.decision = Decision(Status.REJECTED, ["ocr_unreadable"] + p.quality_flags)
                continue

            t = time.perf_counter()
            p.validation = validate_plate(p.ocr.text, self.s.extra_district_code_tuple)
            p.decision = decide(
                ocr_confidence=p.ocr.confidence,
                validation=p.validation,
                quality_flags=p.quality_flags,
                accept_threshold=self.s.accept_threshold,
                review_threshold=self.s.review_threshold,
                missing_confidence_policy=self.s.missing_confidence_policy,
            )
            self._stage_done(result, "validation", t)

        total = time.perf_counter() - started
        result.timings_ms["total"] = round(total * 1e3, 3)
        if self.metrics:
            self.metrics.observe_stage("total", total)
            for p in result.plates:
                self.metrics.results.labels(status=p.decision.status.value).inc()
            if not result.plates:
                self.metrics.results.labels(status="no_plate").inc()
        extra = {
            "plates": len(result.plates),
            "vehicles": len(result.vehicles),
            "statuses": [p.decision.status.value for p in result.plates],
            "duration_ms": result.timings_ms["total"],
        }
        if self.s.log_plate_text:
            extra["plate_texts"] = [p.plate_text for p in result.plates]
        log.info("recognition_completed", extra=extra)
        return result
