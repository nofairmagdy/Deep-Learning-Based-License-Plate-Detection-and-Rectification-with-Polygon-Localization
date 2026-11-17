"""FastAPI application factory.

Models are loaded once in the lifespan handler and shared by all requests. If a
model file is missing the application still starts (so /health and /metrics work
and an orchestrator can see why it is unhealthy); /recognize then answers 503.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app import __version__
from app.api.deps import AppState
from app.api.images import UploadError
from app.api.routes import health, recognize, reviews
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, request_id_var
from app.core.metrics import Metrics
from app.database.session import init_db, make_engine
from app.factory import build_ocr_engine, build_plate_detector, build_vehicle_detector
from app.model_store import ModelDownloadError, ensure_model
from app.models.ocr_engine import OcrEngine
from app.models.plate_detector import ModelUnavailableError
from app.pipeline import geometry as geo
from app.pipeline.recognition_pipeline import RecognitionPipeline
from app.services.review_service import ReviewService
from app.services.storage import LocalImageStorage, S3ImageStorage

log = logging.getLogger("alpr.app")
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{8,64}$")


def _load_components(state: AppState, pipeline: RecognitionPipeline | None, ocr: OcrEngine | None) -> None:
    s = state.settings
    state.ocr = ocr or (pipeline.ocr if pipeline else build_ocr_engine(s))
    if pipeline is not None:
        state.pipeline = pipeline
    else:
        for path, digest in ((s.wpod_onnx_path, s.wpod_onnx_sha256), (s.yolo_onnx_path, s.yolo_onnx_sha256)):
            if s.inference_backend == "onnx" and (path != s.yolo_onnx_path or s.vehicle_detection_enabled):
                try:
                    ensure_model(path, s.model_source, digest)
                except ModelDownloadError as exc:
                    log.error("model_download_failed", extra={"file": path.name, "detail": str(exc)})
        try:
            plate = build_plate_detector(s)
            state.model_info["plate_detector"] = f"wpod-net fpn s8 / {plate.backend.name} / clamp={s.decoder_clamp}"
        except ModelUnavailableError as exc:
            plate = None
            state.model_errors["plate_detector"] = str(exc)
        vehicle = None
        try:
            vehicle = build_vehicle_detector(s)
            if vehicle is not None:
                state.model_info["vehicle_detector"] = f"{s.yolo_onnx_path.name} / onnxruntime"
        except ModelUnavailableError as exc:
            # Vehicle detection is an optimisation; without it the plate detector sees the whole image.
            state.model_errors["vehicle_detector"] = str(exc)
        if plate is not None:
            state.pipeline = RecognitionPipeline(s, plate, state.ocr, vehicle, state.metrics)
            # First calls into ONNX Runtime and OpenCV (warp, PNG encode) are slow; pay that
            # at startup instead of on the first request.
            warm = np.zeros((64, 64, 3), dtype=np.uint8)
            plate.detect(warm)
            if vehicle is not None:
                vehicle.detect(warm)
            quad = np.array([[8, 8], [56, 10], [56, 30], [8, 28]], dtype=np.float32)
            cv2.imencode(".png", geo.rectify(warm, quad, (96, 24)))
    for name, err in state.model_errors.items():
        log.error("model_unavailable", extra={"component": name, "detail": err})

    try:
        storage = (
            S3ImageStorage(s.s3_bucket, s.s3_prefix) if s.storage_backend == "s3" else LocalImageStorage(s.storage_dir)
        )
        state.review = ReviewService(
            init_db(make_engine(s.effective_database_url)), storage, state.metrics, s.extra_district_code_tuple
        )
        purged = state.review.purge_images(s.image_retention_days)
        if s.storage_backend == "local":
            purged += storage.purge_older_than(s.image_retention_days) if s.image_retention_days else 0
        log.info("review_store_ready", extra={"images_purged": purged})
    except Exception as exc:  # noqa: BLE001 - recognition still works without the review store
        state.model_errors["review_store"] = f"{type(exc).__name__}: {exc}"
        log.exception("review_store_unavailable")


def create_app(
    settings: Settings | None = None, pipeline: RecognitionPipeline | None = None, ocr: OcrEngine | None = None
) -> FastAPI:
    """``pipeline``/``ocr`` can be injected (tests); otherwise they are built from settings."""
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    state = AppState(settings=settings, metrics=Metrics())
    state.request_slots = asyncio.Semaphore(settings.max_concurrent_requests)
    if pipeline is not None and pipeline.metrics is None:
        pipeline.metrics = state.metrics

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await asyncio.to_thread(_load_components, state, pipeline, ocr)
        log.info("startup_complete", extra={"models": state.model_info, "environment": settings.environment})
        yield
        if state.ocr is not None:
            await state.ocr.aclose()

    app = FastAPI(
        title="German ALPR service",
        version=__version__,
        description="Vehicle detection → WPOD-Net plate polygon → rectification → OCR → German format "
        "validation → confidence-based decision with human review.",
        lifespan=lifespan,
    )
    app.state.alpr = state

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        rid = incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
        token = request_id_var.set(rid)
        started = time.perf_counter()
        track = request.url.path == "/recognize"
        if track:
            state.metrics.in_flight.inc()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            if track:
                state.metrics.in_flight.dec()
                state.metrics.requests.labels(status_code=str(status_code)).inc()
            if request.url.path not in ("/health/live", "/metrics"):
                log.info(
                    "request_completed",
                    extra={
                        "method": request.method,
                        "path": request.url.path,
                        "status_code": status_code,
                        "duration_ms": round((time.perf_counter() - started) * 1e3, 1),
                    },
                )
            request_id_var.reset(token)

    def _error(status_code: int, error: str, detail: str, headers: dict | None = None) -> JSONResponse:
        return JSONResponse(
            {"request_id": request_id_var.get(), "error": error, "detail": detail},
            status_code=status_code,
            headers=headers,
        )

    @app.exception_handler(UploadError)
    async def upload_error(_: Request, exc: UploadError) -> JSONResponse:
        log.warning("upload_rejected", extra={"error": exc.error})
        return _error(exc.status_code, exc.error, exc.detail)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        fields = ", ".join(".".join(str(p) for p in e["loc"]) for e in exc.errors())
        return _error(422, "invalid_request", f"invalid or missing fields: {fields}")

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict):
            return _error(exc.status_code, exc.detail.get("error", "error"), exc.detail.get("detail", ""), exc.headers)
        names = {401: "unauthorized", 403: "forbidden", 404: "not_found", 409: "conflict", 503: "unavailable"}
        return _error(exc.status_code, names.get(exc.status_code, "error"), str(exc.detail), exc.headers)

    @app.exception_handler(ModelUnavailableError)
    async def model_error(_: Request, exc: ModelUnavailableError) -> JSONResponse:
        log.error("model_execution_failed", extra={"detail": str(exc)})
        return _error(503, "model_unavailable", "a recognition model is not available")

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled_error", extra={"error_type": type(exc).__name__})
        return _error(500, "internal_error", "unexpected error; quote the request_id when reporting it")

    app.include_router(recognize.router)
    app.include_router(health.router)
    app.include_router(reviews.router)
    return app


def app_factory() -> FastAPI:  # uvicorn app.main:app_factory --factory
    return create_app()
