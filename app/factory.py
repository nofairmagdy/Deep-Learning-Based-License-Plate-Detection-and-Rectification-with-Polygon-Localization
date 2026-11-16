"""Builds model objects from settings. Kept apart from FastAPI so scripts and
benchmarks construct exactly what the API uses."""

from __future__ import annotations

from app.core.config import Settings
from app.models.ocr_engine import DisabledOcrEngine, OcrEngine, OllamaOcrEngine
from app.models.plate_detector import OnnxPlateBackend, PlateDetector, TorchPlateBackend
from app.models.vehicle_detector import VehicleDetector


def build_plate_detector(s: Settings) -> PlateDetector:
    if s.inference_backend == "onnx":
        backend = OnnxPlateBackend(s.wpod_onnx_path, s.ort_intra_op_threads)
    else:
        backend = TorchPlateBackend(s.wpod_torch_weights)
    return PlateDetector(
        backend,
        input_dim=s.wpod_input_dim,
        stride=s.wpod_stride,
        plate_channel=s.wpod_plate_channel,
        det_threshold=s.plate_det_threshold,
        topk=s.plate_topk,
        nms_iou=s.plate_nms_iou,
        clamp=s.decoder_clamp,
    )


def build_vehicle_detector(s: Settings) -> VehicleDetector | None:
    if not s.vehicle_detection_enabled:
        return None
    return VehicleDetector(
        s.yolo_onnx_path,
        imgsz=s.yolo_imgsz,
        conf_threshold=s.yolo_conf_threshold,
        nms_iou=s.yolo_nms_iou,
        class_ids=s.yolo_class_ids,
        intra_op_threads=s.ort_intra_op_threads,
    )


def build_ocr_engine(s: Settings) -> OcrEngine:
    if s.ocr_backend == "disabled":
        return DisabledOcrEngine()
    return OllamaOcrEngine(
        s.ollama_url,
        s.ollama_model,
        timeout_s=s.ocr_timeout_s,
        retries=s.ocr_retries,
        request_logprobs=s.ocr_request_logprobs,
        confidence_metric=s.ocr_confidence_metric,
        keep_alive=s.ocr_keep_alive,
    )
