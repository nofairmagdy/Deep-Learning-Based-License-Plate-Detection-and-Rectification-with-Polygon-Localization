"""Application settings. Every value can be overridden with an ``ALPR_``-prefixed
environment variable (or a ``.env`` file); nothing here requires a code change."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ALPR_", env_file=".env", extra="ignore")

    # --- general -----------------------------------------------------------
    environment: str = "local"
    log_level: str = "INFO"
    log_json: bool = True
    # Plate text is personal data in the EU. Off by default; enable only for debugging.
    log_plate_text: bool = False

    # --- plate detector (WPOD-Net) ------------------------------------------
    inference_backend: Literal["onnx", "torch"] = "onnx"
    wpod_onnx_path: Path = Path("models/wpod_fpn_s8.onnx")
    wpod_torch_weights: Path = Path("models/wpod_fpn_s8.pth")
    wpod_input_dim: int = 208
    wpod_stride: int = 8
    wpod_plate_channel: int = 0
    plate_det_threshold: float = Field(0.5, ge=0.0, le=1.0)
    plate_topk: int = Field(20, ge=1)
    plate_nms_iou: float = Field(0.3, ge=0.0, le=1.0)
    max_plates_per_vehicle: int = Field(1, ge=1)
    # "thesis": clamp as research/decoding_top_k.py (x-scale and y-shear >= 0)
    # "loss":   clamp as research/losses.py and research/decoding.py (x-scale and y-scale >= 0)
    # "none":   no clamping
    decoder_clamp: Literal["thesis", "loss", "none"] = "loss"

    # Where to fetch missing model files from at startup: s3://bucket/prefix or https://host/path.
    model_source: str = ""
    wpod_onnx_sha256: str = ""
    yolo_onnx_sha256: str = ""

    # --- vehicle detector (YOLOv8, ONNX) --------------------------------------
    vehicle_detection_enabled: bool = True
    yolo_onnx_path: Path = Path("models/yolov8n.onnx")
    yolo_imgsz: int = 640
    yolo_conf_threshold: float = Field(0.25, ge=0.0, le=1.0)
    yolo_nms_iou: float = Field(0.45, ge=0.0, le=1.0)
    # COCO ids: 2 car, 3 motorcycle, 5 bus, 7 truck
    yolo_classes: str = "2,3,5,7"
    max_vehicles: int = Field(4, ge=1)
    # If no vehicle is found, run the plate detector on the whole image
    # (covers inputs that are already vehicle crops).
    fallback_to_full_image: bool = True
    # If a vehicle box already covers this share of the image, the input is treated as a
    # vehicle crop and searched whole instead of being cropped again.
    vehicle_fills_image_ratio: float = Field(0.6, ge=0.0, le=1.0)

    # --- rectification ---------------------------------------------------------
    # "aspect": output size follows the detected quadrilateral; "fixed": thesis 220x70.
    rectify_mode: Literal["aspect", "fixed"] = "aspect"
    rectify_fixed_width: int = 220
    rectify_fixed_height: int = 70
    rectify_target_height: int = 96
    rectify_min_aspect: float = 1.0
    rectify_max_aspect: float = 6.5

    # --- quality gates ---------------------------------------------------------
    min_plate_height_px: float = 10.0
    min_plate_area_px: float = 150.0
    min_quad_aspect: float = 1.0
    max_quad_aspect: float = 8.0
    # Variance of the Laplacian on the rectified crop; below this the crop is flagged as blurry.
    # Heuristic chosen by inspecting THI test crops (below ~5 nothing is legible); not calibrated against OCR accuracy.
    min_sharpness: float = 5.0
    max_border_touch_corners: int = 1

    # --- OCR ---------------------------------------------------------------------
    ocr_backend: Literal["ollama", "disabled"] = "ollama"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5vl:3b"
    ocr_timeout_s: float = 60.0
    ocr_retries: int = Field(1, ge=0)
    ocr_request_logprobs: bool = True
    ocr_keep_alive: str = "30m"
    # "min": weakest character token; "mean": geometric mean over character tokens.
    ocr_confidence_metric: Literal["min", "mean"] = "min"
    # Comma-separated district codes newer than the bundled list, e.g. "MUC,XYZ".
    extra_district_codes: str = ""

    # --- decision thresholds -------------------------------------------------------
    accept_threshold: float = Field(0.90, ge=0.0, le=1.0)
    review_threshold: float = Field(0.50, ge=0.0, le=1.0)
    # What to do when the OCR backend returns no confidence at all.
    missing_confidence_policy: Literal["review", "reject"] = "review"

    # --- upload limits ---------------------------------------------------------------
    max_upload_bytes: int = 8 * 1024 * 1024
    max_image_pixels: int = 40_000_000
    min_image_side: int = 32

    # --- concurrency -----------------------------------------------------------------
    max_concurrent_requests: int = Field(2, ge=1)
    ort_intra_op_threads: int = Field(0, ge=0)  # 0 = let ONNX Runtime decide

    # --- persistence -------------------------------------------------------------------
    database_url: str = "sqlite:///./data/alpr.db"
    # Alternative to database_url for PostgreSQL (lets the password come from a secret store).
    db_host: str = ""
    db_port: int = 5432
    db_name: str = "alpr"
    db_user: str = "alpr"
    db_password: str = ""
    storage_backend: Literal["local", "s3"] = "local"
    storage_dir: Path = Path("data/images")
    s3_bucket: str = ""
    s3_prefix: str = "review/"
    image_retention_days: int = Field(30, ge=0)
    # Persist every result (not only needs_review). Off by default: data minimisation.
    store_all_results: bool = False
    # Also keep the uploaded image for review records (the rectified crop is always kept).
    store_original_image: bool = False

    # --- review dashboard ----------------------------------------------------------------
    review_username: str = "reviewer"
    review_password: str = ""  # empty = review endpoints disabled

    @model_validator(mode="after")
    def _check_thresholds(self) -> Settings:
        if self.review_threshold > self.accept_threshold:
            raise ValueError("ALPR_REVIEW_THRESHOLD must not exceed ALPR_ACCEPT_THRESHOLD")
        if self.storage_backend == "s3" and not self.s3_bucket:
            raise ValueError("ALPR_S3_BUCKET is required when ALPR_STORAGE_BACKEND=s3")
        return self

    @property
    def effective_database_url(self) -> str:
        if self.db_host:
            from urllib.parse import quote_plus

            return (
                f"postgresql+psycopg://{quote_plus(self.db_user)}:{quote_plus(self.db_password)}"
                f"@{self.db_host}:{self.db_port}/{self.db_name}"
            )
        return self.database_url

    @property
    def extra_district_code_tuple(self) -> tuple[str, ...]:
        return tuple(c.strip().upper() for c in self.extra_district_codes.split(",") if c.strip())

    @property
    def yolo_class_ids(self) -> list[int]:
        return [int(c) for c in self.yolo_classes.split(",") if c.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
