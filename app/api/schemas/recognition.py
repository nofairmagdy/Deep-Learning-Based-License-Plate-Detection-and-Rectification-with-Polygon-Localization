from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

StatusLiteral = Literal["accepted", "needs_review", "rejected"]


class PipelineFlags(BaseModel):
    vehicle_detected: bool
    plate_detected: bool
    rectification_successful: bool
    ocr_successful: bool


class ValidationInfo(BaseModel):
    normalized: str
    format_valid: bool
    plate_type: str | None = None
    district_code: str | None = None
    district_name: str | None = None
    district_known: bool = False
    ambiguous: bool = False
    alternative_readings: list[str] = Field(default_factory=list)
    seasonal_period: str | None = None
    suggested_correction: str | None = None
    flags: list[str] = Field(default_factory=list)


class PlateInfo(BaseModel):
    plate_index: int
    status: StatusLiteral
    reasons: list[str]
    plate_text: str | None
    ocr_confidence: float | None = Field(None, description="Model token probability; not calibrated.")
    format_valid: bool
    detection_score: float
    polygon: list[list[float]] = Field(description="TL, TR, BR, BL in input-image pixels")
    vehicle_box: list[float] | None = None
    quality: dict
    validation: ValidationInfo | None = None
    pipeline: PipelineFlags
    review_id: int | None = None


class RecognitionResponse(BaseModel):
    request_id: str
    status: StatusLiteral
    plate_text: str | None
    ocr_confidence: float | None
    format_valid: bool
    processing_time_ms: float
    reasons: list[str]
    retryable: bool = Field(description="True when the failure was caused by a temporary backend problem.")
    pipeline: PipelineFlags
    review_id: int | None = None
    plates: list[PlateInfo]
    warnings: list[str]
    timings_ms: dict[str, float]
    image: dict


class ErrorResponse(BaseModel):
    request_id: str
    error: str
    detail: str


class ReviewDecisionRequest(BaseModel):
    action: Literal["approve", "correct", "reject"]
    corrected_text: str | None = Field(None, max_length=32)
    note: str | None = Field(None, max_length=500)


class AuditEntry(BaseModel):
    at: str
    reviewer: str
    action: str
    previous_text: str | None
    new_text: str | None
    note: str | None


class ReviewRecord(BaseModel):
    id: int
    request_id: str
    plate_index: int
    created_at: str
    status: str
    reasons: list[str]
    predicted_text: str | None
    ocr_confidence: float | None
    format_valid: bool
    validation: dict
    quality: dict
    review_state: str | None
    final_text: str | None
    final_format_valid: bool | None
    reviewed_by: str | None
    reviewed_at: str | None
    has_crop: bool
    audit: list[AuditEntry] = Field(default_factory=list)
