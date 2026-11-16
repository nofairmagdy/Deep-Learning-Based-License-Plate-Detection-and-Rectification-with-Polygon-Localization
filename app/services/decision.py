"""Turns OCR confidence, validation and image-quality signals into one of three
statuses. Thresholds come from settings, so they can be tuned without code changes.

accepted      confidence >= accept threshold, format valid, nothing suspicious
needs_review  everything in between: medium confidence, ambiguity, unknown district,
              quality warnings, missing confidence (policy), invalid format with
              usable confidence
rejected      no usable reading: confidence below the review threshold, OCR could
              not read the plate, or OCR failed
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from app.services.validation import ValidationResult


class Status(str, Enum):
    ACCEPTED = "accepted"
    NEEDS_REVIEW = "needs_review"
    REJECTED = "rejected"


@dataclass
class Decision:
    status: Status
    reasons: list[str] = field(default_factory=list)


def decide(
    *,
    ocr_confidence: float | None,
    validation: ValidationResult | None,
    quality_flags: list[str],
    accept_threshold: float,
    review_threshold: float,
    missing_confidence_policy: str = "review",
) -> Decision:
    if validation is None or not validation.normalized:
        return Decision(Status.REJECTED, ["no_text"])

    reasons: list[str] = []
    if ocr_confidence is None:
        if missing_confidence_policy == "reject":
            return Decision(Status.REJECTED, ["confidence_unavailable"])
        reasons.append("confidence_unavailable")
    elif ocr_confidence < review_threshold:
        return Decision(Status.REJECTED, ["low_confidence"])
    elif ocr_confidence < accept_threshold:
        reasons.append("medium_confidence")

    if not validation.format_valid:
        reasons.append("invalid_format")
    reasons.extend(
        f
        for f in validation.flags
        if f
        in {
            "unknown_district",
            "ambiguous_segmentation",
            "suspicious_letter_combination",
            "special_format",
            "country_code_removed",
            "separator_ignored",
            "correction_suggested",
        }
    )
    reasons.extend(quality_flags)

    reasons = list(dict.fromkeys(reasons))
    return Decision(Status.ACCEPTED if not reasons else Status.NEEDS_REVIEW, reasons)
