from __future__ import annotations

import asyncio
import logging
import time

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.api.deps import AppState, get_state
from app.api.images import decode_image, read_limited
from app.api.schemas.recognition import ErrorResponse, PipelineFlags, PlateInfo, RecognitionResponse, ValidationInfo
from app.core.logging import request_id_var
from app.pipeline.recognition_pipeline import PipelineResult, PlateResult
from app.services.decision import Status

log = logging.getLogger("alpr.api")
router = APIRouter(tags=["recognition"])

_RETRYABLE = {"ocr_timeout", "ocr_unavailable", "ocr_failed"}


def _plate_info(i: int, p: PlateResult, result: PipelineResult, review_id: int | None) -> PlateInfo:
    v = p.validation
    validation = None
    if v is not None:
        validation = ValidationInfo(
            normalized=v.normalized,
            format_valid=v.format_valid,
            plate_type=v.plate_type,
            district_code=v.district_code,
            district_name=v.district_name,
            district_known=v.district_known,
            ambiguous=v.ambiguous,
            alternative_readings=[r.canonical for r in v.readings[1:]],
            seasonal_period=v.seasonal_period,
            suggested_correction=v.suggested_correction,
            flags=v.flags,
        )
    box = p.vehicle_box
    return PlateInfo(
        plate_index=i,
        status=p.decision.status.value,
        reasons=p.decision.reasons,
        plate_text=p.plate_text,
        ocr_confidence=round(p.ocr.confidence, 4) if p.ocr and p.ocr.confidence is not None else None,
        format_valid=bool(v and v.format_valid),
        detection_score=round(p.detection_score, 4),
        polygon=[[round(float(x), 1), round(float(y), 1)] for x, y in p.quad],
        vehicle_box=[round(box.x1, 1), round(box.y1, 1), round(box.x2, 1), round(box.y2, 1)] if box else None,
        quality={**p.quality, "flags": p.quality_flags},
        validation=validation,
        pipeline=PipelineFlags(
            vehicle_detected=result.vehicle_detected,
            plate_detected=True,
            rectification_successful=p.rectification_successful,
            ocr_successful=p.ocr_successful,
        ),
        review_id=review_id,
    )


@router.post(
    "/recognize",
    response_model=RecognitionResponse,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Recognise the licence plate in an uploaded vehicle image",
)
async def recognize(
    file: UploadFile = File(..., description="JPEG, PNG, WebP or BMP image"), state: AppState = Depends(get_state)
) -> RecognitionResponse:
    started = time.perf_counter()
    s = state.settings
    if state.pipeline is None:
        raise HTTPException(
            503,
            detail={
                "error": "model_unavailable",
                "detail": "; ".join(state.model_errors.values()) or "models not loaded",
            },
        )

    data = await read_limited(file, s.max_upload_bytes)
    image, ext = await asyncio.to_thread(decode_image, data, s.max_image_pixels, s.min_image_side)

    async with state.request_slots:
        result = await state.pipeline.run(image)

    request_id = request_id_var.get()
    review_ids: list[int | None] = []
    for i, p in enumerate(result.plates):
        rid = None
        store = state.review is not None and (p.decision.status is Status.NEEDS_REVIEW or s.store_all_results)
        if store:
            try:
                original = data if s.store_original_image and ext in ("jpg", "png") else None
                rid = await asyncio.to_thread(state.review.record_result, request_id, i, p, original, ext)
            except Exception:  # persistence must not turn a result into an error
                log.exception("review_record_failed")
                result.warnings.append("review_record_not_stored")
        review_ids.append(rid)

    plates = [_plate_info(i, p, result, review_ids[i]) for i, p in enumerate(result.plates)]
    best = result.best
    if best is None:
        status, reasons, text, conf, valid, review_id = "rejected", ["no_plate_detected"], None, None, False, None
        flags = PipelineFlags(
            vehicle_detected=result.vehicle_detected,
            plate_detected=False,
            rectification_successful=False,
            ocr_successful=False,
        )
    else:
        top = plates[result.plates.index(best)]
        status, reasons, text, conf, valid, review_id, flags = (
            top.status,
            top.reasons,
            top.plate_text,
            top.ocr_confidence,
            top.format_valid,
            top.review_id,
            top.pipeline,
        )

    return RecognitionResponse(
        request_id=request_id,
        status=status,
        plate_text=text,
        ocr_confidence=conf,
        format_valid=valid,
        processing_time_ms=round((time.perf_counter() - started) * 1e3, 1),
        reasons=reasons,
        retryable=bool(set(reasons) & _RETRYABLE),
        pipeline=flags,
        review_id=review_id,
        plates=plates,
        warnings=result.warnings,
        timings_ms=result.timings_ms,
        image={"width": result.image_width, "height": result.image_height, "format": ext},
    )
