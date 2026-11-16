from __future__ import annotations

from fastapi import APIRouter, Depends, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.api.deps import AppState, get_state

router = APIRouter(tags=["operations"])


@router.get("/health/live", summary="Liveness: the process is running")
async def live() -> dict:
    return {"status": "alive"}


@router.get("/health", summary="Readiness: application and model availability")
async def health(response: Response, state: AppState = Depends(get_state)) -> dict:
    """200 when the detectors are loaded (``ok``, or ``degraded`` if only OCR is
    unavailable); 503 when recognition cannot run at all."""
    ocr = await state.ocr.health() if state.ocr else {"reachable": False, "model_available": False}
    detectors_ok = state.pipeline is not None
    ocr_ok = bool(ocr.get("reachable") and ocr.get("model_available"))
    db_ok = True
    if state.review is not None:
        try:
            state.review.pending_count()
        except Exception:  # noqa: BLE001
            db_ok = False
    status = "unavailable" if not detectors_ok else ("ok" if ocr_ok and db_ok else "degraded")
    if not detectors_ok:
        response.status_code = 503
    return {
        "status": status,
        "components": {
            "plate_detector": {"loaded": detectors_ok and "plate_detector" not in state.model_errors},
            "vehicle_detector": {
                "loaded": bool(state.pipeline and state.pipeline.vehicle_detector is not None),
                "enabled": state.settings.vehicle_detection_enabled,
            },
            "ocr": {"backend": state.settings.ocr_backend, "model": state.settings.ollama_model, **ocr},
            "database": {"reachable": db_ok},
        },
        "errors": state.model_errors,
        "models": state.model_info,
    }


@router.get("/metrics", summary="Prometheus metrics", response_class=Response)
async def metrics(state: AppState = Depends(get_state)) -> Response:
    return Response(generate_latest(state.metrics.registry), media_type=CONTENT_TYPE_LATEST)
