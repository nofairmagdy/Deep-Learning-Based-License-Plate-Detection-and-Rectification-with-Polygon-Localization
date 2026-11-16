from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app.api.deps import AppState, get_state, require_reviewer
from app.api.schemas.recognition import AuditEntry, ReviewDecisionRequest, ReviewRecord
from app.database.models import RecognitionRecord
from app.services.review_service import ReviewError, ReviewNotFound, ReviewService

router = APIRouter(tags=["review"])
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parents[3] / "dashboard" / "templates"))


def _service(state: AppState = Depends(get_state)) -> ReviewService:
    if state.review is None:
        raise HTTPException(503, "review store is not available")
    return state.review


def _to_schema(rec: RecognitionRecord, with_audit: bool = False) -> ReviewRecord:
    return ReviewRecord(
        id=rec.id,
        request_id=rec.request_id,
        plate_index=rec.plate_index,
        created_at=rec.created_at.isoformat(),
        status=rec.status,
        reasons=rec.reasons or [],
        predicted_text=rec.predicted_text,
        ocr_confidence=rec.ocr_confidence,
        format_valid=rec.format_valid,
        validation=rec.validation or {},
        quality=rec.quality or {},
        review_state=rec.review_state,
        final_text=rec.final_text,
        final_format_valid=rec.final_format_valid,
        reviewed_by=rec.reviewed_by,
        reviewed_at=rec.reviewed_at.isoformat() if rec.reviewed_at else None,
        has_crop=bool(rec.crop_key),
        audit=[
            AuditEntry(
                at=a.at.isoformat(),
                reviewer=a.reviewer,
                action=a.action,
                previous_text=a.previous_text,
                new_text=a.new_text,
                note=a.note,
            )
            for a in rec.audits
        ]
        if with_audit
        else [],
    )


@router.get("/reviews", response_model=list[ReviewRecord], summary="List review records")
def list_reviews(
    state: str = Query("pending", pattern="^(pending|approved|corrected|rejected|any)$"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    svc: ReviewService = Depends(_service),
    _: str = Depends(require_reviewer),
) -> list[ReviewRecord]:
    return [_to_schema(r) for r in svc.list(state, limit, offset)]


@router.get(
    "/reviews/by-request/{request_id}",
    response_model=list[ReviewRecord],
    summary="Trace a request ID to its stored records",
)
def by_request(
    request_id: str, svc: ReviewService = Depends(_service), _: str = Depends(require_reviewer)
) -> list[ReviewRecord]:
    return [_to_schema(r, with_audit=True) for r in svc.by_request(request_id)]


@router.get("/reviews/{record_id}", response_model=ReviewRecord, summary="One record with its audit trail")
def get_review(
    record_id: int, svc: ReviewService = Depends(_service), _: str = Depends(require_reviewer)
) -> ReviewRecord:
    try:
        return _to_schema(svc.get(record_id), with_audit=True)
    except ReviewNotFound:
        raise HTTPException(404, "record not found") from None


@router.get("/reviews/{record_id}/image", summary="Rectified plate crop (PNG)", response_class=Response)
def review_image(
    record_id: int, svc: ReviewService = Depends(_service), _: str = Depends(require_reviewer)
) -> Response:
    try:
        data = svc.load_image(record_id, "crop")
    except ReviewNotFound:
        raise HTTPException(404, "image not found") from None
    return Response(data, media_type="image/png", headers={"Cache-Control": "no-store"})


@router.post("/reviews/{record_id}/decision", response_model=ReviewRecord, summary="Approve, correct or reject")
def decide(
    record_id: int,
    body: ReviewDecisionRequest,
    svc: ReviewService = Depends(_service),
    reviewer: str = Depends(require_reviewer),
) -> ReviewRecord:
    try:
        return _to_schema(svc.decide(record_id, body.action, reviewer, body.corrected_text, body.note), with_audit=True)
    except ReviewNotFound:
        raise HTTPException(404, "record not found") from None
    except ReviewError as exc:
        raise HTTPException(409, str(exc)) from None


# ------------------------------------------------------------------ dashboard
def _same_origin(request: Request) -> bool:
    """Basic-auth credentials are sent automatically by browsers, so form posts are
    only accepted when they originate from this site."""
    origin = request.headers.get("origin") or request.headers.get("referer")
    if not origin:
        return False
    return urlparse(origin).netloc == request.headers.get("host")


@router.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
def dashboard(
    request: Request,
    state: str = Query("pending", pattern="^(pending|approved|corrected|rejected|any)$"),
    svc: ReviewService = Depends(_service),
    reviewer: str = Depends(require_reviewer),
    app_state: AppState = Depends(get_state),
) -> HTMLResponse:
    records = svc.list(state, limit=50)
    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "records": records,
            "state": state,
            "pending": svc.pending_count(),
            "reviewer": reviewer,
            "accept": app_state.settings.accept_threshold,
            "review": app_state.settings.review_threshold,
        },
    )


@router.post("/dashboard/reviews/{record_id}", include_in_schema=False)
def dashboard_decide(
    record_id: int,
    request: Request,
    action: str = Form(...),
    corrected_text: str = Form(""),
    note: str = Form(""),
    svc: ReviewService = Depends(_service),
    reviewer: str = Depends(require_reviewer),
) -> RedirectResponse:
    if not _same_origin(request):
        raise HTTPException(403, "cross-site request refused")
    try:
        svc.decide(record_id, action, reviewer, corrected_text or None, note[:500] or None)
    except ReviewNotFound:
        raise HTTPException(404, "record not found") from None
    except ReviewError as exc:
        raise HTTPException(409, str(exc)) from None
    return RedirectResponse("/dashboard", status_code=303)
