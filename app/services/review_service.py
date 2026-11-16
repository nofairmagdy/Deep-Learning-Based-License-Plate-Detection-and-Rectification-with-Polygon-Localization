"""Human-in-the-loop review: store uncertain predictions, list them, record the
reviewer's decision with an audit trail. Every record is keyed by request ID."""

from __future__ import annotations

import logging
from dataclasses import asdict
from datetime import timedelta

import cv2
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from app.core.metrics import Metrics
from app.database.models import RecognitionRecord, ReviewAudit, utcnow
from app.pipeline.recognition_pipeline import PlateResult
from app.services.decision import Status
from app.services.storage import ImageStorage, StorageError
from app.services.validation import validate_plate

log = logging.getLogger("alpr.review")

ACTIONS = ("approve", "correct", "reject")


class ReviewError(ValueError):
    pass


class ReviewNotFound(LookupError):
    pass


class ReviewService:
    def __init__(
        self,
        session_factory: sessionmaker,
        storage: ImageStorage,
        metrics: Metrics | None = None,
        extra_district_codes: tuple[str, ...] = (),
    ) -> None:
        self._sf = session_factory
        self.storage = storage
        self.metrics = metrics
        self._extra = extra_district_codes

    # ---------------------------------------------------------------- writing
    def record_result(
        self,
        request_id: str,
        plate_index: int,
        plate: PlateResult,
        original_image: bytes | None = None,
        original_ext: str = "jpg",
    ) -> int:
        """Persist one plate result. Returns the record id."""
        crop_key = image_key = None
        if plate.rectified is not None:
            ok, buf = cv2.imencode(".png", cv2.cvtColor(plate.rectified, cv2.COLOR_RGB2BGR))
            if ok:
                crop_key = self.storage.save(buf.tobytes(), "png")
        if original_image is not None:
            image_key = self.storage.save(original_image, original_ext)

        v = plate.validation
        validation = {}
        if v is not None:
            validation = {k: val for k, val in asdict(v).items() if k != "readings"}
            validation["readings"] = [r.canonical for r in v.readings]
        needs_review = plate.decision.status is Status.NEEDS_REVIEW
        rec = RecognitionRecord(
            request_id=request_id,
            plate_index=plate_index,
            status=plate.decision.status.value,
            reasons=list(plate.decision.reasons),
            predicted_text=plate.plate_text,
            ocr_raw_text=plate.ocr.text if plate.ocr else None,
            ocr_confidence=plate.ocr.confidence if plate.ocr else None,
            format_valid=bool(v and v.format_valid),
            validation=validation,
            quality=dict(plate.quality),
            detection_score=plate.detection_score,
            polygon=[[round(float(x), 1), round(float(y), 1)] for x, y in plate.quad],
            crop_key=crop_key,
            image_key=image_key,
            review_state="pending" if needs_review else None,
            final_text=plate.plate_text if plate.decision.status is Status.ACCEPTED else None,
        )
        with self._sf() as s:
            s.add(rec)
            s.commit()
            rid = rec.id
        self._refresh_pending()
        log.info("review_record_created", extra={"record_id": rid, "review_state": rec.review_state})
        return rid

    def decide(
        self, record_id: int, action: str, reviewer: str, corrected_text: str | None = None, note: str | None = None
    ) -> RecognitionRecord:
        if action not in ACTIONS:
            raise ReviewError(f"action must be one of {ACTIONS}")
        with self._sf() as s:
            rec = s.get(RecognitionRecord, record_id)
            if rec is None:
                raise ReviewNotFound(record_id)
            if rec.review_state != "pending":
                raise ReviewError(f"record is not pending (state: {rec.review_state})")
            previous = rec.predicted_text
            if action == "approve":
                if not rec.predicted_text:
                    raise ReviewError("nothing to approve: no predicted text")
                rec.final_text, rec.review_state = rec.predicted_text, "approved"
                rec.final_format_valid = rec.format_valid
            elif action == "correct":
                v = validate_plate(corrected_text or "", self._extra)
                if not v.normalized:
                    raise ReviewError("corrected_text is required for action 'correct'")
                if len(v.normalized) > 16:
                    raise ReviewError("corrected_text is too long")
                rec.final_text = v.canonical or v.normalized
                rec.final_format_valid = v.format_valid
                rec.review_state = "corrected"
            else:
                rec.final_text, rec.final_format_valid, rec.review_state = None, None, "rejected"
            rec.reviewed_by, rec.reviewed_at = reviewer, utcnow()
            s.add(
                ReviewAudit(
                    record_id=rec.id,
                    request_id=rec.request_id,
                    reviewer=reviewer,
                    action=action,
                    previous_text=previous,
                    new_text=rec.final_text,
                    note=(note or None),
                )
            )
            s.commit()
            s.refresh(rec)
            _ = rec.audits
        if self.metrics:
            self.metrics.review_decisions.labels(decision=rec.review_state).inc()
        self._refresh_pending()
        # No plate text in logs: the audit table holds it.
        log.info(
            "review_decision_recorded",
            extra={
                "record_id": record_id,
                "decision": rec.review_state,
                "reviewer": reviewer,
                "review_request_id": rec.request_id,
            },
        )
        return rec

    # ---------------------------------------------------------------- reading
    def get(self, record_id: int) -> RecognitionRecord:
        with self._sf() as s:
            rec = s.get(RecognitionRecord, record_id)
            if rec is None:
                raise ReviewNotFound(record_id)
            _ = rec.audits
            return rec

    def by_request(self, request_id: str) -> list[RecognitionRecord]:
        with self._sf() as s:
            rows = list(
                s.scalars(
                    select(RecognitionRecord)
                    .where(RecognitionRecord.request_id == request_id)
                    .order_by(RecognitionRecord.plate_index)
                )
            )
            for r in rows:
                _ = r.audits
            return rows

    def list(self, state: str | None = "pending", limit: int = 50, offset: int = 0) -> list[RecognitionRecord]:
        q = select(RecognitionRecord).order_by(RecognitionRecord.created_at.desc()).limit(limit).offset(offset)
        if state == "any":
            q = q.where(RecognitionRecord.review_state.is_not(None))
        elif state:
            q = q.where(RecognitionRecord.review_state == state)
        with self._sf() as s:
            return list(s.scalars(q))

    def pending_count(self) -> int:
        with self._sf() as s:
            return int(
                s.scalar(
                    select(func.count())
                    .select_from(RecognitionRecord)
                    .where(RecognitionRecord.review_state == "pending")
                )
                or 0
            )

    def load_image(self, record_id: int, which: str = "crop") -> bytes:
        rec = self.get(record_id)
        key = rec.crop_key if which == "crop" else rec.image_key
        if not key:
            raise ReviewNotFound("no image stored")
        try:
            return self.storage.load(key)
        except StorageError as exc:
            raise ReviewNotFound("image no longer available") from exc

    # ------------------------------------------------------------- retention
    def purge_images(self, retention_days: int) -> int:
        """Delete stored images of records older than the retention period (records stay)."""
        if retention_days <= 0:
            return 0
        cutoff, n = utcnow() - timedelta(days=retention_days), 0
        with self._sf() as s:
            rows = s.scalars(
                select(RecognitionRecord).where(
                    RecognitionRecord.created_at < cutoff,
                    (RecognitionRecord.crop_key.is_not(None)) | (RecognitionRecord.image_key.is_not(None)),
                )
            )
            for rec in rows:
                for attr in ("crop_key", "image_key"):
                    key = getattr(rec, attr)
                    if key:
                        self.storage.delete(key)
                        setattr(rec, attr, None)
                        n += 1
            s.commit()
        return n

    def _refresh_pending(self) -> None:
        if self.metrics:
            self.metrics.review_pending.set(self.pending_count())
