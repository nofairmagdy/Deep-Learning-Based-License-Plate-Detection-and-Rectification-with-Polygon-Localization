"""Persistence for results that need (or had) human review.

SQLAlchemy keeps the code database-agnostic: SQLite for local/Docker use (one file,
no extra service), PostgreSQL in AWS by changing ``ALPR_DATABASE_URL``.
Images are never stored in the database, only storage keys.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class RecognitionRecord(Base):
    __tablename__ = "recognition_records"
    __table_args__ = (UniqueConstraint("request_id", "plate_index", name="uq_request_plate"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    request_id: Mapped[str] = mapped_column(String(64), index=True)
    plate_index: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)

    status: Mapped[str] = mapped_column(String(16), index=True)  # pipeline decision
    reasons: Mapped[list] = mapped_column(JSON, default=list)
    predicted_text: Mapped[str | None] = mapped_column(String(32), nullable=True)
    ocr_raw_text: Mapped[str | None] = mapped_column(String(64), nullable=True)
    ocr_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    format_valid: Mapped[bool] = mapped_column(Boolean, default=False)
    validation: Mapped[dict] = mapped_column(JSON, default=dict)
    quality: Mapped[dict] = mapped_column(JSON, default=dict)
    detection_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    polygon: Mapped[list] = mapped_column(JSON, default=list)
    crop_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    image_key: Mapped[str | None] = mapped_column(String(128), nullable=True)

    # human review: pending -> approved | corrected | rejected ; None = no review needed
    review_state: Mapped[str | None] = mapped_column(String(16), index=True, nullable=True)
    final_text: Mapped[str | None] = mapped_column(String(32), nullable=True)
    final_format_valid: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    reviewed_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    audits: Mapped[list["ReviewAudit"]] = relationship(back_populates="record", cascade="all, delete-orphan",
                                                        order_by="ReviewAudit.id")


class ReviewAudit(Base):
    """Append-only trail of review actions."""

    __tablename__ = "review_audit"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    record_id: Mapped[int] = mapped_column(ForeignKey("recognition_records.id", ondelete="CASCADE"), index=True)
    request_id: Mapped[str] = mapped_column(String(64), index=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    reviewer: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(16))
    previous_text: Mapped[str | None] = mapped_column(String(32), nullable=True)
    new_text: Mapped[str | None] = mapped_column(String(32), nullable=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)

    record: Mapped[RecognitionRecord] = relationship(back_populates="audits")
