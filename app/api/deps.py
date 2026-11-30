from __future__ import annotations

import asyncio
import secrets
from dataclasses import dataclass, field

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from app.core.config import Settings
from app.core.metrics import Metrics
from app.models.ocr_engine import OcrEngine
from app.pipeline.recognition_pipeline import RecognitionPipeline
from app.services.review_service import ReviewService


@dataclass
class AppState:
    settings: Settings
    metrics: Metrics
    pipeline: RecognitionPipeline | None = None
    ocr: OcrEngine | None = None
    review: ReviewService | None = None
    model_errors: dict[str, str] = field(default_factory=dict)
    model_info: dict[str, str] = field(default_factory=dict)
    request_slots: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(2))


def get_state(request: Request) -> AppState:
    return request.app.state.alpr


_basic = HTTPBasic(auto_error=False)


def require_reviewer(
    credentials: HTTPBasicCredentials | None = Depends(_basic), state: AppState = Depends(get_state)
) -> str:
    s = state.settings
    if not s.review_password:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "review endpoints are disabled: set ALPR_REVIEW_PASSWORD"
        )
    ok = credentials is not None and secrets.compare_digest(
        credentials.username.encode(), s.review_username.encode()
    ) & secrets.compare_digest(credentials.password.encode(), s.review_password.encode())
    if not ok:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "invalid credentials",
            headers={"WWW-Authenticate": 'Basic realm="alpr-review"'},
        )
    return credentials.username
