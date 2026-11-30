"""OCR engines. The service talks to the OCR model through the ``OcrEngine``
protocol so the vision-language model can be replaced without touching the pipeline.

``OllamaOcrEngine`` keeps the thesis setup (Qwen2.5-VL served by Ollama,
``research/infer_top_k.py``) and adds: configurable endpoint and model, timeout,
retries, a German-plate prompt, deterministic decoding, and a confidence value
derived from token log-probabilities when the server returns them.

The confidence is the model's own token probability. It is NOT calibrated: 0.9
does not mean "correct 90 % of the time" until measured on labelled plates
(see scripts/calibrate_confidence.py).
"""

from __future__ import annotations

import base64
import math
import re
from dataclasses import dataclass, field
from typing import Protocol

import cv2
import httpx
import numpy as np

UNREADABLE = "UNREADABLE"

PROMPT = (
    "This image shows one German vehicle licence plate. Read it exactly.\n"
    "Output only the plate in the form DISTRICT-LETTERS DIGITS, for example IN-AB 1234.\n"
    "DISTRICT is the 1 to 3 letters left of the round seals (may contain Ä, Ö, Ü). "
    "LETTERS are the 1 or 2 letters right of the seals. DIGITS are 1 to 4 digits, "
    "followed by E or H only if that letter is printed after the digits.\n"
    "Do not output the small D of the blue EU band. Do not guess characters you cannot see. "
    f"If the plate cannot be read, output only {UNREADABLE}."
)


class OcrError(RuntimeError):
    """OCR backend failed (network error, bad status, malformed response)."""


class OcrTimeoutError(OcrError):
    """OCR backend did not answer within the configured timeout."""


class OcrUnavailableError(OcrError):
    """OCR backend is not reachable or the model is not installed."""


@dataclass
class OcrResult:
    text: str
    confidence: float | None  # None = backend returned no usable probabilities
    min_token_confidence: float | None = None
    mean_token_confidence: float | None = None
    readable: bool = True
    model: str = ""
    duration_ms: float | None = None
    extra: dict = field(default_factory=dict)


class OcrEngine(Protocol):
    name: str

    async def read(self, plate_rgb: np.ndarray) -> OcrResult: ...

    async def health(self) -> dict: ...

    async def aclose(self) -> None: ...


def confidence_from_logprobs(logprobs: list[dict] | None) -> tuple[float | None, float | None]:
    """(min, geometric mean) probability over tokens that contain a letter or digit.

    Whitespace, separators and end-of-sequence tokens are ignored because they are
    near-certain and would inflate the mean."""
    if not logprobs:
        return None, None
    values = []
    for item in logprobs:
        token, lp = item.get("token"), item.get("logprob")
        if isinstance(token, str) and isinstance(lp, (int, float)) and re.search(r"[0-9A-Za-zÄÖÜäöü]", token):
            values.append(min(float(lp), 0.0))
    if not values:
        return None, None
    return math.exp(min(values)), math.exp(sum(values) / len(values))


def clean_ocr_text(text: str) -> str:
    """Strip code fences, quotes and trailing chatter; keep the first non-empty line."""
    t = re.sub(r"```[a-zA-Z]*", "", text or "").replace("`", "").strip()
    for line in t.splitlines():
        line = line.strip().strip("\"'.")
        if line:
            return line
    return ""


class OllamaOcrEngine:
    name = "ollama"

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float = 60.0,
        retries: int = 1,
        request_logprobs: bool = True,
        confidence_metric: str = "min",
        keep_alive: str = "30m",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.retries = retries
        self.request_logprobs = request_logprobs
        self.confidence_metric = confidence_metric
        self.keep_alive = keep_alive
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"), timeout=httpx.Timeout(timeout_s, connect=5.0)
        )

    async def read(self, plate_rgb: np.ndarray) -> OcrResult:
        ok, buf = cv2.imencode(".png", cv2.cvtColor(plate_rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise OcrError("could not encode plate crop")
        payload = {
            "model": self.model,
            "prompt": PROMPT,
            "images": [base64.b64encode(buf.tobytes()).decode("ascii")],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0, "seed": 0, "num_predict": 24},
        }
        if self.request_logprobs:
            payload["logprobs"] = True

        last: Exception | None = None
        for _ in range(self.retries + 1):
            try:
                resp = await self._client.post("/api/generate", json=payload)
            except httpx.TimeoutException as exc:
                last = OcrTimeoutError(f"OCR timed out: {type(exc).__name__}")
                continue
            except httpx.TransportError as exc:
                last = OcrUnavailableError(f"OCR backend unreachable: {type(exc).__name__}")
                continue
            if resp.status_code == 404:
                raise OcrUnavailableError(f"model '{self.model}' is not available on the OCR backend")
            if resp.status_code >= 500:
                last = OcrError(f"OCR backend returned HTTP {resp.status_code}")
                continue
            if resp.status_code >= 400:
                raise OcrError(f"OCR backend rejected the request (HTTP {resp.status_code})")
            try:
                data = resp.json()
            except ValueError as exc:
                raise OcrError("OCR backend returned invalid JSON") from exc
            return self._parse(data)
        assert last is not None
        raise last

    def _parse(self, data: dict) -> OcrResult:
        text = clean_ocr_text(str(data.get("response", "")))
        lo, mean = confidence_from_logprobs(data.get("logprobs"))
        conf = lo if self.confidence_metric == "min" else mean
        readable = bool(text) and UNREADABLE not in text.upper()
        dur = data.get("total_duration")
        return OcrResult(
            text=text if readable else "",
            confidence=conf if readable else None,
            min_token_confidence=lo,
            mean_token_confidence=mean,
            readable=readable,
            model=str(data.get("model", self.model)),
            duration_ms=dur / 1e6 if isinstance(dur, (int, float)) else None,
        )

    async def health(self) -> dict:
        try:
            resp = await self._client.get("/api/tags", timeout=3.0)
            resp.raise_for_status()
            names = {m.get("name") for m in resp.json().get("models", [])}
        except Exception as exc:  # noqa: BLE001 - health must never raise
            return {"reachable": False, "model_available": False, "detail": type(exc).__name__}
        wanted = {self.model, f"{self.model}:latest"}
        return {"reachable": True, "model_available": bool(names & wanted)}

    async def aclose(self) -> None:
        await self._client.aclose()


class DisabledOcrEngine:
    """Used when ALPR_OCR_BACKEND=disabled: detection and rectification only."""

    name = "disabled"

    async def read(self, plate_rgb: np.ndarray) -> OcrResult:
        raise OcrUnavailableError("OCR is disabled (ALPR_OCR_BACKEND=disabled)")

    async def health(self) -> dict:
        return {"reachable": False, "model_available": False, "detail": "disabled"}

    async def aclose(self) -> None:
        return None
