"""OllamaOcrEngine against a mocked HTTP transport that follows the documented
/api/generate schema (response, logprobs[{token, logprob, bytes}], total_duration)."""

import json
import math

import httpx
import numpy as np
import pytest

from app.models.ocr_engine import (
    OcrError,
    OcrTimeoutError,
    OcrUnavailableError,
    OllamaOcrEngine,
    clean_ocr_text,
    confidence_from_logprobs,
)

CROP = np.full((96, 400, 3), 200, np.uint8)


def engine(handler, **kw) -> OllamaOcrEngine:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://ollama.test")
    return OllamaOcrEngine("http://ollama.test", "qwen2.5vl:3b", client=client, **kw)


def lp(*pairs):
    return [{"token": t, "logprob": math.log(p), "bytes": list(t.encode())} for t, p in pairs]


async def test_success_with_logprobs_sends_expected_request():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5vl:3b",
                "response": "IN-AB 1234\n",
                "done": True,
                "total_duration": 1_500_000_000,
                "logprobs": lp(("IN", 0.99), ("-", 0.999), ("AB", 0.8), (" ", 0.999), ("1234", 0.95)),
            },
        )

    r = await engine(handler).read(CROP)
    assert r.text == "IN-AB 1234" and r.readable and r.duration_ms == 1500
    assert r.confidence == pytest.approx(0.8)  # weakest character token
    assert r.mean_token_confidence == pytest.approx((0.99 * 0.8 * 0.95) ** (1 / 3))
    assert seen["model"] == "qwen2.5vl:3b" and seen["stream"] is False and seen["logprobs"] is True
    assert seen["options"]["temperature"] == 0 and len(seen["images"]) == 1


async def test_mean_metric_is_configurable():
    handler = lambda _: httpx.Response(
        200, json={"response": "M-A 1", "logprobs": lp(("M", 0.5), ("A", 1.0), ("1", 1.0))}
    )  # noqa: E731
    r = await engine(handler, confidence_metric="mean").read(CROP)
    assert r.confidence == pytest.approx(0.5 ** (1 / 3))


async def test_missing_logprobs_gives_no_confidence():
    r = await engine(lambda _: httpx.Response(200, json={"response": "IN-AB 1234"})).read(CROP)
    assert r.text == "IN-AB 1234" and r.confidence is None


async def test_unreadable_marker():
    r = await engine(
        lambda _: httpx.Response(200, json={"response": "UNREADABLE", "logprobs": lp(("UNREADABLE", 0.9))})
    ).read(CROP)
    assert not r.readable and r.text == "" and r.confidence is None


async def test_timeout_is_retried_then_raised():
    calls = []

    def handler(request):
        calls.append(1)
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(OcrTimeoutError):
        await engine(handler, retries=2).read(CROP)
    assert len(calls) == 3


async def test_connection_error_means_unavailable():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(OcrUnavailableError):
        await engine(handler, retries=0).read(CROP)


async def test_server_error_is_retried_and_can_recover():
    responses = iter([httpx.Response(500), httpx.Response(200, json={"response": "IN-AB 1"})])
    r = await engine(lambda _: next(responses), retries=1).read(CROP)
    assert r.text == "IN-AB 1"


async def test_missing_model_and_bad_payloads():
    with pytest.raises(OcrUnavailableError):
        await engine(lambda _: httpx.Response(404, json={"error": "model not found"})).read(CROP)
    with pytest.raises(OcrError):
        await engine(lambda _: httpx.Response(400)).read(CROP)
    with pytest.raises(OcrError):
        await engine(lambda _: httpx.Response(200, content=b"not json")).read(CROP)


async def test_health():
    ok = engine(lambda _: httpx.Response(200, json={"models": [{"name": "qwen2.5vl:3b"}]}))
    assert await ok.health() == {"reachable": True, "model_available": True}
    missing = engine(lambda _: httpx.Response(200, json={"models": [{"name": "llava:7b"}]}))
    assert await missing.health() == {"reachable": True, "model_available": False}

    def down(request):
        raise httpx.ConnectError("refused", request=request)

    assert (await engine(down).health())["reachable"] is False


def test_confidence_ignores_non_character_tokens_and_bad_items():
    assert confidence_from_logprobs(None) == (None, None)
    assert confidence_from_logprobs([{"token": " ", "logprob": -5.0}]) == (None, None)
    lo, mean = confidence_from_logprobs([{"token": "IN", "logprob": 0.2}, {"token": "\n", "logprob": -9}, {"bad": 1}])
    assert lo == 1.0 and mean == 1.0  # positive logprob is clipped


def test_clean_ocr_text():
    assert clean_ocr_text('```\n"IN-AB 1234".\n```\nThe plate reads ...') == "IN-AB 1234"
    assert clean_ocr_text("") == ""
