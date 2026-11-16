import pytest

from app.services.decision import Status, decide
from app.services.validation import validate_plate

KW = dict(accept_threshold=0.9, review_threshold=0.5)


def _decide(text, conf, quality=(), **kw):
    return decide(ocr_confidence=conf, validation=validate_plate(text), quality_flags=list(quality), **{**KW, **kw})


def test_high_confidence_valid_plate_is_accepted():
    d = _decide("IN AB 1234", 0.95)
    assert d.status is Status.ACCEPTED and d.reasons == []


@pytest.mark.parametrize(
    "conf,status,reason",
    [
        (0.90, Status.ACCEPTED, None),
        (0.8999, Status.NEEDS_REVIEW, "medium_confidence"),
        (0.50, Status.NEEDS_REVIEW, "medium_confidence"),
        (0.4999, Status.REJECTED, "low_confidence"),
    ],
)
def test_threshold_boundaries(conf, status, reason):
    d = _decide("IN AB 1234", conf)
    assert d.status is status and (reason is None or reason in d.reasons)


def test_thresholds_are_parameters_not_constants():
    assert _decide("IN AB 1234", 0.7, accept_threshold=0.6).status is Status.ACCEPTED
    assert _decide("IN AB 1234", 0.7, review_threshold=0.8).status is Status.REJECTED


def test_high_confidence_does_not_override_validation():
    assert _decide("IN AB 0123", 0.99).status is Status.NEEDS_REVIEW
    assert "invalid_format" in _decide("IN AB 0123", 0.99).reasons
    assert "ambiguous_segmentation" in _decide("BAD123", 0.99).reasons
    assert "unknown_district" in _decide("XQ AB 12", 0.99).reasons
    assert "suspicious_letter_combination" in _decide("IN SS 123", 0.99).reasons


def test_quality_flags_force_review():
    d = _decide("IN AB 1234", 0.99, quality=["blurry", "low_resolution"])
    assert d.status is Status.NEEDS_REVIEW and {"blurry", "low_resolution"} <= set(d.reasons)


def test_missing_confidence_follows_policy():
    assert _decide("IN AB 1234", None).status is Status.NEEDS_REVIEW
    assert _decide("IN AB 1234", None, missing_confidence_policy="reject").status is Status.REJECTED


def test_no_text_is_rejected():
    assert _decide("", 0.99).status is Status.REJECTED
    assert decide(ocr_confidence=0.9, validation=None, quality_flags=[], **KW).status is Status.REJECTED
