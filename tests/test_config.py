import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_environment_variables_override_defaults(monkeypatch):
    monkeypatch.setenv("ALPR_ACCEPT_THRESHOLD", "0.8")
    monkeypatch.setenv("ALPR_REVIEW_THRESHOLD", "0.4")
    monkeypatch.setenv("ALPR_DECODER_CLAMP", "thesis")
    monkeypatch.setenv("ALPR_EXTRA_DISTRICT_CODES", "muc, xq")
    s = Settings(_env_file=None)
    assert (s.accept_threshold, s.review_threshold, s.decoder_clamp) == (0.8, 0.4, "thesis")
    assert s.extra_district_code_tuple == ("MUC", "XQ") and s.yolo_class_ids == [2, 3, 5, 7]


def test_inconsistent_configuration_is_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, accept_threshold=0.5, review_threshold=0.6)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, storage_backend="s3")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, accept_threshold=1.5)


def test_no_secret_has_a_default():
    assert Settings(_env_file=None).review_password == ""
