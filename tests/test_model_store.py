import hashlib

import pytest

from app import model_store
from app.model_store import ModelDownloadError, ensure_model


def test_existing_file_is_left_alone_and_checksum_verified(tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(b"weights")
    ensure_model(f, "", hashlib.sha256(b"weights").hexdigest())
    with pytest.raises(ModelDownloadError):
        ensure_model(f, "", "0" * 64)


def test_missing_file_without_source_is_not_an_error_here(tmp_path):
    ensure_model(tmp_path / "m.onnx", "")  # the detector reports the missing file later
    assert not (tmp_path / "m.onnx").exists()


def test_download_is_atomic_and_verified(tmp_path, monkeypatch):
    calls = []

    def fake(source, name, dest):
        calls.append((source, name))
        dest.write_bytes(b"weights")

    monkeypatch.setattr(model_store, "_download", fake)
    target = tmp_path / "models" / "m.onnx"
    ensure_model(target, "s3://bucket/models", hashlib.sha256(b"weights").hexdigest())
    assert target.read_bytes() == b"weights" and calls == [("s3://bucket/models", "m.onnx")]
    bad = tmp_path / "models" / "bad.onnx"
    with pytest.raises(ModelDownloadError):
        ensure_model(bad, "s3://bucket/models", "0" * 64)
    assert not bad.exists() and not list((tmp_path / "models").glob("*.part"))


def test_unsupported_scheme_and_failures_are_reported(tmp_path):
    with pytest.raises(ModelDownloadError, match="unsupported"):
        ensure_model(tmp_path / "m.onnx", "ftp://host/models")
    with pytest.raises(ModelDownloadError, match="unsupported"):
        ensure_model(tmp_path / "m.onnx", "file:///etc")
