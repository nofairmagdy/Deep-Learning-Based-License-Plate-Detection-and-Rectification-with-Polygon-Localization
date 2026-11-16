"""Fetch model files that are not present locally.

Model weights are not baked into the Docker image. At startup, a missing file is
downloaded from ``ALPR_MODEL_SOURCE`` (``s3://bucket/prefix`` or ``https://host/path``),
written atomically and, when a SHA-256 is configured, verified before use.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

log = logging.getLogger("alpr.models")


class ModelDownloadError(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(source: str, name: str, dest: Path) -> None:
    url = urlparse(source)
    if url.scheme == "s3":
        import boto3  # only needed for s3:// sources

        key = f"{url.path.strip('/')}/{name}".lstrip("/")
        boto3.client("s3").download_file(url.netloc, key, str(dest))
    elif url.scheme == "https":
        with urllib.request.urlopen(f"{source.rstrip('/')}/{name}", timeout=120) as resp, open(dest, "wb") as out:  # noqa: S310
            while chunk := resp.read(1 << 20):
                out.write(chunk)
    else:
        raise ModelDownloadError(f"unsupported model source scheme '{url.scheme}' (use s3:// or https://)")


def ensure_model(path: Path, source: str, expected_sha256: str = "") -> None:
    """Make sure ``path`` exists (downloading it if a source is configured) and matches the checksum."""
    path = Path(path)
    if not path.is_file() and source:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
        os.close(fd)
        try:
            _download(source, path.name, Path(tmp))
            if expected_sha256 and sha256_of(Path(tmp)) != expected_sha256.lower():
                raise ModelDownloadError(f"checksum mismatch for downloaded {path.name}")
            os.replace(tmp, path)
            log.info("model_downloaded", extra={"file": path.name, "bytes": path.stat().st_size})
        except ModelDownloadError:
            raise
        except Exception as exc:  # network, permissions, missing object
            raise ModelDownloadError(f"could not download {path.name}: {type(exc).__name__}") from exc
        finally:
            Path(tmp).unlink(missing_ok=True)
    if path.is_file() and expected_sha256 and sha256_of(path) != expected_sha256.lower():
        raise ModelDownloadError(f"checksum mismatch for {path.name}")
