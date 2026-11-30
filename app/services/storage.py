"""Image storage for review records. Keys are random; nothing derived from the
plate or the upload name ends up in a path. Objects are private: they are only
served through the authenticated review endpoints."""

from __future__ import annotations

import re
import time
import uuid
from pathlib import Path
from typing import Protocol

_KEY_RE = re.compile(r"^[0-9a-f]{32}\.(png|jpg)$")


class StorageError(RuntimeError):
    pass


class ImageStorage(Protocol):
    def save(self, data: bytes, ext: str) -> str: ...
    def load(self, key: str) -> bytes: ...
    def delete(self, key: str) -> None: ...
    def purge_older_than(self, days: int) -> int: ...


def _new_key(ext: str) -> str:
    if ext not in ("png", "jpg"):
        raise StorageError(f"unsupported extension: {ext}")
    return f"{uuid.uuid4().hex}.{ext}"


def _check_key(key: str) -> str:
    if not _KEY_RE.match(key or ""):
        raise StorageError("invalid storage key")
    return key


class LocalImageStorage:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            self.root.chmod(0o700)
        except OSError:
            pass

    def save(self, data: bytes, ext: str) -> str:
        key = _new_key(ext)
        path = self.root / key
        path.write_bytes(data)
        path.chmod(0o600)
        return key

    def load(self, key: str) -> bytes:
        path = self.root / _check_key(key)
        if not path.is_file():
            raise StorageError("object not found")
        return path.read_bytes()

    def delete(self, key: str) -> None:
        (self.root / _check_key(key)).unlink(missing_ok=True)

    def purge_older_than(self, days: int) -> int:
        cutoff, n = time.time() - days * 86400, 0
        for p in self.root.iterdir():
            if p.is_file() and _KEY_RE.match(p.name) and p.stat().st_mtime < cutoff:
                p.unlink()
                n += 1
        return n


class S3ImageStorage:
    """Private S3 objects with server-side encryption. Expiry is handled by the
    bucket lifecycle rule created in infrastructure/terraform."""

    def __init__(self, bucket: str, prefix: str = "review/", client=None) -> None:
        if client is None:
            import boto3  # optional dependency, only needed for ALPR_STORAGE_BACKEND=s3

            client = boto3.client("s3")
        self.bucket, self.prefix, self._s3 = bucket, prefix, client

    def save(self, data: bytes, ext: str) -> str:
        key = _new_key(ext)
        self._s3.put_object(
            Bucket=self.bucket,
            Key=self.prefix + key,
            Body=data,
            ContentType="image/png" if ext == "png" else "image/jpeg",
            ServerSideEncryption="AES256",
        )
        return key

    def load(self, key: str) -> bytes:
        try:
            return self._s3.get_object(Bucket=self.bucket, Key=self.prefix + _check_key(key))["Body"].read()
        except Exception as exc:  # botocore ClientError
            raise StorageError("object not found") from exc

    def delete(self, key: str) -> None:
        self._s3.delete_object(Bucket=self.bucket, Key=self.prefix + _check_key(key))

    def purge_older_than(self, days: int) -> int:
        return 0  # lifecycle rule on the bucket
