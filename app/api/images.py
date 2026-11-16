"""Upload validation and decoding. Everything about the file is checked from its
bytes; the client-supplied filename and content type are never trusted."""
from __future__ import annotations

import io

import numpy as np
from fastapi import UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "BMP": "bmp"}


class UploadError(Exception):
    def __init__(self, status_code: int, error: str, detail: str) -> None:
        self.status_code, self.error, self.detail = status_code, error, detail
        super().__init__(detail)


async def read_limited(upload: UploadFile, max_bytes: int) -> bytes:
    chunks, total = [], 0
    while chunk := await upload.read(64 * 1024):
        total += len(chunk)
        if total > max_bytes:
            raise UploadError(413, "file_too_large", f"upload exceeds the limit of {max_bytes} bytes")
        chunks.append(chunk)
    if total == 0:
        raise UploadError(400, "empty_file", "the uploaded file is empty")
    return b"".join(chunks)


def decode_image(data: bytes, max_pixels: int, min_side: int) -> tuple[np.ndarray, str]:
    """Return (RGB uint8 array, format extension). Raises UploadError with the right HTTP status."""
    try:
        probe = Image.open(io.BytesIO(data))
        fmt = probe.format
    except (UnidentifiedImageError, OSError, ValueError):
        raise UploadError(415, "unsupported_media_type",
                          "file is not a supported image (JPEG, PNG, WebP or BMP)") from None
    if fmt not in ALLOWED_FORMATS:
        raise UploadError(415, "unsupported_media_type", f"image format {fmt} is not supported (JPEG, PNG, WebP, BMP)")
    w, h = probe.size
    if w * h > max_pixels:
        raise UploadError(413, "image_too_large", f"image has {w * h} pixels, limit is {max_pixels}")
    if min(w, h) < min_side:
        raise UploadError(422, "image_too_small", f"image is {w}x{h}; each side must be at least {min_side} px")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:  # truncated or corrupted data (Pillow raises several types)
        raise UploadError(422, "corrupted_image", "the image data is truncated or corrupted") from None
    return np.asarray(img, dtype=np.uint8), ALLOWED_FORMATS[fmt]
