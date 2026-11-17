# API

Interactive documentation is served at `/docs` (Swagger UI) and `/openapi.json`.

## POST /recognize

Multipart upload with one field, `file`: a JPEG, PNG, WebP or BMP image up to
`ALPR_MAX_UPLOAD_BYTES` (default 8 MB) and `ALPR_MAX_IMAGE_PIXELS` (default 40 MP).

```bash
curl -s -X POST http://localhost:8000/recognize -F "file=@car.jpg" | jq
```

An optional `X-Request-ID` header (8-64 characters of `A-Z a-z 0-9 . _ -`) is used as
the request ID; otherwise one is generated. The ID is returned in the body and in the
`X-Request-ID` response header and appears in every log line of the request.

### Response (200)

Illustrative values; the structure is exact.

```json
{
  "request_id": "9b2f0c3d6a4e4f0f8a1b7c2d3e4f5a6b",
  "status": "accepted",
  "plate_text": "IN AB 1234",
  "ocr_confidence": 0.96,
  "format_valid": true,
  "processing_time_ms": 185.0,
  "reasons": [],
  "retryable": false,
  "pipeline": {
    "vehicle_detected": true,
    "plate_detected": true,
    "rectification_successful": true,
    "ocr_successful": true
  },
  "review_id": null,
  "plates": [
    {
      "plate_index": 0,
      "status": "accepted",
      "reasons": [],
      "plate_text": "IN AB 1234",
      "ocr_confidence": 0.96,
      "format_valid": true,
      "detection_score": 0.9991,
      "polygon": [[210.4, 322.6], [429.8, 323.1], [429.5, 368.7], [210.1, 368.2]],
      "vehicle_box": [80.0, 120.0, 560.0, 420.0],
      "quality": {"width_px": 219.4, "height_px": 45.6, "area_px": 10005.1, "aspect_ratio": 4.81,
                  "corners_outside_image": 0, "sharpness": 412.3, "flags": []},
      "validation": {"normalized": "IN AB 1234", "format_valid": true, "plate_type": "standard",
                     "district_code": "IN", "district_name": "Ingolstadt", "district_known": true,
                     "ambiguous": false, "alternative_readings": [], "seasonal_period": null,
                     "suggested_correction": null, "flags": []},
      "pipeline": {"vehicle_detected": true, "plate_detected": true,
                   "rectification_successful": true, "ocr_successful": true},
      "review_id": null
    }
  ],
  "warnings": [],
  "timings_ms": {"vehicle_detection": 98.1, "plate_detection": 24.3, "rectification": 0.7,
                 "ocr": 61.0, "validation": 0.1, "total": 184.6},
  "image": {"width": 640, "height": 480, "format": "jpg"}
}
```

| Field | Meaning |
|---|---|
| `status` | `accepted`, `needs_review` or `rejected` (see below) |
| `plate_text` | Canonical form `DISTRICT LETTERS DIGITS[E|H]`; `null` if nothing was read |
| `ocr_confidence` | Token probability reported by the OCR model, not calibrated; `null` if unavailable |
| `format_valid` | The text is a possible German plate format. It does not mean the registration exists |
| `reasons` | Why the status is not `accepted` |
| `retryable` | `true` when the cause was a temporary OCR backend problem |
| `review_id` | ID of the stored review record for `needs_review` results |
| `plates` | One entry per detected plate; the top-level fields repeat the best one |
| `polygon` | Plate corners TL, TR, BR, BL in pixels of the uploaded image |

A request that was processed returns 200 even if no plate was found or OCR failed; the
outcome is in `status` and `reasons`. HTTP error codes are reserved for requests that
could not be processed.

### Reasons

`low_confidence`, `medium_confidence`, `confidence_unavailable`, `invalid_format`,
`ambiguous_segmentation`, `unknown_district`, `suspicious_letter_combination`,
`special_format`, `country_code_removed`, `separator_ignored`, `correction_suggested`,
`low_resolution`, `blurry`, `unusual_aspect_ratio`, `plate_truncated_by_image_border`,
`invalid_polygon`, `polygon_too_small`, `plate_outside_image`, `rectification_failed`,
`no_plate_detected`, `ocr_timeout`, `ocr_unavailable`, `ocr_failed`, `ocr_unreadable`.

### Errors

All errors share one body:

```json
{"request_id": "…", "error": "unsupported_media_type", "detail": "file is not a supported image (JPEG, PNG, WebP or BMP)"}
```

| Status | `error` | When |
|---|---|---|
| 400 | `empty_file` | Zero-byte upload |
| 413 | `file_too_large`, `image_too_large` | Over the byte or pixel limit |
| 415 | `unsupported_media_type` | Not an image, or a format other than JPEG/PNG/WebP/BMP (decided from the bytes) |
| 422 | `corrupted_image`, `image_too_small`, `invalid_request` | Truncated data, side under 32 px, missing `file` field |
| 503 | `model_unavailable` | Detectors are not loaded (see `/health`) |
| 500 | `internal_error` | Unexpected failure; details are in the logs under the request ID, never in the response |

## GET /health

Readiness. 200 with `status: ok` when detectors, OCR and database are available;
200 with `status: degraded` when detection works but OCR or the database does not;
503 with `status: unavailable` when the plate detector is not loaded.

```json
{
  "status": "degraded",
  "components": {
    "plate_detector": {"loaded": true},
    "vehicle_detector": {"loaded": true, "enabled": true},
    "ocr": {"backend": "ollama", "model": "qwen2.5vl:3b", "reachable": false, "model_available": false, "detail": "ConnectError"},
    "database": {"reachable": true}
  },
  "errors": {},
  "models": {"plate_detector": "wpod-net fpn s8 / onnxruntime / clamp=loss", "vehicle_detector": "yolov8n.onnx / onnxruntime"}
}
```

`GET /health/live` is a liveness probe that only says the process is running.

## GET /metrics

Prometheus text format.

| Metric | Type | Labels |
|---|---|---|
| `alpr_requests_total` | counter | `status_code` |
| `alpr_results_total` | counter | `status` (`accepted`, `needs_review`, `rejected`, `no_plate`) |
| `alpr_stage_duration_seconds` | histogram | `stage` (`vehicle_detection`, `plate_detection`, `rectification`, `ocr`, `validation`, `total`) |
| `alpr_stage_failures_total` | counter | `stage`, `reason` |
| `alpr_requests_in_flight` | gauge | |
| `alpr_review_pending` | gauge | |
| `alpr_review_decisions_total` | counter | `decision` |

Percentiles come from the histogram, for example
`histogram_quantile(0.95, sum by (le, stage) (rate(alpr_stage_duration_seconds_bucket[5m])))`.

## Review endpoints

HTTP Basic authentication with `ALPR_REVIEW_USERNAME` / `ALPR_REVIEW_PASSWORD`. Without
a password the endpoints answer 503.

| Endpoint | Purpose |
|---|---|
| `GET /reviews?state=pending|approved|corrected|rejected|any&limit=&offset=` | List records |
| `GET /reviews/{id}` | One record with its audit trail |
| `GET /reviews/by-request/{request_id}` | Trace a request to its records |
| `GET /reviews/{id}/image` | Rectified plate crop (PNG, `Cache-Control: no-store`) |
| `POST /reviews/{id}/decision` | Body `{"action": "approve"|"correct"|"reject", "corrected_text": "…", "note": "…"}` |
| `GET /dashboard` | Browser UI for the same workflow |

```bash
curl -s -u reviewer:$ALPR_REVIEW_PASSWORD -X POST http://localhost:8000/reviews/17/decision \
  -H 'Content-Type: application/json' -d '{"action": "correct", "corrected_text": "IN AB 1234"}'
```

A decision on a record that is not pending returns 409. `correct` without text
returns 409. Corrected text is normalised and its format validity is stored with the
decision; a reviewer may store a text that is not a valid German format (for example a
foreign plate).
