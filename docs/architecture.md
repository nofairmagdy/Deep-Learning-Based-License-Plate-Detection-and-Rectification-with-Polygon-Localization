# Architecture

## What is thesis work and what is new

| Part | Origin |
|---|---|
| WPOD-Net FPN stride-8 model, training, losses, decoders, thesis evaluation (`research/`) | Master's thesis, unchanged in behaviour |
| Letterbox preprocessing, affine decoding, vehicle crop heuristic | Thesis logic, re-implemented in NumPy for serving and parity-tested against `research/` |
| Qwen2.5-VL via Ollama as OCR | Thesis choice; client rewritten (config, timeout, retries, confidence) |
| ONNX export and ONNX Runtime backends, polygon NMS, corner ordering, quality gates, aspect-aware rectification | New |
| German plate validation, decision logic, human review, API, metrics, Docker, AWS | New |

## Request flow

```mermaid
flowchart LR
    C[Client] -->|POST /recognize| API[FastAPI: limits, decode, request ID]
    API --> V[Vehicle detection<br/>YOLOv8n, ONNX Runtime]
    V --> P[Plate detection<br/>WPOD-Net, ONNX Runtime]
    P --> D[Decode affine to polygon<br/>NMS, corner order]
    D --> Q[Quality gates]
    Q --> R[Perspective rectification]
    R --> O[OCR client]
    O -->|HTTP| OL[(Ollama<br/>Qwen2.5-VL 3B)]
    O --> VAL[German format validation]
    VAL --> DEC{Decision}
    DEC -->|accepted| RESP[JSON response]
    DEC -->|needs_review| DB[(Review store<br/>DB + image storage)]
    DEC -->|rejected| RESP
    DB --> RESP
    DB --> DASH[Review dashboard]
```

Vehicle detection through rectification runs in a worker thread (ONNX Runtime releases
the GIL), OCR is an awaited HTTP call, so the event loop is never blocked. A semaphore
(`ALPR_MAX_CONCURRENT_REQUESTS`) bounds how many requests are inside the pipeline at once.

## Components

| Module | Responsibility |
|---|---|
| `app/main.py` | Application factory, lifespan (models are loaded once), request-ID middleware, error handlers |
| `app/api/routes/` | HTTP only: `recognize.py`, `health.py` (health, metrics), `reviews.py` (review API, dashboard) |
| `app/api/images.py` | Upload limits and safe decoding; file type is determined from the bytes |
| `app/pipeline/recognition_pipeline.py` | Orchestrates the stages, records per-stage timings and outcomes |
| `app/pipeline/geometry.py` | Letterbox, softmax, affine decoding, polygon NMS, corner ordering, rectification, sharpness |
| `app/models/plate_detector.py` | WPOD-Net with `OnnxPlateBackend` (default) and `TorchPlateBackend` (fallback, reference) |
| `app/models/vehicle_detector.py` | YOLOv8 on ONNX Runtime with NumPy pre/post-processing; thesis crop heuristic |
| `app/models/ocr_engine.py` | `OcrEngine` protocol, Ollama implementation, confidence from token log-probabilities |
| `app/services/validation.py` | German plate format validation (no OCR knowledge) |
| `app/services/decision.py` | accepted / needs_review / rejected from confidence, validation and quality flags |
| `app/services/review_service.py`, `app/database/` | Review records, decisions, audit trail |
| `app/services/storage.py` | Image storage (local directory or S3) behind one interface |
| `app/model_store.py` | Downloads missing model files at startup, verifies SHA-256 |
| `app/core/` | Settings (environment variables), JSON logging, Prometheus metrics |

OCR recognition and format validation are separate on purpose: the OCR engine returns
text and a confidence, the validator knows nothing about images, and the decision
module combines them.

## Design decisions

### Decoder clamp: `loss` instead of the thesis top-k decoder

The affine head predicts `x = ax·u + bx·v + cx`, `y = ay·u + by·v + cy`. Training
(`research/losses.py`) and the original decoder (`research/decoding.py`) clamp the two
scale terms `ax` and `by` to be non-negative. `research/decoding_top_k.py`, used by
`eval_test_top_k.py` and `infer_top_k.py`, clamps `ax` and `ay` instead. `ay` is the
term that tilts the top edge, so every plate whose right side is higher than its left
is decoded as a flat box.

Measured with the thesis evaluation on the 3,135 annotated THI Day01/02 test images
(see `docs/benchmarking.md`): the tilt term is negative for 56 % of detections. With
the loss-consistent clamp, detection at IoU 0.5 is unchanged (F1 0.890 both), but the
polygons fit better: mean IoU 0.722 → 0.747, and at IoU 0.7 F1 0.804 → 0.832. The
service therefore defaults to `ALPR_DECODER_CLAMP=loss`. `thesis` reproduces the
thesis decoder exactly and remains available; the thesis numbers are reproducible
with it.

### Corner order is fixed geometrically

The network does not guarantee that the four decoded points come out as TL, TR, BR, BL.
For strongly tilted plates it sometimes uses a parameterisation that is rotated by one
corner, which rotates the rectified crop by 90°. The detector reorders corners
clockwise starting at the top-left (`geometry.canonical_corner_order`). On the THI test
crops this affected 7 of 2,861 detections.

### Rectification size follows the plate

The thesis warps to 220×70, the 440×140 mm ratio of Chinese plates (CCPD). German
single-line plates are 520×110 mm. `ALPR_RECTIFY_MODE=aspect` (default) derives the
output width from the detected quadrilateral at a fixed height of 96 px, which also
handles two-line plates; `fixed` restores 220×70. Which of the two gives better OCR
accuracy has not been measured (no OCR backend was available during development).

### Two deployable units

The API container is CPU-only and small: both detectors run on ONNX Runtime, so the
image contains neither PyTorch nor Ultralytics. The vision-language model is served
by Ollama as a separate service because it has a different resource profile (several
GB, wants a GPU) and release cycle. The API reaches it over HTTP with timeout,
retries and a health probe, and degrades cleanly when it is down.

### Confidence

`ocr_confidence` is the probability of the least certain character token reported by
the model (`ALPR_OCR_CONFIDENCE_METRIC=min`; `mean` gives the geometric mean). It is
the model's own estimate and is not calibrated. The thresholds 0.90 and 0.50 are
starting points. `scripts/calibrate_confidence.py` measures accuracy per confidence
band on labelled plates so the thresholds can be set from data. If the backend returns
no log-probabilities, results go to review (or are rejected, by policy); they are never
auto-accepted.

### Decision rules

| Condition | Status |
|---|---|
| confidence ≥ accept threshold, format valid, no flags | `accepted` |
| confidence between the thresholds, or any of: invalid format, ambiguous segmentation, unknown district, suspicious letter pair, special format, quality warning, missing confidence | `needs_review` |
| confidence < review threshold, OCR could not read the plate, OCR backend failed, or polygon unusable | `rejected` |

High confidence never overrides a validation problem.

### Review store

SQLAlchemy with SQLite by default: one file, no extra service, adequate for a single
API task with a low write rate (WAL mode). The same code runs on PostgreSQL by setting
`ALPR_DB_HOST` or `ALPR_DATABASE_URL`, which is what the AWS configuration offers
(`enable_rds`), and is required as soon as more than one API task runs. The database
holds metadata and storage keys only; images live in a private directory or S3 prefix
under random names and are served solely through authenticated endpoints. Every
decision appends a row to `review_audit`. Records are linked to requests by
`request_id`.

### Privacy

Licence plates are personal data under the GDPR.

- Logs contain request IDs, stages, durations and outcomes; plate text only if
  `ALPR_LOG_PLATE_TEXT=true`. Images are never logged.
- By default only `needs_review` results are persisted, with the rectified crop only.
- Stored images are deleted after `ALPR_IMAGE_RETENTION_DAYS` (S3 lifecycle rule in AWS).
- No real plate images are in the repository; tests draw synthetic plates.

## Failure handling

| Situation | Behaviour |
|---|---|
| No vehicle found | Plate detector runs on the whole image (`ALPR_FALLBACK_TO_FULL_IMAGE`); warning `no_vehicle_detected` |
| No plate found | 200, `status: rejected`, reason `no_plate_detected` |
| Several vehicles or plates | Every plate is reported in `plates[]`; the best one is repeated at the top level |
| Polygon self-intersecting, tiny or mostly outside the image | Rejected before OCR (`invalid_polygon`, `polygon_too_small`, `plate_outside_image`) |
| Low resolution, blur, unusual aspect ratio, plate cut by the border | OCR still runs; the flag forces `needs_review` |
| OCR timeout, unreachable, error | 200, `rejected`, reason `ocr_timeout` / `ocr_unavailable` / `ocr_failed`, `retryable: true` |
| OCR answers "unreadable" | `rejected`, reason `ocr_unreadable` |
| Model file missing at startup | Service starts, `/health` returns 503 with the reason, `/recognize` returns 503 |
| Review store unavailable | Recognition continues; warning `review_record_not_stored` |

## Deployment architecture (AWS)

```mermaid
flowchart TB
    U[Client] -->|HTTPS| ALB[Application Load Balancer]
    subgraph VPC
      ALB --> API[ECS Fargate: API task<br/>1 vCPU, 2 GB, CPU only]
      API -->|Service Connect| OLL[ECS on EC2 GPU: Ollama<br/>g4dn.xlarge, optional]
      API --> RDS[(RDS PostgreSQL<br/>optional)]
    end
    API --> S3[(S3: models/, review/)]
    API --> CW[CloudWatch Logs]
    ECR[(ECR)] --> API
    SM[Secrets Manager] --> API
```

Details and the reason Fargate cannot host the OCR model with a GPU are in
`docs/aws-deployment.md`.
