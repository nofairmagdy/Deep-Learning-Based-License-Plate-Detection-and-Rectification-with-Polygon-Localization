# German ALPR service

A licence plate recognition service for German plates, built on the WPOD-Net polygon
detector from my Master's thesis *Deep Learning-Based License Plate Detection and
Rectification with Polygon Localization* (Technische Hochschule Ingolstadt).

```
image → vehicle detection → plate detection → polygon → rectification → OCR → German format validation → decision
          YOLOv8n            WPOD-Net FPN s8                              Qwen2.5-VL      accepted / needs_review / rejected
```

The thesis code is in [`research/`](research/README.md). Everything else in this
repository turns it into a service: a REST API, ONNX inference, validation,
confidence-based decisions with human review, tests, Docker and AWS configuration.

## Status

| Area | State |
|---|---|
| Detection, polygon decoding, rectification | Implemented; measured on 3,159 THI test crops |
| ONNX export of WPOD-Net | Implemented; outputs match PyTorch to 6e-05 on 500 images |
| API, validation, decisions, review workflow, metrics | Implemented; 147 automated tests |
| OCR with Qwen2.5-VL through Ollama | Client implemented and tested against the documented API with mocked responses. **Not yet run against a real model**: reading accuracy, OCR latency and confidence calibration are unmeasured |
| Docker image and Compose stack | Written; Compose files validated; the service was run from exactly the files the image contains, in an environment with only the runtime requirements. **Image not yet built** (no registry access in the development environment); CI builds and smoke-tests it |
| AWS (Terraform) | Written; parses and all references resolve. **Not validated against the AWS provider, planned or applied** |

Details and all numbers: [`docs/benchmarking.md`](docs/benchmarking.md).

## Features

- `POST /recognize`: upload an image, get a structured JSON result with per-stage flags and timings
- Three-way decision with configurable thresholds; uncertain results are stored for human review
- Review API and a small dashboard: approve, correct or reject, with an audit trail keyed by request ID
- German plate validation: district codes, standard / E / H formats, seasonal period, special formats,
  ambiguity detection, suggestions for commonly confused characters. Format plausibility only, no registry lookup
- Quality gates: polygon sanity, resolution, blur, truncation
- `GET /health`, `GET /metrics` (Prometheus), JSON logs with request IDs, no plate text in logs by default
- Both detectors on ONNX Runtime (CPU); the original PyTorch model remains as reference and fallback
- Handles: no vehicle, no plate, several plates, bad polygons, OCR timeouts, corrupt or oversized uploads, missing models

## Findings from building it

1. **Decoder mismatch.** `research/decoding_top_k.py` clamps a different affine term
   than the training loss, which flattens plates tilted in one direction (56 % of
   detections are affected). With the thesis evaluation on 3,135 annotated test images,
   the loss-consistent clamp leaves detection at IoU 0.5 unchanged (F1 0.890) but fits
   the polygons better: mean IoU 0.722 → 0.747, F1 at IoU 0.7 0.804 → 0.832.
   The service uses the loss-consistent clamp; the thesis behaviour is one setting away.
2. **Corner order.** The network occasionally returns the four corners rotated by one
   position, which rotates the rectified crop. Corners are now ordered geometrically.
3. **Rectification ratio.** The thesis warps to 220×70, the ratio of Chinese plates.
   The service derives the size from the detected polygon.
4. **ONNX.** Same outputs as PyTorch; 13 % to 44 % faster forward pass on a 2-vCPU
   machine depending on threading. The main benefit is an API image without PyTorch.

## Quick start (local)

Requirements: Python 3.11+, the two ONNX files in `models/` ([how to get them](models/README.md)),
and for OCR an [Ollama](https://ollama.com) server with `ollama pull qwen2.5vl:3b`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                      # set ALPR_REVIEW_PASSWORD to enable the dashboard
uvicorn app.main:app_factory --factory --port 8000
```

```bash
curl -s localhost:8000/health | jq
curl -s -X POST localhost:8000/recognize -F "file=@car.jpg" | jq
```

- Swagger UI: http://localhost:8000/docs
- Review dashboard: http://localhost:8000/dashboard

Without Ollama the service still starts; set `ALPR_OCR_BACKEND=disabled` to get
detection and rectification only.

## Docker

```bash
cp .env.example .env                      # set ALPR_REVIEW_PASSWORD
# put wpod_fpn_s8.onnx and yolov8n.onnx into ./models
docker compose up --build
```

This starts the API and an Ollama container and pulls the OCR model (about 3.2 GB) into
a volume on first start. Model weights are mounted, not baked into the image.

| | CPU | GPU |
|---|---|---|
| API container | Sufficient: about 0.13 s per image without OCR on 2 vCPUs | Not used |
| Ollama with `qwen2.5vl:3b` | Works, expected to be slow (not measured) | Recommended: `docker compose -f docker-compose.yml -f docker/docker-compose.gpu.yml up` with the NVIDIA Container Toolkit; the model needs roughly 4 GB of memory |

`scripts/docker_smoke_test.sh` builds the image, starts it with a stub OCR backend and
checks health, metrics and one recognition.

## Configuration

All settings are environment variables with the prefix `ALPR_` (see
[`.env.example`](.env.example) and `app/core/config.py`). The ones you are most likely
to change:

| Variable | Default | Purpose |
|---|---|---|
| `ALPR_ACCEPT_THRESHOLD` / `ALPR_REVIEW_THRESHOLD` | 0.90 / 0.50 | Confidence bands. Starting points, not calibrated |
| `ALPR_VEHICLE_DETECTION_ENABLED` | true | Turn off when clients send vehicle crops |
| `ALPR_DECODER_CLAMP` | loss | `thesis` reproduces the thesis decoder |
| `ALPR_OLLAMA_URL`, `ALPR_OLLAMA_MODEL` | localhost:11434, qwen2.5vl:3b | OCR backend |
| `ALPR_REVIEW_PASSWORD` | empty | Required to enable review endpoints |
| `ALPR_DATABASE_URL` | SQLite file | Use PostgreSQL for more than one API instance |

## Tests

```bash
pip install -r requirements-dev.txt
pytest                         # 147 tests; model tests skip themselves if models/ is empty
pytest -m "not torch"          # without PyTorch installed
```

API tests run the real pipeline, validation, decision and review code with fake model
backends, so they need no weights and no Ollama. Integration tests use the real ONNX
models on synthetic plates. No real plate images are stored in this repository.

## Benchmarks

```bash
python benchmarks/benchmark_wpod.py --images DIR          # PyTorch vs ONNX Runtime
python benchmarks/benchmark_pipeline.py --images DIR --ocr ollama
benchmarks/run_load_test.sh 4 60s                         # Locust against a stub OCR backend
python scripts/calibrate_confidence.py --images DIR --labels labels.csv
```

## AWS

Terraform for ECS Fargate (API), ECR, S3, CloudWatch, Secrets Manager, least-privilege
IAM, and an optional GPU instance for Ollama is in `infrastructure/terraform`. Fargate
has no GPUs, so the OCR model runs on EC2 capacity. Nothing is created until you run
the scripts and confirm. See [`docs/aws-deployment.md`](docs/aws-deployment.md).

## Documentation

| | |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | Components, data flow, design decisions, failure handling |
| [`docs/api.md`](docs/api.md) | Endpoints, response fields, errors |
| [`docs/benchmarking.md`](docs/benchmarking.md) | Method, hardware, measured results, what is still unmeasured |
| [`docs/runbook.md`](docs/runbook.md) | Operate, troubleshoot, deploy, roll back |
| [`docs/aws-deployment.md`](docs/aws-deployment.md) | AWS architecture, procedure, costs |

## Repository layout

```
app/            API, pipeline, model backends, validation, review, database
dashboard/      Review dashboard template
research/       Thesis code: training, evaluation, original inference scripts
scripts/        ONNX export, studies, calibration, Docker smoke test
benchmarks/     Latency benchmarks, Locust load test, results
tests/          Unit, API and model integration tests
infrastructure/ Terraform and deployment scripts for AWS
docker/         Compose overlays (GPU, stub OCR)
models/         Model files (not in git)
docs/           Documentation
```

## Licensing notes

- This repository has no licence file yet; choose one before others reuse the code.
- YOLOv8 and its weights are published by Ultralytics under AGPL-3.0. That matters if
  you offer this as a network service; consider a detector with a different licence if
  AGPL does not fit.
- The district code list comes from [Octoate/KfzKennzeichen](https://github.com/Octoate/KfzKennzeichen) (MIT, data from 2014).
- Licence plates are personal data under the GDPR. Review stored images and retention
  settings before processing real traffic.
