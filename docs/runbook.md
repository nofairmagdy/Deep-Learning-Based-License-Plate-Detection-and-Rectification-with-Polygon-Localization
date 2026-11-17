# Runbook

Commands assume the Docker Compose stack from the repository root. AWS equivalents are
given where they differ.

## Start and stop

```bash
docker compose up -d --build        # start API + Ollama; first start pulls the OCR model (about 3.2 GB)
docker compose ps                   # state and health of each container
docker compose stop                 # stop, keep data
docker compose down                 # stop and remove containers; volumes (review data, OCR model) are kept
docker compose down -v              # also delete volumes: review records and the OCR model are gone
```

Without Docker: `uvicorn app.main:app_factory --factory --port 8000` with Ollama running separately.

AWS: `infrastructure/scripts/deploy.sh <image-tag>`; stop the API with
`aws ecs update-service --cluster alpr --service alpr-api --desired-count 0`; stop GPU
billing by setting `gpu_desired_capacity = 0` and applying.

## Check health

```bash
curl -s localhost:8000/health | jq          # readiness: detectors, OCR, database
curl -s localhost:8000/health/live          # liveness only
curl -s localhost:8000/metrics | grep -E "alpr_(requests_total|results_total|review_pending|requests_in_flight)"
```

| `/health` | Meaning | Action |
|---|---|---|
| 200 `ok` | Everything available | none |
| 200 `degraded` | Detection works; OCR or database does not | see "OCR failures" or "Database" below |
| 503 `unavailable` | Plate detector not loaded | read `errors` in the body; see "Model failures" |

## Inspect logs

Logs are JSON lines on stdout. Every line of a request carries its `request_id`.

```bash
docker compose logs -f api
docker compose logs api | grep '"request_id": "<id>"'            # one request, all stages
docker compose logs api | grep -E '"level": "(ERROR|WARNING)"'   # problems only
docker compose logs ollama --tail 100
```

AWS: `aws logs tail /ecs/alpr/api --follow`, and
`aws logs filter-log-events --log-group-name /ecs/alpr/api --filter-pattern '{ $.request_id = "<id>" }'`.

Useful events: `request_completed` (status code, duration), `stage_completed` (stage,
duration), `stage_failed` (stage, reason), `recognition_completed` (statuses),
`upload_rejected`, `model_unavailable`, `model_download_failed`, `unhandled_error`
(with traceback), `review_decision_recorded`.

Plate text is not logged unless `ALPR_LOG_PLATE_TEXT=true`. To follow one request into
the review store use `GET /reviews/by-request/<request_id>`.

## Troubleshooting

| Symptom | Likely cause | Check | Fix |
|---|---|---|---|
| `/recognize` returns 503 `model_unavailable` | Model file missing or unreadable | `/health` → `errors` | Put the ONNX files into `./models` or set `ALPR_MODEL_SOURCE`; restart the API |
| Every result is `rejected` with `ocr_unavailable` | Ollama down or model not pulled | `/health` → `components.ocr` | `docker compose up -d ollama ollama-pull`; `docker compose exec ollama ollama list` |
| `ocr_timeout` | Model loading (first request), CPU-only OCR, or overload | `docker compose logs ollama`; `alpr_stage_duration_seconds{stage="ocr"}` | Raise `ALPR_OCR_TIMEOUT_S`; give Ollama a GPU; lower `ALPR_MAX_CONCURRENT_REQUESTS` |
| Many `needs_review` with `confidence_unavailable` | Ollama version does not return log-probabilities for this model | Call Ollama directly with `"logprobs": true` | Upgrade Ollama; or set `ALPR_MISSING_CONFIDENCE_POLICY` deliberately |
| Many `needs_review` with `blurry` / `low_resolution` | Input quality, or thresholds too strict for the camera | `plates[].quality` in responses | Tune `ALPR_MIN_SHARPNESS`, `ALPR_MIN_PLATE_HEIGHT_PX` |
| Many `unknown_district` | District list predates a new code | response `validation.district_code` | Add the code to `ALPR_EXTRA_DISTRICT_CODES` |
| No plate found on photos that are already vehicle crops | Vehicle crop removes part of the image | `warnings`, `plates[].vehicle_box` | `ALPR_VEHICLE_DETECTION_ENABLED=false` |
| 413 on normal photos | Limits too low for the camera | error body | Raise `ALPR_MAX_UPLOAD_BYTES` / `ALPR_MAX_IMAGE_PIXELS` |
| Latency grows under load | CPU saturated | `alpr_requests_in_flight`, container CPU | More API tasks (needs PostgreSQL), or disable vehicle detection for cropped inputs |
| `/dashboard` returns 503 | `ALPR_REVIEW_PASSWORD` is empty | environment | Set the password, restart |
| Warning `review_record_not_stored` | Database or image storage not writable | API logs `review_record_failed` | Check the volume or S3 permissions |

## Restart services

```bash
docker compose restart api          # reloads models; takes a few seconds
docker compose restart ollama       # the first request afterwards reloads the OCR model into memory
```

AWS: `aws ecs update-service --cluster alpr --service alpr-api --force-new-deployment`.

## Deploy a new version

Local: `git pull && docker compose up -d --build`.

AWS:

```bash
infrastructure/scripts/build_and_push.sh          # image tagged with the commit SHA
infrastructure/scripts/deploy.sh <sha>            # terraform plan, confirmation, apply, wait until stable
```

The ECS deployment starts new tasks, waits for `/health` to pass at the load balancer
and only then stops the old ones. If the new tasks fail their health checks, the
deployment circuit breaker restores the previous task definition automatically.

After a deployment: `/health` is `ok`, one known image returns the expected result,
`alpr_requests_total{status_code="500"}` stays flat.

## Roll back

```bash
infrastructure/scripts/rollback.sh                # list recent revisions and their image tags
infrastructure/scripts/rollback.sh <older-sha>    # redeploy that image
```

ECR tags are immutable, so an old tag is exactly the old build. Local: `git checkout
<commit> && docker compose up -d --build`.

Database schema: tables are created on startup and this version has no migrations.
Before a future version changes the schema, add a migration tool (Alembic) and take a
backup first, because a schema change cannot be undone by an image rollback.

## Model failures

**Plate or vehicle detector does not load.** `/health` shows the reason. A missing
vehicle detector is not fatal (the plate detector then searches the whole image). For
the plate detector: verify the file and its checksum (`sha256sum models/wpod_fpn_s8.onnx`
against `models/wpod_fpn_s8.export.json`), re-export with
`scripts/export_wpod_onnx.py`, or switch to the PyTorch reference backend with
`ALPR_INFERENCE_BACKEND=torch` (needs `requirements-export.txt` and the `.pth` file;
not available in the slim Docker image).

**A new model version behaves worse.** Model files are versioned artifacts: restore the
previous file (S3 bucket versioning in AWS) and restart the API. Before promoting a
new export run `scripts/export_wpod_onnx.py` (parity must print `PARITY OK`) and
`pytest -m integration`.

**OCR model failures.** The API keeps answering; affected plates are `rejected` with a
retryable reason and are not sent to review. Restart Ollama, check that the model is
listed, check memory (the 3B model needs roughly 4 GB free). To run without OCR on
purpose, set `ALPR_OCR_BACKEND=disabled`.

**Wrong results that look confident.** Do not raise or lower thresholds by feel. Collect
labelled examples and run `scripts/calibrate_confidence.py`; set the accept threshold
from the measured accuracy.

## Data handling

- Review records: SQLite file in the `alpr-data` volume (`/app/data/alpr.db`). Back up
  with `docker compose exec api python -c "import sqlite3; sqlite3.connect('/app/data/alpr.db').backup(sqlite3.connect('/app/data/backup.db'))"`.
- Stored plate crops are deleted after `ALPR_IMAGE_RETENTION_DAYS` at startup (local)
  or by the S3 lifecycle rule (AWS).
- To erase everything about one request, look it up with `/reviews/by-request/<id>`
  and delete the row and its image; there is no API for deletion yet.
