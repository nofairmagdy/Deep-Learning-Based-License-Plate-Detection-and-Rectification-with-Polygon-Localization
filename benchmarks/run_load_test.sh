#!/usr/bin/env bash
# Starts a stub OCR backend and the API, runs Locust headless, stops both.
# Usage: benchmarks/run_load_test.sh [users] [duration] [stub_delay_ms] [label]
# Environment: ALPR_BENCH_IMAGES (optional folder of .jpg), any ALPR_* setting.
set -euo pipefail
cd "$(dirname "$0")/.."
USERS="${1:-4}"; DURATION="${2:-60s}"; DELAY="${3:-0}"; LABEL="${4:-load_u${USERS}_ocr${DELAY}ms}"
mkdir -p benchmarks/results
TMP="$(mktemp -d)"
STUB_DELAY_MS="$DELAY" python -m uvicorn benchmarks.stub_ollama:app --port 11435 --log-level warning &
STUB=$!
ALPR_OLLAMA_URL=http://127.0.0.1:11435 ALPR_DATABASE_URL="sqlite:///$TMP/bench.db" ALPR_STORAGE_DIR="$TMP/img" \
ALPR_LOG_LEVEL=WARNING python -m uvicorn app.main:app_factory --factory --port 8010 --log-level warning &
API=$!
trap 'kill $STUB $API 2>/dev/null || true; rm -rf "$TMP"' EXIT
for _ in $(seq 1 60); do curl -fsS http://127.0.0.1:8010/health >/dev/null 2>&1 && break; sleep 0.5; done
curl -fsS http://127.0.0.1:8010/health >/dev/null
python -m locust -f benchmarks/locustfile.py --host http://127.0.0.1:8010 --headless \
  -u "$USERS" -r "$USERS" -t "$DURATION" --csv "benchmarks/results/$LABEL" --only-summary
curl -fsS http://127.0.0.1:8010/metrics > "benchmarks/results/${LABEL}_metrics.txt"
python benchmarks/summarize_load.py "benchmarks/results/$LABEL" "$USERS" "$DURATION" "$DELAY"
