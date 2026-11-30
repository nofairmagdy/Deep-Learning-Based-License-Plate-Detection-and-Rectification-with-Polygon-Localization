#!/usr/bin/env bash
# Builds the image, starts the stack with a stub OCR backend and checks that the
# container answers /health, /metrics and /recognize. Needs ./models to contain the
# two ONNX files; without them the test still verifies the 503 degradation path.
set -euo pipefail
cd "$(dirname "$0")/.."
COMPOSE=(docker compose -f docker-compose.yml -f docker/docker-compose.stub.yml -p alpr-smoke)
cleanup() { "${COMPOSE[@]}" down -v --remove-orphans >/dev/null 2>&1 || true; }
trap cleanup EXIT
export ALPR_REVIEW_PASSWORD="${ALPR_REVIEW_PASSWORD:-smoke-test}"
mkdir -p models
"${COMPOSE[@]}" up --build -d
for _ in $(seq 1 90); do curl -fsS http://localhost:8000/health/live >/dev/null 2>&1 && break; sleep 1; done
curl -fsS http://localhost:8000/health/live
echo
[ "$(docker inspect -f '{{.Config.User}}' "$("${COMPOSE[@]}" ps -q api)")" = "alpr" ] || { echo "container must not run as root"; exit 1; }
curl -fsS http://localhost:8000/metrics | grep -q alpr_requests_in_flight
python3 - <<'PY'
import json, sys, urllib.request, urllib.error
sys.path.insert(0, ".")
import cv2
from tests.synthetic import scene_with_plate
img, _ = scene_with_plate("IN AB 1234")
data = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tobytes()
boundary = "smoke"
body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="car.jpg"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
req = urllib.request.Request("http://localhost:8000/recognize", data=body,
                             headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
health = json.load(urllib.request.urlopen("http://localhost:8000/health")) if True else None
try:
    resp = json.load(urllib.request.urlopen(req, timeout=60))
    print(json.dumps({k: resp[k] for k in ("status", "plate_text", "ocr_confidence", "pipeline")}))
    assert resp["pipeline"]["plate_detected"] and resp["plate_text"] == "IN AB 1234", resp
except urllib.error.HTTPError as e:
    assert e.code == 503, e.code
    print("models not mounted: /recognize answered 503 as designed")
PY
echo "docker smoke test passed"
