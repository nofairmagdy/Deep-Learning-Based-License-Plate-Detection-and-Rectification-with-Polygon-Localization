"""Load test for POST /recognize.

    locust -f benchmarks/locustfile.py --host http://localhost:8000 --headless \
           -u 4 -r 4 -t 60s --csv benchmarks/results/load

Images: set ALPR_BENCH_IMAGES to a folder of .jpg files; otherwise synthetic scenes
are generated. Users send requests back-to-back (no think time) to find the
throughput ceiling. A response counts as a failure when the HTTP status is not 200.
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import cv2
from locust import HttpUser, constant, task

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _load_payloads() -> list[bytes]:
    folder = os.getenv("ALPR_BENCH_IMAGES")
    limit = int(os.getenv("ALPR_BENCH_LIMIT", "200"))
    if folder:
        return [p.read_bytes() for p in sorted(Path(folder).glob("*.jpg"))[:limit]]
    from tests.synthetic import scene_with_plate

    out = []
    for i in range(50):
        img, _ = scene_with_plate(angle_deg=(i % 9) - 4, plate_width=150 + 10 * (i % 8), seed=i)
        out.append(cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tobytes())
    return out


PAYLOADS = _load_payloads()


class RecognizeUser(HttpUser):
    wait_time = constant(0)

    @task
    def recognize(self) -> None:
        data = random.choice(PAYLOADS)
        with self.client.post("/recognize", files={"file": ("car.jpg", data, "image/jpeg")},
                              catch_response=True, name="POST /recognize") as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
            else:
                resp.success()
