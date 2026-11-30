"""Turn Locust's *_stats.csv into a small JSON summary next to it."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.common import environment  # noqa: E402

prefix, users, duration, delay = sys.argv[1:5]
rows = list(csv.DictReader(open(f"{prefix}_stats.csv", newline="")))
row = next(r for r in rows if r["Name"] == "POST /recognize")
summary = {
    "benchmark": "http_load_locust",
    "endpoint": "POST /recognize",
    "users": int(users),
    "duration": duration,
    "ocr_backend": f"stub with {delay} ms artificial delay (not a real OCR model)",
    "requests": int(row["Request Count"]),
    "failures": int(row["Failure Count"]),
    "throughput_rps": round(float(row["Requests/s"]), 2),
    "latency_ms": {
        "mean": round(float(row["Average Response Time"]), 1),
        "p50": float(row["50%"]),
        "p95": float(row["95%"]),
        "p99": float(row["99%"]),
        "max": round(float(row["Max Response Time"]), 1),
    },
    "environment": environment(),
}
Path(f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
