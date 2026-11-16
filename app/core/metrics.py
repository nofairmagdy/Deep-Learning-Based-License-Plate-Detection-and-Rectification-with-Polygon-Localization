"""Prometheus metrics. One registry per application instance so tests stay isolated."""
from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120)
STAGES = ("vehicle_detection", "plate_detection", "rectification", "ocr", "validation", "total")


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter("alpr_requests_total", "Recognition requests by HTTP status",
                                ["status_code"], registry=self.registry)
        self.results = Counter("alpr_results_total", "Per-plate outcomes", ["status"], registry=self.registry)
        self.stage_seconds = Histogram("alpr_stage_duration_seconds", "Latency per pipeline stage",
                                       ["stage"], buckets=_LATENCY_BUCKETS, registry=self.registry)
        self.stage_failures = Counter("alpr_stage_failures_total", "Stage failures", ["stage", "reason"],
                                      registry=self.registry)
        self.in_flight = Gauge("alpr_requests_in_flight", "Requests currently being processed", registry=self.registry)
        self.review_decisions = Counter("alpr_review_decisions_total", "Human review decisions", ["decision"],
                                        registry=self.registry)
        self.review_pending = Gauge("alpr_review_pending", "Records waiting for human review", registry=self.registry)

    def observe_stage(self, stage: str, seconds: float) -> None:
        self.stage_seconds.labels(stage=stage).observe(seconds)
