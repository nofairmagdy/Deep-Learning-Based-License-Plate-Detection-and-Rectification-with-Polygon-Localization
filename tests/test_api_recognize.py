"""POST /recognize through the real API + pipeline with fake model backends."""

import io

import numpy as np
from PIL import Image

from app.models.vehicle_detector import VehicleBox
from tests.conftest import REVIEW_AUTH, FakeOcr, OcrTimeoutError, OcrUnavailableError, jpg_bytes, ocr, png_bytes
from tests.synthetic import scene_with_plate


def post(client, data: bytes, name="car.png", ctype="image/png", **kw):
    return client.post("/recognize", files={"file": (name, data, ctype)}, **kw)


def test_valid_plate_is_accepted(make_client, scene):
    img, quad = scene
    r = post(make_client([quad]), png_bytes(img))
    body = r.json()
    assert r.status_code == 200
    assert body["status"] == "accepted" and body["plate_text"] == "IN AB 1234"
    assert body["ocr_confidence"] == 0.97 and body["format_valid"] is True and body["reasons"] == []
    assert body["pipeline"] == {
        "vehicle_detected": True,
        "plate_detected": True,
        "rectification_successful": True,
        "ocr_successful": True,
    }
    assert body["review_id"] is None and body["retryable"] is False
    assert len(body["request_id"]) == 32 and r.headers["x-request-id"] == body["request_id"]
    assert body["processing_time_ms"] > 0
    assert {"plate_detection", "rectification", "ocr", "validation", "total"} <= set(body["timings_ms"])
    plate = body["plates"][0]
    assert plate["validation"]["district_name"] == "Ingolstadt" and len(plate["polygon"]) == 4


def test_jpeg_upload_and_client_request_id(make_client, scene):
    img, quad = scene
    r = post(make_client([quad]), jpg_bytes(img), "car.jpg", "image/jpeg", headers={"X-Request-ID": "client-req-0001"})
    assert r.status_code == 200 and r.json()["request_id"] == "client-req-0001" and r.json()["image"]["format"] == "jpg"


def test_unsafe_client_request_id_is_replaced(make_client, scene):
    img, quad = scene
    r = post(make_client([quad]), png_bytes(img), headers={"X-Request-ID": "bad id\twith spaces"})
    assert r.json()["request_id"] != "bad id\twith spaces" and len(r.json()["request_id"]) == 32


def test_invalid_plate_format_goes_to_review(make_client, scene):
    img, quad = scene
    client = make_client([quad], FakeOcr([ocr("IN-AB 0123", 0.99)]))
    body = post(client, png_bytes(img)).json()
    assert body["status"] == "needs_review" and body["format_valid"] is False
    assert "invalid_format" in body["reasons"] and body["review_id"] is not None


def test_low_ocr_confidence_is_rejected(make_client, scene):
    img, quad = scene
    body = post(make_client([quad], FakeOcr([ocr("IN-AB 1234", 0.2)])), png_bytes(img)).json()
    assert body["status"] == "rejected" and body["reasons"] == ["low_confidence"] and body["review_id"] is None
    assert body["ocr_confidence"] == 0.2


def test_medium_confidence_creates_traceable_review_record(make_client, scene):
    img, quad = scene
    client = make_client([quad], FakeOcr([ocr("IN-AB 1234", 0.7)]))
    body = post(client, png_bytes(img)).json()
    assert body["status"] == "needs_review" and body["reasons"] == ["medium_confidence"]
    records = client.get(f"/reviews/by-request/{body['request_id']}", auth=REVIEW_AUTH).json()
    assert [r["id"] for r in records] == [body["review_id"]] and records[0]["review_state"] == "pending"


def test_thresholds_come_from_configuration(make_client, scene):
    img, quad = scene
    client = make_client([quad], FakeOcr([ocr("IN-AB 1234", 0.7)]), accept_threshold=0.6)
    assert post(client, png_bytes(img)).json()["status"] == "accepted"


def test_missing_confidence_goes_to_review(make_client, scene):
    img, quad = scene
    body = post(make_client([quad], FakeOcr([ocr("IN-AB 1234", None)])), png_bytes(img)).json()
    assert body["status"] == "needs_review" and "confidence_unavailable" in body["reasons"]
    assert body["ocr_confidence"] is None


def test_no_plate_detected(make_client, scene):
    img, _ = scene
    body = post(make_client([]), png_bytes(img)).json()
    assert body["status"] == "rejected" and body["reasons"] == ["no_plate_detected"] and body["plate_text"] is None
    assert body["pipeline"]["plate_detected"] is False and body["plates"] == []
    assert "no_plate_detected" in body["warnings"]


def test_no_vehicle_falls_back_to_full_image(make_client, scene):
    img, quad = scene
    body = post(make_client([quad], vehicles=[]), png_bytes(img)).json()
    assert body["status"] == "accepted" and body["pipeline"]["vehicle_detected"] is False
    assert "no_vehicle_detected" in body["warnings"]


def test_multiple_plates_are_all_reported(make_client):
    img, q1 = scene_with_plate("IN AB 1234", center=(200, 340), plate_width=180)
    _, q2 = scene_with_plate("M XY 99", center=(470, 150), plate_width=150)
    client = make_client([q1, q2], FakeOcr([ocr("IN-AB 1234", 0.96), ocr("M-XY 99", 0.7)]))
    body = post(client, png_bytes(img)).json()
    assert [p["plate_text"] for p in body["plates"]] == ["IN AB 1234", "M XY 99"]
    assert [p["status"] for p in body["plates"]] == ["accepted", "needs_review"]
    assert body["plate_text"] == "IN AB 1234" and "multiple_plates_detected" in body["warnings"]


def test_same_plate_from_two_vehicle_boxes_is_reported_once(make_client, scene):
    img, quad = scene
    vehicles = [VehicleBox(0, 0, 640, 480, 0.9, 2), VehicleBox(5, 5, 630, 470, 0.8, 7)]
    body = post(make_client([quad], vehicles=vehicles), png_bytes(img)).json()
    assert len(body["plates"]) == 1


def test_incorrect_polygon_is_rejected_before_ocr(make_client, scene):
    img, quad = scene
    fake = FakeOcr()
    body = post(make_client([quad[[0, 2, 1, 3]]], fake), png_bytes(img)).json()  # self-intersecting
    assert body["status"] == "rejected" and body["reasons"] == ["invalid_polygon"]
    assert body["pipeline"]["rectification_successful"] is False and fake.calls == 0


def test_polygon_outside_image_is_rejected(make_client, scene):
    img, quad = scene
    body = post(make_client([quad + [600, 0]]), png_bytes(img)).json()
    assert body["reasons"] == ["plate_outside_image"]


def test_low_resolution_plate_is_flagged_for_review(make_client):
    img, quad = scene_with_plate("IN AB 1234", plate_width=40)
    body = post(make_client([quad]), png_bytes(img)).json()
    assert body["status"] == "needs_review" and "low_resolution" in body["reasons"]


def test_blurry_plate_is_flagged_for_review(make_client, scene):
    import cv2

    img, quad = scene
    body = post(make_client([quad]), png_bytes(cv2.GaussianBlur(img, (41, 41), 15))).json()
    assert body["status"] == "needs_review" and "blurry" in body["reasons"]


def test_ocr_timeout_is_reported_as_retryable(make_client, scene):
    img, quad = scene
    r = post(make_client([quad], FakeOcr([OcrTimeoutError("slow")])), png_bytes(img))
    body = r.json()
    assert r.status_code == 200 and body["status"] == "rejected" and body["reasons"] == ["ocr_timeout"]
    assert body["retryable"] is True and body["pipeline"]["ocr_successful"] is False
    assert body["pipeline"]["rectification_successful"] is True


def test_ocr_unavailable_and_unreadable(make_client, scene):
    img, quad = scene
    body = post(make_client([quad], FakeOcr([OcrUnavailableError("down")])), png_bytes(img)).json()
    assert body["reasons"] == ["ocr_unavailable"] and body["retryable"] is True
    body = post(make_client([quad], FakeOcr([ocr("", None)])), png_bytes(img)).json()
    assert body["reasons"] == ["ocr_unreadable"] and body["retryable"] is False


def test_corrupted_image(make_client, scene):
    img, _ = scene
    data = png_bytes(img)
    r = post(make_client([]), data[: len(data) // 2])
    assert r.status_code == 422 and r.json()["error"] == "corrupted_image" and "request_id" in r.json()


def test_unsupported_formats(make_client, scene):
    client = make_client([])
    assert post(client, b"this is not an image", "a.jpg", "image/jpeg").status_code == 415
    assert post(client, b"%PDF-1.7 fake", "a.pdf", "application/pdf").status_code == 415
    buf = io.BytesIO()
    Image.fromarray(scene[0]).save(buf, format="GIF")
    r = post(client, buf.getvalue(), "a.png", "image/png")  # extension and content type are not trusted
    assert r.status_code == 415 and r.json()["error"] == "unsupported_media_type"


def test_file_size_and_dimension_limits(make_client, scene):
    img, quad = scene
    assert post(make_client([quad], max_upload_bytes=1000), png_bytes(img)).status_code == 413
    r = post(make_client([quad], max_image_pixels=1000), png_bytes(img))
    assert r.status_code == 413 and r.json()["error"] == "image_too_large"
    r = post(make_client([quad]), png_bytes(np.zeros((10, 10, 3), np.uint8)))
    assert r.status_code == 422 and r.json()["error"] == "image_too_small"


def test_empty_and_missing_file(make_client):
    client = make_client([])
    assert post(client, b"").status_code == 400
    r = client.post("/recognize")
    assert r.status_code == 422 and r.json()["error"] == "invalid_request"


def test_model_unavailable_returns_503_but_health_and_metrics_work(settings):
    from fastapi.testclient import TestClient

    from app.main import create_app

    with TestClient(create_app(settings.model_copy(update={"ocr_backend": "disabled"}))) as client:
        r = post(client, png_bytes(np.zeros((64, 64, 3), np.uint8)))
        assert r.status_code == 503 and r.json()["error"] == "model_unavailable"
        h = client.get("/health")
        assert h.status_code == 503 and h.json()["status"] == "unavailable" and "plate_detector" in h.json()["errors"]
        assert client.get("/health/live").status_code == 200
        assert client.get("/metrics").status_code == 200


def test_unexpected_error_returns_500_with_request_id(make_client, scene):
    img, quad = scene
    from fastapi.testclient import TestClient

    app = make_client([quad], FakeOcr([RuntimeError("boom")])).app
    r = post(TestClient(app, raise_server_exceptions=False), png_bytes(img))  # let the app's handler answer
    assert r.status_code == 500 and r.json()["error"] == "internal_error" and "boom" not in r.text


def test_health_reports_degraded_when_ocr_is_down(make_client, scene):
    ok = make_client([scene[1]]).get("/health").json()
    assert ok["status"] == "ok" and ok["components"]["database"]["reachable"]
    down = make_client([scene[1]], FakeOcr(healthy=False)).get("/health")
    assert down.status_code == 200 and down.json()["status"] == "degraded"


def test_metrics_expose_stage_latency_and_outcomes(make_client, scene):
    img, quad = scene
    client = make_client([quad])
    post(client, png_bytes(img))
    post(client, b"junk")
    text = client.get("/metrics").text
    assert 'alpr_requests_total{status_code="200"} 1.0' in text and 'alpr_requests_total{status_code="415"} 1.0' in text
    assert 'alpr_results_total{status="accepted"} 1.0' in text
    for stage in ("vehicle_detection", "plate_detection", "rectification", "ocr", "validation", "total"):
        assert f'alpr_stage_duration_seconds_count{{stage="{stage}"}} 1.0' in text


def test_plate_text_is_not_logged_by_default(make_client, scene, caplog):
    import logging

    img, quad = scene
    client = make_client([quad])
    with caplog.at_level(logging.INFO):
        post(client, png_bytes(img))
    dump = " ".join(str(r.__dict__) for r in caplog.records)
    assert "IN AB 1234" not in dump and "IN-AB 1234" not in dump


def test_openapi_docs_are_served(make_client):
    client = make_client([])
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/recognize", "/health", "/metrics", "/reviews"} <= set(paths)
