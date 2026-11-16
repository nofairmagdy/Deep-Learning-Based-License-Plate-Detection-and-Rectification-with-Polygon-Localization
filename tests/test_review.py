import pytest

from tests.conftest import REVIEW_AUTH, FakeOcr, ocr, png_bytes


@pytest.fixture
def pending(make_client, scene):
    """A client with one pending review record; returns (client, record id, request id)."""
    img, quad = scene
    client = make_client([quad], FakeOcr([ocr("IN-AB 1Z34", 0.75)]))
    body = client.post("/recognize", files={"file": ("car.png", png_bytes(img), "image/png")}).json()
    assert body["status"] == "needs_review"
    return client, body["review_id"], body["request_id"]


def test_review_requires_authentication(pending):
    client, rid, _ = pending
    assert client.get("/reviews").status_code == 401
    assert client.get("/reviews", auth=("reviewer", "wrong")).status_code == 401
    assert client.get(f"/reviews/{rid}/image").status_code == 401
    assert client.post(f"/reviews/{rid}/decision", json={"action": "approve"}).status_code == 401
    assert client.get("/dashboard").status_code == 401


def test_review_disabled_without_password(make_client, scene):
    client = make_client([scene[1]], review_password="")
    assert client.get("/reviews", auth=REVIEW_AUTH).status_code == 503


def test_pending_record_shows_prediction_confidence_and_validation(pending):
    client, rid, request_id = pending
    listed = client.get("/reviews", auth=REVIEW_AUTH).json()
    assert [r["id"] for r in listed] == [rid]
    rec = client.get(f"/reviews/{rid}", auth=REVIEW_AUTH).json()
    assert rec["request_id"] == request_id and rec["review_state"] == "pending"
    assert rec["ocr_confidence"] == 0.75 and rec["format_valid"] is False
    assert rec["validation"]["suggested_correction"] == "IN AB 1234" and rec["has_crop"]
    img = client.get(f"/reviews/{rid}/image", auth=REVIEW_AUTH)
    assert img.status_code == 200 and img.headers["content-type"] == "image/png" and img.content[:4] == b"\x89PNG"
    assert img.headers["cache-control"] == "no-store"


def test_correct_records_final_decision_and_audit_trail(pending):
    client, rid, request_id = pending
    r = client.post(
        f"/reviews/{rid}/decision",
        auth=REVIEW_AUTH,
        json={"action": "correct", "corrected_text": "in-ab 1234", "note": "Z was a 2"},
    )
    rec = r.json()
    assert r.status_code == 200 and rec["review_state"] == "corrected" and rec["final_text"] == "IN AB 1234"
    assert rec["final_format_valid"] is True and rec["reviewed_by"] == "reviewer" and rec["reviewed_at"]
    assert rec["audit"] == [
        {
            "at": rec["audit"][0]["at"],
            "reviewer": "reviewer",
            "action": "correct",
            "previous_text": "IN AB 1Z34",
            "new_text": "IN AB 1234",
            "note": "Z was a 2",
        }
    ]
    assert client.get("/reviews", auth=REVIEW_AUTH).json() == []
    traced = client.get(f"/reviews/by-request/{request_id}", auth=REVIEW_AUTH).json()
    assert traced[0]["final_text"] == "IN AB 1234" and len(traced[0]["audit"]) == 1


def test_approve_and_reject(make_client, scene):
    img, quad = scene
    client = make_client([quad], FakeOcr([ocr("IN-AB 1234", 0.7)]))
    ids = [
        client.post("/recognize", files={"file": ("c.png", png_bytes(img), "image/png")}).json()["review_id"]
        for _ in range(2)
    ]
    a = client.post(f"/reviews/{ids[0]}/decision", auth=REVIEW_AUTH, json={"action": "approve"}).json()
    assert a["review_state"] == "approved" and a["final_text"] == "IN AB 1234"
    b = client.post(f"/reviews/{ids[1]}/decision", auth=REVIEW_AUTH, json={"action": "reject"}).json()
    assert b["review_state"] == "rejected" and b["final_text"] is None
    assert len(client.get("/reviews?state=any", auth=REVIEW_AUTH).json()) == 2
    assert 'alpr_review_decisions_total{decision="approved"} 1.0' in client.get("/metrics").text
    assert "alpr_review_pending 0.0" in client.get("/metrics").text


def test_decision_errors(pending):
    client, rid, _ = pending
    assert client.post("/reviews/99999/decision", auth=REVIEW_AUTH, json={"action": "approve"}).status_code == 404
    assert client.post(f"/reviews/{rid}/decision", auth=REVIEW_AUTH, json={"action": "correct"}).status_code == 409
    assert client.post(f"/reviews/{rid}/decision", auth=REVIEW_AUTH, json={"action": "delete"}).status_code == 422
    assert client.post(f"/reviews/{rid}/decision", auth=REVIEW_AUTH, json={"action": "reject"}).status_code == 200
    again = client.post(f"/reviews/{rid}/decision", auth=REVIEW_AUTH, json={"action": "approve"})
    assert again.status_code == 409 and "not pending" in again.json()["detail"]


def test_dashboard_renders_and_accepts_same_origin_posts_only(pending):
    client, rid, request_id = pending
    page = client.get("/dashboard", auth=REVIEW_AUTH)
    assert page.status_code == 200 and "IN AB 1Z34" in page.text and request_id in page.text
    assert f"/reviews/{rid}/image" in page.text and "0.750" in page.text
    form = {"action": "correct", "corrected_text": "IN AB 1234"}
    cross = client.post(
        f"/dashboard/reviews/{rid}",
        data=form,
        auth=REVIEW_AUTH,
        headers={"Origin": "https://evil.example"},
        follow_redirects=False,
    )
    assert cross.status_code == 403
    assert (
        client.post(f"/dashboard/reviews/{rid}", data=form, auth=REVIEW_AUTH, follow_redirects=False).status_code == 403
    )
    ok = client.post(
        f"/dashboard/reviews/{rid}",
        data=form,
        auth=REVIEW_AUTH,
        headers={"Origin": "http://testserver"},
        follow_redirects=False,
    )
    assert ok.status_code == 303
    assert client.get(f"/reviews/{rid}", auth=REVIEW_AUTH).json()["final_text"] == "IN AB 1234"


def test_accepted_results_are_not_stored_by_default(make_client, scene):
    img, quad = scene
    client = make_client([quad])
    body = client.post("/recognize", files={"file": ("c.png", png_bytes(img), "image/png")}).json()
    assert body["status"] == "accepted" and body["review_id"] is None
    assert client.get(f"/reviews/by-request/{body['request_id']}", auth=REVIEW_AUTH).json() == []


def test_store_all_results_option(make_client, scene):
    img, quad = scene
    client = make_client([quad], store_all_results=True)
    body = client.post("/recognize", files={"file": ("c.png", png_bytes(img), "image/png")}).json()
    rec = client.get(f"/reviews/by-request/{body['request_id']}", auth=REVIEW_AUTH).json()[0]
    assert rec["status"] == "accepted" and rec["review_state"] is None and rec["final_text"] == "IN AB 1234"


def test_image_retention_purges_files_but_keeps_records(pending):
    from datetime import timedelta

    from app.database.models import RecognitionRecord, utcnow

    client, rid, _ = pending
    svc = client.app.state.alpr.review
    assert svc.purge_images(30) == 0
    with svc._sf() as s:  # age the record
        s.get(RecognitionRecord, rid).created_at = utcnow() - timedelta(days=31)
        s.commit()
    assert svc.purge_images(30) == 1
    assert client.get(f"/reviews/{rid}/image", auth=REVIEW_AUTH).status_code == 404
    assert client.get(f"/reviews/{rid}", auth=REVIEW_AUTH).json()["has_crop"] is False
