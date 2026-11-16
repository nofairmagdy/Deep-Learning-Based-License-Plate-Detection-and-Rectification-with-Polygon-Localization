from scripts.calibrate_confidence import key, summarize


def test_key_ignores_separators_and_case():
    assert key("in-ab 1234") == key("IN AB 1234") == "INAB1234"


def test_summary_reports_accuracy_per_band_and_threshold_tradeoff():
    rows = (
        [{"predicted": "A", "confidence": 0.97, "format_valid": True, "correct": True}] * 8
        + [{"predicted": "A", "confidence": 0.97, "format_valid": True, "correct": False}] * 2
        + [{"predicted": "A", "confidence": 0.6, "format_valid": True, "correct": False}] * 5
        + [{"predicted": None, "confidence": None, "format_valid": False, "correct": False}] * 5
    )
    s = summarize(rows, [0.9])
    assert s["images"] == 20 and s["plate_read"] == 15 and s["exact_match_all_images"] == 0.4
    high = next(b for b in s["bands"] if b["confidence"].startswith("[0.95"))
    assert high["n"] == 10 and high["accuracy"] == 0.8  # 0.97 confidence, 80 % correct: not calibrated
    assert s["accept_threshold_tradeoff"] == [
        {"threshold": 0.9, "auto_accepted_share": 0.5, "accuracy_of_auto_accepted": 0.8, "wrong_auto_accepted": 2}
    ]
