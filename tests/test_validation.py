import pytest

from app.services.validation import load_district_codes, normalize, validate_plate


@pytest.mark.parametrize(
    "raw,canonical,ptype",
    [
        ("IN AB 1234", "IN AB 1234", "standard"),
        ("in-ab 1234", "IN AB 1234", "standard"),
        ("  IN·AB  1234 ", "IN AB 1234", "standard"),
        ("INAB1234", "IN AB 1234", "standard"),
        ("M A 1", "M A 1", "standard"),
        ("B MW 1234", "B MW 1234", "standard"),
        ("MÜ X 1", "MÜ X 1", "standard"),
        ("mü-x 1", "MÜ X 1", "standard"),
        ("M AB 123E", "M AB 123E", "electric"),
        ("IN A 1H", "IN A 1H", "historic"),
        ("HH AB 1234", "HH AB 1234", "standard"),
    ],
)
def test_valid_formats(raw, canonical, ptype):
    r = validate_plate(raw)
    assert r.format_valid and r.canonical == canonical and r.plate_type == ptype
    assert r.district_known and not r.suspicious


@pytest.mark.parametrize(
    "raw,flag",
    [
        ("", "empty"),
        ("   ", "empty"),
        ("IN AB 0123", "invalid_format"),  # leading zero
        ("IN ABC 123", "invalid_format"),  # three recognition letters
        ("IN AB 12345", "invalid_format"),  # five digits
        ("ABCD E 1", "invalid_format"),  # four-letter district
        ("IN AB", "invalid_format"),  # no digits
        ("1234", "invalid_format"),
        ("IN AB 12 34 56 78", "too_long"),
        ("IN AB 12?4", "illegal_characters"),
        ("ИН АВ 1234", "illegal_characters"),
        ("IN ÄB 123", "invalid_format"),  # umlaut only allowed in the district code
    ],
)
def test_invalid_formats(raw, flag):
    r = validate_plate(raw)
    assert not r.format_valid and flag in r.flags and r.canonical is None


def test_total_length_limit_includes_suffix():
    assert validate_plate("HH AB 1234").format_valid  # 8 characters
    assert not validate_plate("HH AB 1234E").format_valid  # 9 characters
    assert validate_plate("M AB 1234E").format_valid  # 8 characters


def test_ambiguous_segmentation_is_reported_not_guessed_silently():
    r = validate_plate("BAD123")
    assert r.format_valid and r.ambiguous and "ambiguous_segmentation" in r.flags
    assert {x.canonical for x in r.readings} == {"B AD 123", "BA D 123"}
    # with the gap the same characters are unambiguous
    assert not validate_plate("B AD 123").ambiguous
    assert validate_plate("BA D 123").canonical == "BA D 123"


def test_unknown_district_is_flagged_but_format_valid():
    r = validate_plate("XQ AB 12")
    assert r.format_valid and not r.district_known and "unknown_district" in r.flags and r.suspicious


def test_extra_district_codes_can_be_configured():
    assert "unknown_district" in validate_plate("XQ AB 12").flags
    assert validate_plate("XQ AB 12", ("XQ",)).district_known


def test_syntactically_valid_is_not_treated_as_genuine():
    r = validate_plate("IN SS 123")
    assert r.format_valid and "suspicious_letter_combination" in r.flags and r.suspicious


def test_seasonal_period_is_extracted():
    r = validate_plate("IN HQ 627 04/10")
    assert r.format_valid and r.canonical == "IN HQ 627" and r.plate_type == "seasonal" and r.seasonal_period == "04/10"


@pytest.mark.parametrize(
    "raw,ptype",
    [
        ("Y 123456", "military"),
        ("IN 06123", "dealer"),
        ("IN 04123", "short_term"),
        ("IN 07123", "historic_collection"),
        ("B 12345", "authority"),
    ],
)
def test_special_formats_are_recognised_and_flagged(raw, ptype):
    r = validate_plate(raw)
    assert r.format_valid and r.plate_type == ptype and "special_format" in r.flags


def test_eu_band_d_is_removed_only_when_it_cannot_be_duesseldorf():
    r = validate_plate("D IN HQ 627")
    assert r.canonical == "IN HQ 627" and "country_code_removed" in r.flags
    assert validate_plate("D AB 123").canonical == "D AB 123"


@pytest.mark.parametrize(
    "raw,suggestion", [("1N HQ 627", "IN HQ 627"), ("IN HQ 62O", "IN HQ 620"), ("IN H0 627", "IN HO 627")]
)
def test_confusable_characters_produce_a_suggestion_not_a_silent_fix(raw, suggestion):
    r = validate_plate(raw)
    assert not r.format_valid and r.suggested_correction == suggestion and "correction_suggested" in r.flags


def test_normalize():
    assert normalize(" in–ab\n1234 ") == "IN AB 1234"
    assert normalize("mü x 1") == "MÜ X 1"  # combining diaeresis is composed


def test_district_list_is_loaded():
    codes = load_district_codes()
    assert len(codes) > 700 and codes["IN"] == "Ingolstadt" and "MÜ" in codes


def test_misplaced_gap_is_resegmented_only_for_known_districts_and_flagged():
    r = validate_plate("I NAB 123")
    assert r.format_valid and r.canonical == "IN AB 123" and "separator_ignored" in r.flags and r.suspicious
    assert not validate_plate("IN ABC 123").format_valid
