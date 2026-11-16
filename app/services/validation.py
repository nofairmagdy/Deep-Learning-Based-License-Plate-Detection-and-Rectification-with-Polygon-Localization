"""German licence plate format validation.

This module checks *format plausibility only*. A plate that passes is syntactically
a possible German registration with a known district code; that does not mean the
registration exists. There is no registry lookup.

Rules implemented (Fahrzeug-Zulassungsverordnung, Anlage 2 conventions):

* district code (Unterscheidungszeichen): 1-3 letters, may contain Ä/Ö/Ü
* recognition part (Erkennungsnummer): 1-2 letters (A-Z) + 1-4 digits, no leading zero
* optional suffix ``E`` (electric vehicle) or ``H`` (historic vehicle)
* at most 8 characters in total, suffix included
* seasonal plates carry a ``MM/MM`` validity period, which is accepted and reported
* digits-only recognition parts (authority, dealer ``06…``, short-term ``03…/04…``,
  historic-collection ``07…``, Bundeswehr ``Y``) are recognised as special formats

OCR output usually has no reliable gap between district and recognition letters,
so ``INAB123`` style strings are segmented against the district list and every
valid reading is returned; more than one reading is reported as ambiguous.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources

MAX_TOTAL_CHARS = 8
# Letter pairs that registration offices generally do not issue (Nazi-era abbreviations).
SUSPICIOUS_LETTERS = frozenset({"HJ", "KZ", "NS", "SA", "SS"})
# Characters OCR commonly confuses, by the class expected at that position.
_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8"}
_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}

_SEASON_RE = re.compile(r"\b(0[1-9]|1[0-2])\s*[/\-]\s*(0[1-9]|1[0-2])\b")
_ALLOWED_RE = re.compile(r"^[A-ZÄÖÜ0-9 ]*$")
_STD_TAIL_RE = re.compile(r"^([A-Z]{1,2})([1-9][0-9]{0,3})([EH]?)$")
_DIGIT_TAIL_RE = re.compile(r"^([0-9]{1,6})$")


@dataclass(frozen=True)
class PlateReading:
    """One way of reading the characters as a German plate."""

    district: str
    letters: str
    digits: str
    suffix: str
    plate_type: str
    district_known: bool
    district_name: str | None

    @property
    def canonical(self) -> str:
        parts = [self.district] + ([self.letters] if self.letters else []) + [self.digits + self.suffix]
        return " ".join(parts)


@dataclass
class ValidationResult:
    raw: str
    normalized: str
    format_valid: bool
    canonical: str | None = None
    plate_type: str | None = None
    district_code: str | None = None
    district_name: str | None = None
    district_known: bool = False
    ambiguous: bool = False
    seasonal_period: str | None = None
    readings: list[PlateReading] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    suggested_correction: str | None = None

    @property
    def suspicious(self) -> bool:
        return bool(
            set(self.flags)
            & {
                "unknown_district",
                "ambiguous_segmentation",
                "suspicious_letter_combination",
                "special_format",
                "country_code_removed",
                "separator_ignored",
            }
        )


@lru_cache
def load_district_codes(extra: tuple[str, ...] = ()) -> dict[str, str]:
    codes: dict[str, str] = {}
    text = resources.files("app.data").joinpath("german_district_codes.csv").read_text(encoding="utf-8")
    for row in csv.reader((ln for ln in text.splitlines() if ln and not ln.startswith("#")), delimiter=";"):
        if row:
            codes[row[0].strip().upper()] = row[1].strip() if len(row) > 1 else ""
    for code in extra:
        if code.strip():
            codes.setdefault(code.strip().upper(), "")
    return codes


def normalize(text: str) -> str:
    """Upper-case, compose umlauts, turn separators into single spaces."""
    t = unicodedata.normalize("NFC", text or "").upper().replace("ẞ", "SS")
    t = re.sub(r"[\-–—_.:·•|,;\n\r\t]+", " ", t)
    t = re.sub(r"[\"'`´*()\[\]{}<>]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def _classify_digits_only(district: str, digits: str) -> str:
    if district == "Y":
        return "military"
    if digits.startswith("06"):
        return "dealer"
    if digits.startswith(("03", "04")):
        return "short_term"
    if digits.startswith("07"):
        return "historic_collection"
    return "authority"


def _readings_for(district: str, tail: str, codes: dict[str, str]) -> Iterable[PlateReading]:
    known = district in codes
    name = codes.get(district) or None
    if not re.fullmatch(r"[A-ZÄÖÜ]{1,3}", district):
        return
    m = _STD_TAIL_RE.match(tail)
    if m and len(district) + len(tail) <= MAX_TOTAL_CHARS:
        letters, digits, suffix = m.groups()
        ptype = {"E": "electric", "H": "historic", "": "standard"}[suffix]
        yield PlateReading(district, letters, digits, suffix, ptype, known, name)
    m = _DIGIT_TAIL_RE.match(tail)
    if m and len(district) + len(tail) <= MAX_TOTAL_CHARS:
        digits = m.group(1)
        if len(digits) >= 3 or district == "Y":
            yield PlateReading(district, "", digits, "", _classify_digits_only(district, digits), known, name)


class _Regapped:
    """Marks a reading obtained by ignoring the gaps the OCR reported."""

    def __init__(self, reading: PlateReading) -> None:
        self.reading = reading


def _candidate_readings(tokens: list[str], codes: dict[str, str]) -> tuple[list[PlateReading], bool]:
    readings: list = []
    if not tokens:
        return [], False
    joined = "".join(tokens)
    if len(tokens) >= 2:
        # A gap after the first token was read: trust it as the district boundary.
        readings.extend(_readings_for(tokens[0], "".join(tokens[1:]), codes))
        if not readings:
            # The gap may be misplaced ("I NAB 123"). Re-segment, but only accept known
            # districts, otherwise any string could be turned into some "valid" plate.
            for n in (1, 2, 3):
                if len(joined) > n and n != len(tokens[0]):
                    readings.extend(
                        r for r in _readings_for(joined[:n], joined[n:], codes) if r.district_known and r.letters
                    )
            readings = [_Regapped(r) for r in readings]
    else:
        for n in (1, 2, 3):
            if len(joined) > n:
                readings.extend(_readings_for(joined[:n], joined[n:], codes))
    # de-duplicate, keep order
    seen: set[tuple[str, str, str, str]] = set()
    unique = []
    regapped = any(isinstance(r, _Regapped) for r in readings)
    for r in readings:
        r = r.reading if isinstance(r, _Regapped) else r
        key = (r.district, r.letters, r.digits, r.suffix)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique, regapped


def _suggest_correction(tokens: list[str], codes: dict[str, str]) -> str | None:
    """If swapping commonly confused characters by position yields exactly one valid,
    known-district reading, return it. Never applied automatically."""
    joined = "".join(tokens)
    found: set[str] = set()
    for n in (1, 2, 3):
        if len(joined) <= n + 1 or len(joined) > MAX_TOTAL_CHARS:
            continue
        district = "".join(_TO_LETTER.get(c, c) for c in joined[:n])
        if district not in codes:
            continue
        rest = joined[n:]
        for k in (1, 2):
            if len(rest) <= k:
                continue
            letters = "".join(_TO_LETTER.get(c, c) for c in rest[:k])
            tail = rest[k:]
            suffix = tail[-1] if tail[-1] in "EH" and len(tail) > 1 else ""
            digits = "".join(_TO_DIGIT.get(c, c) for c in (tail[:-1] if suffix else tail))
            for r in _readings_for(district, letters + digits + suffix, codes):
                if r.plate_type in ("standard", "electric", "historic"):
                    found.add(r.canonical)
    return next(iter(found)) if len(found) == 1 else None


def validate_plate(text: str, extra_district_codes: tuple[str, ...] = ()) -> ValidationResult:
    codes = load_district_codes(extra_district_codes)
    norm = normalize(text)
    result = ValidationResult(raw=text or "", normalized=norm, format_valid=False)
    if not norm:
        result.flags.append("empty")
        return result

    season = _SEASON_RE.search(norm)
    body = norm
    if season:
        result.seasonal_period = f"{season.group(1)}/{season.group(2)}"
        body = (norm[: season.start()] + " " + norm[season.end() :]).strip()
    body = re.sub(r"\s*/\s*", " ", body)
    body = re.sub(r"\s+", " ", body).strip()

    if not _ALLOWED_RE.match(body):
        result.flags.append("illegal_characters")
        return result
    tokens = body.split(" ")
    if len("".join(tokens)) > MAX_TOTAL_CHARS + 1:
        result.flags.append("too_long")
        return result

    readings, regapped = _candidate_readings(tokens, codes)
    # The blue EU band's "D" is sometimes read as a leading character. Four groups
    # starting with "D" cannot be a plate; three groups are only reinterpreted when
    # "D" (Düsseldorf) does not already give a valid reading.
    if tokens[0] == "D" and len(tokens) >= 3:
        without = [r for r in _candidate_readings(tokens[1:], codes)[0] if r.district_known]
        strict_d = [r for r in _readings_for("D", "".join(tokens[1:]), codes)]
        if without and (len(tokens) >= 4 or not strict_d):
            readings, regapped = without, False
            result.flags.append("country_code_removed")

    known = [r for r in readings if r.district_known]
    chosen_pool = known or readings
    if not chosen_pool:
        if len("".join(tokens)) > MAX_TOTAL_CHARS:
            result.flags.append("too_long")
        result.flags.append("invalid_format")
        result.suggested_correction = _suggest_correction(tokens, codes)
        if result.suggested_correction:
            result.flags.append("correction_suggested")
        return result

    # Prefer ordinary formats over digits-only special formats when both parse.
    ordinary = [r for r in chosen_pool if r.letters]
    pool = ordinary or chosen_pool
    best = pool[0]
    result.readings = pool
    result.format_valid = True
    result.canonical = best.canonical
    result.plate_type = "seasonal" if result.seasonal_period and best.plate_type == "standard" else best.plate_type
    result.district_code = best.district
    result.district_name = best.district_name
    result.district_known = best.district_known
    if regapped:
        result.flags.append("separator_ignored")
    if len(pool) > 1:
        result.ambiguous = True
        result.flags.append("ambiguous_segmentation")
    if not best.district_known:
        result.flags.append("unknown_district")
    if best.letters in SUSPICIOUS_LETTERS:
        result.flags.append("suspicious_letter_combination")
    if not best.letters:
        result.flags.append("special_format")
    return result
