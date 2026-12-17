"""Deterministic sensitive-record classifier for Chat 1 (`ips-builder`) summary selection.

The model never decides what counts as sensitive. Records the model selects are checked
here against code lists and display patterns; matches are held back for the patient to
confirm instead of being checked automatically.

These lists are a conservative starting point, not a legal or clinical standard. They need
review with the WAHS team (and against Washington State rules for sensitive health
information) before real use. Erring toward holding a record back only costs the patient
one extra tap.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, Mapping, Optional

from wahs_core.extractors import ClinicalItem, ExtractedChart

HIV_STI = "hiv_sti"
SUBSTANCE_USE = "substance_use"
MENTAL_HEALTH = "mental_health"
REPRODUCTIVE_HEALTH = "reproductive_health"
SOCIAL_HISTORY = "social_history"

# Checked in this order; the first match wins (so "drug abuse" is substance use, not abuse).
_CATEGORY_ORDER = (HIV_STI, SUBSTANCE_USE, MENTAL_HEALTH, REPRODUCTIVE_HEALTH, SOCIAL_HISTORY)

# Questionnaire scores (LOINC) that reveal the underlying screening topic
_LOINC_CATEGORIES: Dict[str, str] = {
    "55757-9": MENTAL_HEALTH,  # PHQ-2 total score
    "44261-6": MENTAL_HEALTH,  # PHQ-9 total score
    "89204-2": MENTAL_HEALTH,  # PHQ-9 modified for teens total score
    "70274-6": MENTAL_HEALTH,  # GAD-7 total score
    "75626-2": SUBSTANCE_USE,  # AUDIT-C total score
    "82667-7": SUBSTANCE_USE,  # DAST-10 total score
}

_SNOMED_CATEGORIES: Dict[str, str] = {
    "86406008": HIV_STI,  # HIV infection
    "62479008": HIV_STI,  # AIDS
    "165816005": HIV_STI,  # HIV positive
}

_DISPLAY_PATTERNS: Dict[str, re.Pattern[str]] = {
    HIV_STI: re.compile(
        r"\bhiv\b|human immunodeficiency|sexually transmitted|chlamydia|gonorrh|syphilis|"
        r"trichomon|genital herpes",
        re.IGNORECASE,
    ),
    SUBSTANCE_USE: re.compile(
        r"(?<!non)(?<!non-)alcohol|drug abuse|drug use|drug dependence|substance (use|abuse|dependence)|"
        r"opioid (use|abuse|dependence)|cannabis|cocaine|heroin|methamphetamine|overdose|audit-c|dast-10",
        re.IGNORECASE,
    ),
    MENTAL_HEALTH: re.compile(
        r"depress|anxiety|panic|bipolar|schizo|psychos|psychot|conversion disorder|"
        r"mental disorder|post-traumatic|\bptsd\b|suicid|self-harm|eating disorder|"
        r"anorexia nervosa|bulimia|patient health questionnaire|\bphq|\bgad-7",
        re.IGNORECASE,
    ),
    REPRODUCTIVE_HEALTH: re.compile(
        r"pregnan|abortion|miscarriage|contracept|infertility",
        re.IGNORECASE,
    ),
    SOCIAL_HISTORY: re.compile(
        r"\bstress\b(?!\s*(test|echo|ecg|electrocardiogram))|social isolation|limited social contact|"
        r"unemploy|intimate partner|\babuse\b|violence|criminal record|housing|homeless|"
        r"transportation",
        re.IGNORECASE,
    ),
}

# Social-history findings are only meaningful on problem-list and observation records
# (a "stress test" procedure or a "housing" encounter location is not sensitive).
_SOCIAL_RESOURCE_TYPES = frozenset({"Condition", "Observation"})
# Routine screening procedures ("Depression screening") say a screen happened, not its result.
# The scored results (PHQ, GAD-7, AUDIT-C, DAST-10) are still held back.
_ROUTINE_SCREENING_RE = re.compile(r"screening|assessment", re.IGNORECASE)


def _icd10_category(code: str) -> Optional[str]:
    c = (code or "").strip().upper().replace(".", "")
    if not c:
        return None
    if c.startswith(("B20", "Z21")) or ("A50" <= c[:3] <= "A64"):
        return HIV_STI
    if c.startswith("F1") and c[:3] != "F17":
        return SUBSTANCE_USE
    # F01-F09 are neurocognitive conditions (dementia, delirium) that caregivers and emergency
    # summaries usually need, so they are not held back by code
    if c.startswith("F") and c[:3] != "F17" and not c.startswith("F0"):
        return MENTAL_HEALTH
    if c.startswith("O"):
        return REPRODUCTIVE_HEALTH
    if c[:3] in {"Z55", "Z56", "Z59", "Z60", "Z63", "Z65"} or c[:3] in {"T74", "T76"}:
        return SOCIAL_HISTORY
    return None


def _coded_category(codings: Iterable[Mapping[str, Any]]) -> Optional[str]:
    found = set()
    for c in codings:
        system = str(c.get("system") or "")
        code = str(c.get("code") or "")
        cat: Optional[str] = None
        if system == "icd10":
            cat = _icd10_category(code)
        elif system == "loinc":
            cat = _LOINC_CATEGORIES.get(code)
        elif system == "snomed":
            cat = _SNOMED_CATEGORIES.get(code)
        if cat:
            found.add(cat)
    for cat in _CATEGORY_ORDER:
        if cat in found:
            return cat
    return None


def classify_item(item: ClinicalItem) -> Optional[str]:
    """Return the sensitive category for one record, or None when it isn't sensitive."""
    if item.resource_type == "Procedure" and _ROUTINE_SCREENING_RE.search(item.display or ""):
        return None
    codings = (item.metadata or {}).get("codings")
    if isinstance(codings, list):
        coded = _coded_category(c for c in codings if isinstance(c, Mapping))
        if coded:
            return coded
    display = f"{item.display or ''} {item.code if not str(item.code or '').isdigit() else ''}"
    for cat in _CATEGORY_ORDER:
        if cat == SOCIAL_HISTORY and item.resource_type not in _SOCIAL_RESOURCE_TYPES:
            continue
        if _DISPLAY_PATTERNS[cat].search(display):
            return cat
    return None


def build_sensitivity_lookup(extracted: Optional[ExtractedChart]) -> Dict[str, str]:
    """Map each sensitive record's FHIR id (and folded member ids) to its category."""
    out: Dict[str, str] = {}
    if extracted is None:
        return out
    for item in extracted.items:
        cat = classify_item(item)
        if not cat:
            continue
        if item.resource_uuid:
            out.setdefault(str(item.resource_uuid), cat)
        for member in item.member_uuids or ():
            if member:
                out.setdefault(str(member), cat)
    return out


__all__ = [
    "HIV_STI",
    "MENTAL_HEALTH",
    "REPRODUCTIVE_HEALTH",
    "SOCIAL_HISTORY",
    "SUBSTANCE_USE",
    "build_sensitivity_lookup",
    "classify_item",
]
