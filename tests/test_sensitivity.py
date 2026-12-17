"""Unit tests for the deterministic Chat 1 sensitive-record classifier."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from wahs_core.extractors import ClinicalItem, ExtractedChart
from wahs_engine.sensitivity import build_sensitivity_lookup, classify_item


def _item(
    resource_type: str,
    display: str,
    *,
    codings: Optional[List[Dict[str, Any]]] = None,
    rid: str = "r-1",
    members: tuple = (),
) -> ClinicalItem:
    return ClinicalItem(
        resource_type,
        rid,
        "2025-01-01",
        "2025-01-01",
        "clinical_event",
        "condition_active",
        display.lower(),
        display,
        f"{resource_type}: {display}",
        member_uuids=members,
        metadata={"codings": codings or []},
    )


def test_icd10_codes_drive_categories():
    assert classify_item(_item("Condition", "Something", codings=[{"system": "icd10", "code": "F41.9"}])) == "mental_health"
    assert classify_item(_item("Condition", "Something", codings=[{"system": "icd10", "code": "F10.20"}])) == "substance_use"
    assert classify_item(_item("Condition", "Something", codings=[{"system": "icd10", "code": "B20"}])) == "hiv_sti"
    assert classify_item(_item("Condition", "Something", codings=[{"system": "icd10", "code": "O09.90"}])) == "reproductive_health"
    # Nicotine dependence is not treated as sensitive
    assert classify_item(_item("Condition", "Nicotine dependence", codings=[{"system": "icd10", "code": "F17.210"}])) is None


def test_display_patterns_from_synthetic_bundles():
    assert classify_item(_item("Condition", "Anxiety disorder, unspecified")) == "mental_health"
    assert classify_item(_item("Condition", "Schizoaffective disorder, unspecified")) == "mental_health"
    assert classify_item(_item("Condition", "Unhealthy alcohol drinking behavior (finding)")) == "substance_use"
    assert classify_item(_item("Condition", "Victim of intimate partner abuse (finding)")) == "social_history"
    assert classify_item(_item("Condition", "Stress (finding)")) == "social_history"
    assert classify_item(_item("Observation", "Patient Health Questionnaire 2 item (PHQ-2) total score [Reported]")) == "mental_health"
    assert classify_item(_item("Observation", "Total score [AUDIT-C]")) == "substance_use"


def test_non_sensitive_records_are_not_flagged():
    assert classify_item(_item("Condition", "Chronic kidney disease stage 3 (disorder)")) is None
    assert classify_item(_item("Condition", "Adverse effect of other opioids, initial encounter")) is None
    assert classify_item(_item("Procedure", "Exercise stress test")) is None
    assert classify_item(_item("Condition", "Essential hypertension")) is None
    # False positives seen on the WAHS test bundles
    assert classify_item(_item("Condition", "Nonalcoholic steatohepatitis (NASH)")) is None
    assert classify_item(_item("Condition", "Nephropathy induced by other drugs, medicaments and biological substances")) is None
    assert classify_item(_item("Procedure", "Depression screening (procedure)")) is None
    assert classify_item(_item("Procedure", "Assessment of substance use (procedure)")) is None
    assert classify_item(_item("Condition", "Received higher education (finding)")) is None
    # Neurocognitive conditions are not held back by code
    assert classify_item(_item("Condition", "Unspecified dementia", codings=[{"system": "icd10", "code": "F03.90"}])) is None


def test_loinc_questionnaire_codes():
    assert classify_item(_item("Observation", "Total score", codings=[{"system": "loinc", "code": "70274-6"}])) == "mental_health"
    assert classify_item(_item("Observation", "Total score", codings=[{"system": "loinc", "code": "82667-7"}])) == "substance_use"


def test_lookup_covers_folded_members():
    chart = ExtractedChart(
        patient_id="p",
        patient_name="P",
        birth_date=None,
        reference_date=None,
        items=[
            _item("Observation", "Total score [AUDIT-C]", rid="audit-3", members=("audit-1", "audit-2")),
            _item("Condition", "Essential hypertension", rid="htn-1"),
        ],
        notes=[],
        numeric_points=[],
        excluded_resource_counts={},
        deduplicated_note_count=0,
        total_bundle_entries=2,
    )
    lookup = build_sensitivity_lookup(chart)
    assert lookup == {"audit-3": "substance_use", "audit-1": "substance_use", "audit-2": "substance_use"}
