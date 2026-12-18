"""Unit and API contract tests for the Chat 1 (`ips-builder`) summary selection skill."""

from __future__ import annotations

import json
from typing import Any, Dict

import httpx
from fastapi.testclient import TestClient

from wahs_engine.app import create_app
from wahs_engine.config import WahsEngineSettings
from wahs_engine.selection import (
    StreamingSelectionFilter,
    expand_citations_to_refs,
    extract_proposed_selection,
)


def _sample_citation_map() -> Dict[str, Dict[str, Any]]:
    return {
        "1": {"index": 1, "resourceType": "Patient", "id": "pat-1"},
        "3": {"index": 3, "resourceType": "Immunization", "id": "imm-mmr-1"},
        "4": {
            "index": 4,
            "resourceType": "Observation",
            "id": "obs-a1c-latest",
            "memberIds": ["obs-a1c-1", "obs-a1c-2"],
        },
        "5": {"index": 5, "resourceType": "AllergyIntolerance", "id": "allergy-peanut"},
        "6": {"index": 6, "resourceType": "Condition", "id": "cond-anxiety"},
    }


def test_expand_citations_to_refs_expands_member_ids_and_skips_patient():
    cids, refs = expand_citations_to_refs([1, 3, 4, 999, "5", 3], _sample_citation_map())
    assert cids == [3, 4, 5]
    assert refs == [
        "Immunization/imm-mmr-1",
        "Observation/obs-a1c-latest",
        "Observation/obs-a1c-2",
        "Observation/obs-a1c-1",
        "AllergyIntolerance/allergy-peanut",
    ]


def test_expand_citations_to_refs_caps_large_folded_series_to_most_recent():
    cmap = {
        "7": {
            "index": 7,
            "resourceType": "Observation",
            "id": "obs-20",
            "memberIds": [f"obs-{i}" for i in range(1, 21)],
        }
    }
    cids, refs = expand_citations_to_refs([7], cmap)
    assert cids == [7]
    assert refs == ["Observation/obs-20", "Observation/obs-19", "Observation/obs-18"]


def test_expand_citations_to_refs_keeps_full_immunization_series():
    cmap = {
        "8": {
            "index": 8,
            "resourceType": "Immunization",
            "id": "flu-11",
            "memberIds": [f"flu-{i}" for i in range(1, 12)],
        }
    }
    cids, refs = expand_citations_to_refs([8], cmap)
    assert cids == [8]
    assert len(refs) == 11
    assert set(refs) == {f"Immunization/flu-{i}" for i in range(1, 12)}


def test_extract_proposed_selection_uses_code_list_not_model_for_sensitivity():
    raw = (
        "For kindergarten enrollment, include MMR vaccine [3] and peanut allergy [5]. "
        "Your anxiety record [6] was also found.\n\n"
        "```wahs-selection\n"
        '{"purpose": "Kindergarten enrollment", "mode": "replace_selection", '
        '"include_citations": [3, 5, 6], "sensitive_citations": [5], '
        '"summary_rationale": "Selected immunizations and allergies."}\n'
        "```"
    )
    display, proposed = extract_proposed_selection(
        raw, _sample_citation_map(), sensitive_lookup={"cond-anxiety": "mental_health"}
    )
    assert "wahs-selection" not in display
    assert "kindergarten enrollment" in display.lower()
    assert proposed["source"] == "structured_block"
    assert proposed["purpose"] == "Kindergarten enrollment"
    assert proposed["mode"] == "replace_selection"
    # The model's sensitive flag on the allergy is ignored; the code list decides
    assert proposed["include_refs"] == [
        "Immunization/imm-mmr-1",
        "AllergyIntolerance/allergy-peanut",
    ]
    assert proposed["sensitive_prompt_refs"] == ["Condition/cond-anxiety"]
    assert proposed["sensitive_categories"] == {"Condition/cond-anxiety": "mental_health"}


def test_extract_proposed_selection_changes_nothing_without_selection_block():
    raw = "Include MMR vaccine [3] and recent A1c series [4] for this visit."
    display, proposed = extract_proposed_selection(raw, _sample_citation_map())
    assert display == raw
    assert proposed["source"] == "missing_block"
    assert proposed["mode"] == "no_change"
    assert proposed["include_citations"] == []
    assert proposed["include_refs"] == []
    assert proposed["sensitive_prompt_refs"] == []


def test_streaming_selection_filter_suppresses_split_fence():
    filt = StreamingSelectionFilter()
    chunks = [
        "Include MMR [3].\n\n`",
        "``wahs-",
        "selection\n",
        '{"include_citations": [3]}\n```',
    ]
    visible = "".join(filt.feed(c) for c in chunks) + filt.flush()
    assert visible.strip() == "Include MMR [3]."
    assert "wahs-selection" not in visible
    assert "include_citations" in filt.raw_text


def _sample_bundle() -> Dict[str, Any]:
    return {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [
            {
                "resource": {
                    "resourceType": "Patient",
                    "id": "pat-1",
                    "name": [{"given": ["Byron"], "family": "Emard"}],
                    "birthDate": "2010-05-12",
                }
            },
            {
                "resource": {
                    "resourceType": "Immunization",
                    "id": "imm-dtap-1",
                    "status": "completed",
                    "occurrenceDateTime": "2024-08-10",
                    "vaccineCode": {"text": "DTaP vaccine"},
                }
            },
            {
                "resource": {
                    "resourceType": "AllergyIntolerance",
                    "id": "allergy-peanut",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "code": {"text": "Peanut allergy"},
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "id": "cond-anx-1",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "onsetDateTime": "2023-03-02",
                    "code": {
                        "coding": [
                            {
                                "system": "http://hl7.org/fhir/sid/icd-10-cm",
                                "code": "F41.9",
                                "display": "Anxiety disorder, unspecified",
                            }
                        ]
                    },
                }
            },
        ],
    }


def test_ips_builder_profile_buffered_and_streaming_contract():
    settings = WahsEngineSettings(
        allow_local_bundle_mode=True,
        llm_base_url="http://mock-llm/v1",
        llm_api_key="test-key",
    )

    def _find_clinical_cids(prompt_text: str) -> list[int]:
        cids: list[int] = []
        for line in prompt_text.splitlines():
            if "DTaP" in line or "Peanut" in line or "Anxiety" in line:
                if line.startswith("[") and "]" in line:
                    cid_str = line[1 : line.index("]")]
                    if cid_str.isdigit():
                        cids.append(int(cid_str))
        return cids

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sys_prompt = body["messages"][0]["content"]
        cids = _find_clinical_cids(sys_prompt)
        reply = (
            "For school enrollment, include your DTaP vaccine and peanut allergy "
            + " ".join(f"[{c}]" for c in cids)
            + ".\n\n"
            "```wahs-selection\n"
            + json.dumps(
                {
                    "purpose": "School enrollment",
                    "mode": "replace_selection",
                    "include_citations": cids,
                    "summary_rationale": "Selected school immunizations and allergies.",
                }
            )
            + "\n```"
        )
        if body.get("stream"):
            # Split across the fence boundary to test StreamingSelectionFilter
            cut = reply.index("wahs-selection")
            parts = [reply[: cut - 2], reply[cut - 2 : cut + 5], reply[cut + 5 :]]
            sse_lines = []
            for p in parts:
                sse_lines.append(
                    "data: "
                    + json.dumps(
                        {
                            "id": "cmpl-stream",
                            "choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}],
                        }
                    )
                    + "\n\n"
                )
            sse_lines.append(
                "data: "
                + json.dumps(
                    {
                        "id": "cmpl-stream",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                )
                + "\n\n"
            )
            sse_lines.append("data: [DONE]\n\n")
            return httpx.Response(200, content="".join(sse_lines).encode("utf-8"), headers={"Content-Type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "id": "cmpl-buf",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40},
            },
        )

    transport = httpx.MockTransport(handler)
    app = create_app(settings=settings, llm_http_client=httpx.AsyncClient(transport=transport))
    with TestClient(app) as client:
        # Profile is registered
        profs = client.get("/v1/wahs/profiles")
        assert profs.status_code == 200
        assert "ips-builder" in profs.json()["profiles"]

        # Buffered call
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "wahs-26b",
                "messages": [{"role": "user", "content": "I need records for school enrollment."}],
                "wahs": {"fhir_bundle": _sample_bundle(), "profile": "ips-builder"},
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        assert "wahs-selection" not in content
        ps = data["x_wahs"]["proposed_selection"]
        assert ps["purpose"] == "School enrollment"
        assert set(ps["include_refs"]) == {
            "Immunization/imm-dtap-1",
            "AllergyIntolerance/allergy-peanut",
        }
        # The anxiety condition was selected by the model but held back by the code list
        assert ps["sensitive_prompt_refs"] == ["Condition/cond-anx-1"]
        assert ps["sensitive_categories"] == {"Condition/cond-anx-1": "mental_health"}

        # Streaming call
        sresp = client.post(
            "/v1/chat/completions",
            json={
                "model": "wahs-26b",
                "stream": True,
                "messages": [{"role": "user", "content": "I need records for school enrollment."}],
                "wahs": {"fhir_bundle": _sample_bundle(), "profile": "ips-builder"},
            },
        )
        assert sresp.status_code == 200, sresp.text
        visible_parts = []
        final_selection = None
        for line in sresp.text.splitlines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                continue
            obj = json.loads(payload)
            for ch in obj.get("choices") or []:
                delta_c = (ch.get("delta") or {}).get("content")
                if delta_c:
                    visible_parts.append(delta_c)
            if isinstance(obj.get("x_wahs"), dict) and obj["x_wahs"].get("proposed_selection"):
                final_selection = obj["x_wahs"]["proposed_selection"]
        streamed_text = "".join(visible_parts)
        assert "wahs-selection" not in streamed_text
        assert "DTaP vaccine" in streamed_text
        assert final_selection is not None
        assert set(final_selection["include_refs"]) == {
            "Immunization/imm-dtap-1",
            "AllergyIntolerance/allergy-peanut",
        }
        assert final_selection["sensitive_prompt_refs"] == ["Condition/cond-anx-1"]


def test_extract_proposed_selection_excludes_free_text_clinical_notes_but_keeps_lab_panels():
    cmap = {
        "3": {"index": 3, "resourceType": "Immunization", "id": "imm-1"},
        "9": {"index": 9, "resourceType": "DocumentReference", "id": "doc-hp-1"},
        "10": {"index": 10, "resourceType": "DiagnosticReport", "id": "dr-hp-note-1"},
        "11": {"index": 11, "resourceType": "DiagnosticReport", "id": "dr-bmp-panel-1"},
    }
    raw = (
        "Selected your immunization [3] and metabolic panel [11].\n\n"
        "```wahs-selection\n"
        '{"purpose": "School enrollment", "mode": "replace_selection", '
        '"include_citations": [3, 9, 10, 11], "summary_rationale": "Selected records."}\n'
        "```"
    )
    _, proposed = extract_proposed_selection(raw, cmap, exclude_ids={"dr-hp-note-1"})
    assert proposed["include_refs"] == [
        "Immunization/imm-1",
        "DiagnosticReport/dr-bmp-panel-1",
    ]
    assert proposed["excluded_note_count"] == 1
