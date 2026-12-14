"""PHI-redacted-by-default MedLog v0.1, W3C traceparent, and HL7 AI-Provenance binding tests."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence, Tuple

from fastapi.testclient import TestClient
import httpx

from wahs_engine import medlog
from wahs_engine.app import create_app
from wahs_engine.config import WahsEngineSettings


def _phi_fixture_bundle() -> Dict[str, Any]:
    return {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [
            {
                "resource": {
                    "resourceType": "Patient",
                    "id": "pat-wahs-777",
                    "name": [{"given": ["Elena"], "family": "Morales"}],
                    "birthDate": "1981-11-19",
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "id": "cond-dm2-1",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "onsetDateTime": "2024-02-10",
                    "code": {"text": "Confidential Diagnosis Alpha991"},
                }
            },
            {
                "resource": {
                    "resourceType": "MedicationRequest",
                    "id": "med-bic-1",
                    "status": "active",
                    "authoredOn": "2026-09-12",
                    "medicationCodeableConcept": {
                        "text": "Bictegravir-FTC-TAF SecretTablet882"
                    },
                }
            },
        ],
    }


def _mock_llm_client() -> httpx.AsyncClient:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/chat/completions"):
            body = json.loads(req.content.decode("utf-8"))
            if body.get("stream"):
                sse = (
                    'data: {"id":"cmpl-s1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Elena Morales takes SecretTablet882 [3, 4]."},"finish_reason":null}]}\n\n'
                    'data: {"id":"cmpl-s1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":140,"completion_tokens":9}}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(
                    200, text=sse, headers={"Content-Type": "text/event-stream"}
                )
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-b1",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Elena Morales has Confidential Diagnosis Alpha991 and takes SecretTablet882 [3, 4].",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 140, "completion_tokens": 12},
                },
            )
        return httpx.Response(404)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_settings_default_to_redacted_medlog_content_mode(monkeypatch) -> None:
    monkeypatch.delenv("MEDLOG_CONTENT_MODE", raising=False)
    monkeypatch.delenv("WAHS_MEDLOG_CONTENT_MODE", raising=False)
    cfg = WahsEngineSettings.from_env()
    assert cfg.medlog_content_mode == "redacted"
    assert medlog.normalize_medlog_content_mode("unknown-typo") == "redacted"


def test_default_redacted_mode_binds_ai_provenance_and_leaks_zero_phi_buffered_and_streaming(
    monkeypatch,
) -> None:
    captured_batches: List[Dict[str, Any]] = []

    async def fake_post(
        endpoint: str,
        api_key: str,
        events: Sequence[Tuple[str, Dict[str, Any]]],
        *,
        traceparent: str | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        captured_batches.append(
            {
                "endpoint": endpoint,
                "api_key": api_key,
                "traceparent": traceparent,
                "events": list(events),
            }
        )

    monkeypatch.setattr(medlog, "_post_medlog_events_async", fake_post)

    settings = WahsEngineSettings(
        fhir_auth_base_url="http://fhir-auth:8080/fhir",
        llm_base_url="http://llm-mock:8079/v1",
        allow_local_bundle_mode=True,
        enabled_enrichers=("temporal",),
        medlog_endpoint="http://medlog-api.internal:5000",
        medlog_api_key="wahs-medlog-key",
    )
    app = create_app(settings, llm_http_client=_mock_llm_client())
    incoming_tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"

    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["medlog_enabled"] is True
        assert health["medlog_content_mode"] == "redacted"

        # 1. Buffered completion
        resp = client.post(
            "/v1/chat/completions",
            headers={"traceparent": incoming_tp},
            json={
                "model": "wahs-12b",
                "stream": False,
                "messages": [
                    {
                        "role": "user",
                        "content": "Does Elena Morales born 1981-11-19 take SecretTablet882?",
                    }
                ],
                "wahs": {
                    "fhir_bundle": _phi_fixture_bundle(),
                    "enrichers": ["temporal"],
                    "lineage_run_id": "33333333-3333-4333-8333-333333333333",
                    "caller_type": "patient",
                    "session_id": "wahs-sess-1",
                },
            },
        )
        assert resp.status_code == 200
        assert resp.headers.get("traceparent") == incoming_tp
        body = resp.json()
        x_wahs = body["x_wahs"]
        assert x_wahs["medlog"]["traceparent"] == incoming_tp
        assert x_wahs["medlog"]["content_mode"] == "redacted"
        assert x_wahs["ai_provenance"]["id"] == x_wahs["medlog"]["output_event_id"]

        # 2. Streaming SSE completion
        stream_resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "wahs-12b",
                "stream": True,
                "messages": [
                    {
                        "role": "user",
                        "content": "Check Elena Morales SecretTablet882 status.",
                    }
                ],
                "wahs": {"fhir_bundle": _phi_fixture_bundle()},
            },
        )
        assert stream_resp.status_code == 200
        stream_tp = stream_resp.headers.get("traceparent")
        assert stream_tp and stream_tp.startswith("00-")
        final_chunk = None
        for line in stream_resp.text.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                parsed = json.loads(line[6:])
                if "x_wahs" in parsed:
                    final_chunk = parsed
        assert final_chunk is not None
        sx = final_chunk["x_wahs"]
        assert sx["ai_provenance"]["id"] == sx["medlog"]["output_event_id"]
        assert sx["medlog"]["traceparent"] == stream_tp

    assert len(captured_batches) == 2
    batch0 = captured_batches[0]
    assert batch0["traceparent"] == incoming_tp
    events0 = batch0["events"]
    assert events0[0][0] == "/event/inference-start"
    assert events0[-1][0] == "/event/human-output"
    assert any(p == "/event/internal-artifact" for p, _ in events0)

    # Zero PHI substrings across ALL emitted MedLog batches!
    wire_dump = json.dumps(captured_batches)
    for forbidden in (
        "Elena",
        "Morales",
        "1981-11-19",
        "Alpha991",
        "SecretTablet882",
    ):
        assert forbidden not in wire_dump, f"PHI substring {forbidden!r} leaked to MedLog!"

    start_ev = events0[0][1]
    out_ev = events0[-1][1]
    assert start_ev["inputs"]["prompt"].startswith("[redacted:sha256:")
    assert "input_messages" not in start_ev["semantic_context"]
    assert "system_instructions" not in start_ev["semantic_context"]
    assert out_ev["event_id"] == x_wahs["ai_provenance"]["id"]
    assert out_ev["output"]["summary"].startswith("[redacted:sha256:")
    assert "output_messages" not in out_ev["semantic_context"]
    fhir_refs = out_ev["semantic_context"]["fhir"]["references"]
    assert {"role": "target", "reference": "Patient/pat-wahs-777"} in fhir_refs
    assert any(r["reference"] in {"Condition/cond-dm2-1", "MedicationRequest/med-bic-1"} for r in fhir_refs)


def test_explicit_full_mode_for_synthetic_eval_includes_messages() -> None:
    receipt = medlog.mint_wahs_medlog_receipt(content_mode="full")
    events = medlog.build_wahs_medlog_events(
        receipt=receipt,
        patient_id="syn-pat-1",
        verified_sub=None,
        requested_model="wahs-12b",
        upstream_model="ollama/gemma4:12b",
        engine_version="0.2.0",
        profile_id="baseline",
        prompt_id="default",
        prompt_sha256="abcdef1234567890",
        condensation_meta={"tier": 0, "tier_name": "verbatim", "budget_effective": 4096},
        enrichers=(),
        citation_map={"1": {"resourceType": "Condition", "id": "c-1", "display": "Synthetic Diabetes"}},
        conversation_turns=[{"role": "user", "content": "Synthetic question?"}],
        system_prompt="Synthetic system prompt",
        answer_text="Synthetic answer [1].",
        total_latency_ms=150.0,
        content_mode="full",
        caller_type="service",
        caller_id="clinical-ai-validation-harness",
    )
    assert events[0][1]["semantic_context"]["input_messages"][0]["parts"][0]["content"] == "Synthetic question?"
    assert events[-1][1]["semantic_context"]["output_messages"][0]["parts"][0]["content"] == "Synthetic answer [1]."
