"""Standalone PHI-redacted-by-default MedLog v0.1 emitter for `wahs-engine`."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import os
import re
import socket
from typing import Any, Dict, List, Optional, Tuple
import uuid

import httpx

logger = logging.getLogger(__name__)

MEDLOG_VERSION = "0.1"
DEFAULT_CONTENT_MODE = "redacted"
_VALID_CONTENT_MODES = frozenset({"redacted", "full"})
_VALID_CALLER_TYPES = frozenset({"patient", "clinician", "admin", "service"})
_TRACEPARENT_RE = re.compile(
    r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$", re.IGNORECASE
)
_SAFE_FHIR_REF_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*/[A-Za-z0-9._-]{1,128}$")
_SAFE_IDENT_RE = re.compile(r"^[a-zA-Z0-9._:/@-]{1,64}$")

_PENDING_TASKS: set[asyncio.Task[Any]] = set()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def normalize_medlog_content_mode(
    mode: Optional[str], *, default: str = DEFAULT_CONTENT_MODE
) -> str:
    """Normalize `MEDLOG_CONTENT_MODE`; default and fail-safe to `'redacted'`."""
    if mode is None or not str(mode).strip():
        return default if default in _VALID_CONTENT_MODES else "redacted"
    cleaned = str(mode).strip().lower()
    if cleaned in _VALID_CONTENT_MODES:
        return cleaned
    logger.warning(
        "Unrecognized MEDLOG_CONTENT_MODE=%r on wahs-engine; enforcing 'redacted'.",
        mode,
    )
    return "redacted"


def parse_or_mint_traceparent(header_val: Optional[str]) -> Tuple[str, str, str]:
    """Validate incoming W3C `traceparent` or mint a fresh `00-<trace>-<span>-01`."""
    if isinstance(header_val, str):
        match = _TRACEPARENT_RE.match(header_val.strip())
        if match:
            trace_id = match.group(1).lower()
            span_id = match.group(2).lower()
            flags = match.group(3).lower()
            if trace_id != "0" * 32 and span_id != "0" * 16:
                return f"00-{trace_id}-{span_id}-{flags}", trace_id, span_id
    trace_id = uuid.uuid4().hex
    span_id = uuid.uuid4().hex[:16]
    return f"00-{trace_id}-{span_id}-01", trace_id, span_id


def mint_wahs_medlog_receipt(
    *,
    traceparent: Optional[str] = None,
    content_mode: str = DEFAULT_CONTENT_MODE,
) -> Dict[str, str]:
    """Mint one immutable per-turn MedLog receipt shared with `x_wahs.ai_provenance.id`."""
    tp, _, _ = parse_or_mint_traceparent(traceparent)
    return {
        "run_id": str(uuid.uuid4()),
        "start_event_id": str(uuid.uuid4()),
        "output_event_id": str(uuid.uuid4()),
        "medlog_version": MEDLOG_VERSION,
        "traceparent": tp,
        "content_mode": normalize_medlog_content_mode(content_mode),
    }


def _redact_digest(text: Optional[str], *, extra: str = "") -> str:
    raw = text or ""
    sha12 = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"[redacted:sha256:{sha12}:chars={len(raw)}{extra}]"


def _extract_cited_tags(answer_text: str) -> set[str]:
    """Extract bracketed citation indices (`[1]`, `[K1]`, `[P1]`) referenced in the answer."""
    tags: set[str] = set()
    for match in re.finditer(r"\[([A-Za-z]?\d+(?:\s*,\s*[A-Za-z]?\d+)*)\]", answer_text or ""):
        for part in match.group(1).split(","):
            tok = part.strip()
            if tok:
                tags.add(tok)
    return tags


def _opaque_fhir_refs_from_citation_map(
    patient_id: Optional[str],
    citation_map: Mapping[str, Mapping[str, Any]],
    *,
    only_tags: Optional[set[str]] = None,
) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    """Return `(fhir_references, retrieval_documents)` containing only opaque `ResourceType/id` strings."""
    refs: List[Dict[str, str]] = []
    docs: List[Dict[str, Any]] = []
    seen_refs: set[tuple[str, str]] = set()
    seen_docs: set[str] = set()

    if patient_id and _SAFE_IDENT_RE.match(patient_id.strip()):
        pat_ref = f"Patient/{patient_id.strip()}"
        if _SAFE_FHIR_REF_RE.match(pat_ref):
            seen_refs.add(("target", pat_ref))
            refs.append({"role": "target", "reference": pat_ref})

    for tag, entry in (citation_map or {}).items():
        if not isinstance(entry, Mapping):
            continue
        res_type = str(entry.get("resourceType") or "").strip()
        res_id = str(entry.get("id") or "").strip()
        if not res_type or not res_id:
            continue
        candidate = f"{res_type}/{res_id}"
        if not _SAFE_FHIR_REF_RE.match(candidate):
            continue
        if candidate not in seen_docs and len(docs) < 100:
            seen_docs.add(candidate)
            docs.append({"id": candidate, "score": 1.0})
        if (only_tags is None or str(tag) in only_tags) and ("input", candidate) not in seen_refs:
            seen_refs.add(("input", candidate))
            refs.append({"role": "input", "reference": candidate})

    return refs, docs


def build_wahs_medlog_events(
    *,
    receipt: Mapping[str, Any],
    patient_id: Optional[str],
    verified_sub: Optional[str],
    requested_model: str,
    upstream_model: str,
    engine_version: str,
    profile_id: str,
    prompt_id: str,
    prompt_sha256: str,
    condensation_meta: Mapping[str, Any],
    enrichers: Sequence[Mapping[str, Any]],
    citation_map: Mapping[str, Mapping[str, Any]],
    conversation_turns: Sequence[Mapping[str, Any]],
    system_prompt: str,
    answer_text: str,
    total_latency_ms: float,
    content_mode: str = DEFAULT_CONTENT_MODE,
    caller_type: Optional[str] = None,
    caller_id: Optional[str] = None,
    session_id: Optional[str] = None,
    lineage_run_id: Optional[str] = None,
    ended_at_dt: Optional[datetime] = None,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Project one `wahs-engine` turn into PHI-safe `MedLog v0.1` events."""
    mode = normalize_medlog_content_mode(content_mode)
    redacted = mode == "redacted"

    run_id = str(receipt["run_id"])
    start_event_id = str(receipt["start_event_id"])
    output_event_id = str(receipt["output_event_id"])

    end_dt = ended_at_dt or _utc_now()
    lat_ms = max(0, int(round(total_latency_ms)))
    start_dt = end_dt - timedelta(milliseconds=lat_ms)
    started_at = _iso_utc(start_dt)
    ended_at = _iso_utc(end_dt)

    sys_meta: Dict[str, Any] = {
        "hostname": socket.gethostname(),
        "app_name": "wahs-engine",
        "proc_id": str(os.getpid()),
        "latency_ms": lat_ms,
    }

    norm_caller_type = str(caller_type or "").strip().lower()
    if norm_caller_type not in _VALID_CALLER_TYPES:
        norm_caller_type = "patient" if verified_sub else "service"
    eff_caller_id = (caller_id or verified_sub or "wahs-client").strip() or "wahs-client"
    if redacted and verified_sub and eff_caller_id == verified_sub:
        sub_hash = hashlib.sha256(verified_sub.encode("utf-8")).hexdigest()[:16]
        eff_caller_id = f"sub-sha256:{sub_hash}"

    clean_patient = (patient_id or "").strip()
    target_identity = (
        {"target_type": "patient", "target_id": clean_patient}
        if clean_patient and _SAFE_IDENT_RE.match(clean_patient)
        else {"target_type": "none"}
    )

    resolved_lineage: Optional[str] = None
    if lineage_run_id and str(lineage_run_id).strip():
        cand = str(lineage_run_id).strip()
        try:
            resolved_lineage = str(uuid.UUID(cand))
        except ValueError:
            resolved_lineage = str(uuid.uuid5(uuid.NAMESPACE_URL, cand))

    cited_tags = _extract_cited_tags(answer_text)
    target_only_refs, retrieval_docs = _opaque_fhir_refs_from_citation_map(
        clean_patient or None, citation_map, only_tags=set()
    )
    output_refs, _ = _opaque_fhir_refs_from_citation_map(
        clean_patient or None,
        citation_map,
        only_tags=cited_tags if cited_tags else None,
    )

    def _base_semantic(refs: List[Dict[str, str]]) -> Dict[str, Any]:
        ctx_obj: Dict[str, Any] = {
            "fhir": {
                "version": "4.0.1",
                "recorded": ended_at,
                "occurred_period": {"start": started_at, "end": ended_at},
                **({"references": refs} if refs else {}),
            }
        }
        if session_id and str(session_id).strip():
            ctx_obj["session"] = {"id": str(session_id).strip()}
        if resolved_lineage:
            ctx_obj["lineage"] = {
                "run_id": resolved_lineage,
                "job": {
                    "namespace": "openclinai.wahs-engine",
                    "name": f"{profile_id or 'default'}@{requested_model}",
                },
            }
        return ctx_obj

    last_question = ""
    for turn in reversed(conversation_turns):
        if isinstance(turn, Mapping) and str(turn.get("role") or "") == "user":
            last_question = str(turn.get("content") or "")
            break

    start_semantic = _base_semantic(target_only_refs)
    if not redacted:
        start_semantic["system_instructions"] = [
            {"type": "text", "content": system_prompt}
        ]
        start_semantic["input_messages"] = [
            {
                "role": str(t.get("role") or "user"),
                "parts": [{"type": "text", "content": str(t.get("content") or "")}],
            }
            for t in conversation_turns
            if isinstance(t, Mapping) and str(t.get("content") or "")
        ]

    start_payload: Dict[str, Any] = {
        "event_id": start_event_id,
        "run_id": run_id,
        "timestamp": started_at,
        "medlog_version": MEDLOG_VERSION,
        "system_metadata": dict(sys_meta),
        "model_instance": {
            "model_id": upstream_model,
            "model_version": f"{requested_model}:{profile_id or 'default'}@{engine_version}",
        },
        "user_identity": {
            "caller_type": norm_caller_type,
            "caller_id": eff_caller_id,
        },
        "target_identity": target_identity,
        "inputs": {
            "prompt": (
                _redact_digest(last_question)
                if redacted
                else (last_question[:2000] if last_question else "(empty)")
            ),
            "input_uri": f"urn:openclinai:wahs-input:{run_id}",
        },
        "semantic_context": start_semantic,
    }
    events: List[Tuple[str, Dict[str, Any]]] = [
        ("/event/inference-start", start_payload)
    ]

    # Artifact 1: Condensation & token-budget receipt (strictly numeric/structural scalars)
    safe_condensation = {
        "tier": condensation_meta.get("tier"),
        "tier_name": condensation_meta.get("tier_name")
        if _SAFE_IDENT_RE.match(str(condensation_meta.get("tier_name") or ""))
        else None,
        "profile_id": profile_id,
        "prompt_id": prompt_id,
        "prompt_sha256": (prompt_sha256 or "")[:12],
        "budget_effective": condensation_meta.get("budget_effective"),
        "actual_tokens": condensation_meta.get("actual_tokens"),
        "exact_prompt_tokens": condensation_meta.get("exact_prompt_tokens"),
        "omitted_clinical_items": condensation_meta.get("omitted_clinical_items"),
        "cache_hit": bool(condensation_meta.get("cache_hit")),
        "prefix_cache_key_hash": str(condensation_meta.get("prefix_cache_key_hash") or "")[:20],
    }
    artifact_count = 1 + len(enrichers)
    cond_ts = _iso_utc(
        start_dt + timedelta(milliseconds=lat_ms * (1 / (artifact_count + 1)))
    )
    cond_semantic = _base_semantic(target_only_refs)
    if retrieval_docs:
        cond_semantic["retrieval_documents"] = retrieval_docs
    events.append(
        (
            "/event/internal-artifact",
            {
                "event_id": str(
                    uuid.uuid5(uuid.NAMESPACE_URL, f"urn:openclinai:wahs-condense:{run_id}")
                ),
                "run_id": run_id,
                "parent_event_id": start_event_id,
                "timestamp": cond_ts,
                "medlog_version": MEDLOG_VERSION,
                "system_metadata": {
                    "hostname": sys_meta["hostname"],
                    "app_name": sys_meta["app_name"],
                    "proc_id": sys_meta["proc_id"],
                },
                "artifact": {
                    "artifact_type": "text_chunk",
                    "artifact_uri": f"urn:openclinai:wahs-artifact:{run_id}:1:condensation",
                    "mime_type": "application/json",
                    "description": f"wahs_step:condensation {json.dumps(safe_condensation)}",
                },
                "semantic_context": cond_semantic,
            },
        )
    )

    # Artifacts 2..N: Active deterministic enrichers (strictly non-PHI disclosures)
    for idx, enr in enumerate(enrichers, start=2):
        if not isinstance(enr, Mapping):
            continue
        raw_id = str(enr.get("id") or enr.get("enricher_id") or f"enricher-{idx}").strip()
        safe_id = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw_id).strip("-") or f"enricher-{idx}"
        step_id = str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"urn:openclinai:wahs-enricher:{run_id}:{idx}:{safe_id}")
        )
        step_ts = _iso_utc(
            start_dt + timedelta(milliseconds=lat_ms * (idx / (artifact_count + 1)))
        )
        safe_enr = {
            "id": safe_id,
            "applied": bool(enr.get("applied", True)),
            "tokens": int(enr.get("tokens") or enr.get("used_tokens") or 0),
            "items": int(enr.get("items") or enr.get("matched_count") or 0),
        }
        enr_semantic = _base_semantic(target_only_refs)
        enr_semantic["tool"] = {
            "name": safe_id,
            "call_id": step_id,
            "type": "wahs_enricher",
        }
        events.append(
            (
                "/event/internal-artifact",
                {
                    "event_id": step_id,
                    "run_id": run_id,
                    "parent_event_id": start_event_id,
                    "timestamp": step_ts,
                    "medlog_version": MEDLOG_VERSION,
                    "system_metadata": {
                        "hostname": sys_meta["hostname"],
                        "app_name": sys_meta["app_name"],
                        "proc_id": sys_meta["proc_id"],
                    },
                    "artifact": {
                        "artifact_type": "tool_call",
                        "artifact_uri": f"urn:openclinai:wahs-artifact:{run_id}:{idx}:{safe_id}",
                        "mime_type": "application/json",
                        "description": f"wahs_step:enricher {json.dumps(safe_enr)}",
                    },
                    "semantic_context": enr_semantic,
                },
            )
        )

    out_semantic = _base_semantic(output_refs)
    if not redacted:
        out_semantic["output_messages"] = [
            {
                "role": "assistant",
                "parts": [{"type": "text", "content": answer_text or "(empty)"}],
                "finish_reason": "stop",
            }
        ]
    events.append(
        (
            "/event/human-output",
            {
                "event_id": output_event_id,
                "run_id": run_id,
                "parent_event_id": start_event_id,
                "timestamp": ended_at,
                "medlog_version": MEDLOG_VERSION,
                "system_metadata": dict(sys_meta),
                "output": {
                    "output_type": "text",
                    "output_uri": f"urn:openclinai:wahs-output:{run_id}",
                    "summary": (
                        _redact_digest(
                            answer_text, extra=f":cited={len(cited_tags)}"
                        )
                        if redacted
                        else (answer_text or "")
                    ),
                },
                "semantic_context": out_semantic,
            },
        )
    )
    return events


async def _post_medlog_events_async(
    endpoint: str,
    api_key: str,
    events: Sequence[Tuple[str, Dict[str, Any]]],
    *,
    traceparent: Optional[str] = None,
    timeout_s: float = 5.0,
) -> None:
    base = endpoint.rstrip("/")
    headers = {"X-API-Key": api_key, "Content-Type": "application/json"}
    if isinstance(traceparent, str) and traceparent.strip():
        headers["traceparent"] = traceparent.strip()
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        for path, payload in events:
            url = f"{base}{path}"
            last_err: Optional[Exception] = None
            for attempt in range(2):
                try:
                    resp = await client.post(url, json=payload, headers=headers)
                    if resp.status_code in {200, 201}:
                        last_err = None
                        break
                    if resp.status_code == 400 and "duplicate_event" in resp.text:
                        last_err = None
                        break
                    if resp.status_code >= 500 and attempt == 0:
                        await asyncio.sleep(0.15)
                        continue
                    logger.warning(
                        "WAHS MedLog event rejected (%s -> HTTP %s): %s",
                        path,
                        resp.status_code,
                        resp.text[:250],
                    )
                    last_err = None
                    break
                except Exception as exc:  # pragma: no cover - transport guard
                    last_err = exc
                    if attempt == 0:
                        await asyncio.sleep(0.15)
            if last_err is not None:
                logger.warning("WAHS MedLog event post failed (%s): %s", path, last_err)


def schedule_medlog_events(
    *,
    endpoint: str,
    api_key: str,
    events: Sequence[Tuple[str, Dict[str, Any]]],
    traceparent: Optional[str] = None,
    timeout_s: float = 5.0,
) -> None:
    """Schedule non-blocking MedLog HTTP emission when `endpoint` and `api_key` are set."""
    clean_ep = (endpoint or "").strip().rstrip("/")
    clean_key = (api_key or "").strip()
    if not clean_ep or not clean_key or not events:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None and loop.is_running():
        task = loop.create_task(
            _post_medlog_events_async(
                clean_ep,
                clean_key,
                events,
                traceparent=traceparent,
                timeout_s=timeout_s,
            )
        )
        _PENDING_TASKS.add(task)
        task.add_done_callback(_PENDING_TASKS.discard)


async def drain_pending_medlog_tasks(timeout: float = 10.0) -> None:
    """Await scheduled MedLog tasks during shutdown or unit tests."""
    tasks = list(_PENDING_TASKS)
    if tasks:
        await asyncio.wait(tasks, timeout=timeout)
