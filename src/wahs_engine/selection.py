"""Deterministic citation-to-FHIR-reference expansion for the Chat 1 (`ips-builder`) skill."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

_ALLOWED_MODES = frozenset({"replace_selection", "add_to_selection", "remove_from_selection"})
_SKIP_RESOURCE_TYPES = frozenset({"Patient", "CompletenessManifest", "Manifest", "System", "DocumentReference"})
_FENCE_OPEN = "```wahs-selection"
_FENCE_RE = re.compile(
    r"```(?:wahs-selection|json)\s*(\{.*?\})\s*```",
    flags=re.DOTALL | re.IGNORECASE,
)


def _format_fhir_ref(resource_type: str, resource_id: str) -> Optional[str]:
    rtype = str(resource_type or "").strip()
    rid = str(resource_id or "").strip()
    if not rtype or not rid or rtype in _SKIP_RESOURCE_TYPES:
        return None
    if rid.startswith(f"{rtype}/"):
        return rid
    if "/" in rid:
        return rid
    return f"{rtype}/{rid}"


_DEFAULT_MAX_MEMBERS_PER_CITATION = 3
# Record types where every record in a folded series matters to the recipient: a school or
# travel summary needs each dose of a vaccine series, not just the latest three.
_FULL_HISTORY_RESOURCE_TYPES = frozenset({"Immunization", "AllergyIntolerance"})


def expand_citations_to_refs(
    citation_ids: Iterable[Any],
    citation_map: Mapping[str, Mapping[str, Any]],
    *,
    max_members_per_citation: int = _DEFAULT_MAX_MEMBERS_PER_CITATION,
) -> Tuple[List[int], List[str]]:
    """Expand integer `[N]` citations into verified, deduplicated `ResourceType/id` refs.

    For folded series (`memberIds` or `memberUuids`, stored chronologically oldest-first),
    keeps the entry's primary/latest ID plus up to `max_members_per_citation` most recent
    member references so a specialist summary never balloons to hundreds of decades-old
    lab rows. Immunizations and allergies keep the full series.
    """
    valid_citations: List[int] = []
    seen_citations: set[int] = set()
    refs: List[str] = []
    seen_refs: set[str] = set()
    default_cap = max(1, int(max_members_per_citation))

    for raw_cid in citation_ids:
        try:
            cid = int(str(raw_cid).strip().lstrip("[").rstrip("]"))
        except (TypeError, ValueError):
            continue
        if cid <= 0 or cid in seen_citations:
            continue
        entry = citation_map.get(str(cid))
        if not isinstance(entry, Mapping):
            continue
        rtype = str(entry.get("resourceType") or "").strip()
        if not rtype or rtype in _SKIP_RESOURCE_TYPES:
            continue

        cap = None if rtype in _FULL_HISTORY_RESOURCE_TYPES else default_cap
        entry_refs: List[str] = []
        primary_ref = _format_fhir_ref(rtype, str(entry.get("id") or entry.get("resourceUuid") or ""))
        if primary_ref:
            entry_refs.append(primary_ref)

        members = entry.get("memberIds") or entry.get("memberUuids")
        if isinstance(members, Sequence) and not isinstance(members, (str, bytes)) and len(members) > 0:
            # memberIds are ordered chronologically (oldest first, newest last)
            for member_id in reversed(members):
                if cap is not None and len(entry_refs) >= cap:
                    break
                ref = _format_fhir_ref(rtype, str(member_id))
                if ref and ref not in entry_refs:
                    entry_refs.append(ref)

        if not entry_refs:
            continue
        seen_citations.add(cid)
        valid_citations.append(cid)
        for ref in entry_refs:
            if ref not in seen_refs:
                seen_refs.add(ref)
                refs.append(ref)

    return valid_citations, refs


def _bare_id(ref: str) -> str:
    return ref.split("/", 1)[1] if "/" in ref else ref


def extract_proposed_selection(
    raw_text: str,
    citation_map: Mapping[str, Mapping[str, Any]],
    *,
    default_purpose: str = "",
    sensitive_lookup: Optional[Mapping[str, str]] = None,
    exclude_ids: Optional[Iterable[str]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Strip any fenced `wahs-selection` JSON block and expand citations via `citation_map`.

    Free-text clinical notes (`DocumentReference` and any IDs in `exclude_ids`, such as
    note-bearing `DiagnosticReport`s from `extracted.notes`) are dropped from Chat 1
    selection so summaries stay strictly structured at this stage.

    Sensitivity is decided by `sensitive_lookup` (FHIR id -> category, built from code lists in
    `sensitivity.py`), never by the model: any selected record found there is held back in
    `sensitive_prompt_refs` instead of `include_refs`. Records the model marked as sensitive are
    treated as ordinary candidates and classified the same way.

    When the model returns no selection block, nothing is selected (`mode: no_change`) rather
    than guessing from the citations in its prose.
    """
    text = str(raw_text or "")
    parsed_obj: Optional[Dict[str, Any]] = None
    matched_span: Optional[Tuple[int, int]] = None

    for match in _FENCE_RE.finditer(text):
        blob = match.group(1).strip()
        try:
            candidate = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and (
            "include_citations" in candidate
            or "sensitive_citations" in candidate
            or "wahs-selection" in match.group(0).lower()
        ):
            parsed_obj = candidate
            matched_span = match.span()

    if matched_span is not None:
        display_text = (text[: matched_span[0]] + text[matched_span[1] :]).strip()
    else:
        display_text = text.strip()

    if parsed_obj is not None:
        raw_mode = str(parsed_obj.get("mode") or "replace_selection").strip().lower()
        mode = raw_mode if raw_mode in _ALLOWED_MODES else "replace_selection"
        candidates: List[Any] = []
        for key in ("include_citations", "sensitive_citations"):
            raw = parsed_obj.get(key)
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                candidates.extend(raw)
        cids, refs = expand_citations_to_refs(candidates, citation_map)
        excluded_bare = {_bare_id(str(x)) for x in (exclude_ids or ()) if x}
        lookup = sensitive_lookup or {}
        inc_refs: List[str] = []
        sens_refs: List[str] = []
        sens_categories: Dict[str, str] = {}
        excluded_note_count = 0
        for ref in refs:
            bare = _bare_id(ref)
            if bare in excluded_bare:
                excluded_note_count += 1
                continue
            cat = lookup.get(bare)
            if cat:
                sens_refs.append(ref)
                sens_categories[ref] = cat
            else:
                inc_refs.append(ref)
        proposed: Dict[str, Any] = {
            "purpose": str(parsed_obj.get("purpose") or default_purpose).strip(),
            "mode": mode,
            "include_citations": cids,
            "include_refs": inc_refs,
            "sensitive_prompt_refs": sens_refs,
            "sensitive_categories": sens_categories,
            "excluded_note_count": excluded_note_count,
            "summary_rationale": str(parsed_obj.get("summary_rationale") or "").strip(),
            "source": "structured_block",
        }
        return display_text, proposed

    # No selection block: change nothing rather than guess from the citations in the prose
    return display_text, {
        "purpose": str(default_purpose or "").strip(),
        "mode": "no_change",
        "include_citations": [],
        "include_refs": [],
        "sensitive_prompt_refs": [],
        "sensitive_categories": {},
        "summary_rationale": "",
        "source": "missing_block",
    }


class StreamingSelectionFilter:
    """Holds back a trailing ```wahs-selection JSON block while streaming visible text live."""

    def __init__(self) -> None:
        self._pending = ""
        self._suppressing = False
        self._raw_parts: List[str] = []

    def feed(self, piece: str) -> str:
        if not piece:
            return ""
        self._raw_parts.append(piece)
        if self._suppressing:
            return ""
        self._pending += piece
        lower = self._pending.lower()
        idx = lower.find(_FENCE_OPEN)
        if idx >= 0:
            visible = self._pending[:idx]
            self._pending = ""
            self._suppressing = True
            return visible
        # Hold back any suffix that could be the start of ```wahs-selection
        hold = 0
        max_k = min(len(_FENCE_OPEN) - 1, len(lower))
        for k in range(max_k, 0, -1):
            if lower.endswith(_FENCE_OPEN[:k]):
                hold = k
                break
        if hold:
            visible = self._pending[:-hold]
            self._pending = self._pending[-hold:]
            return visible
        visible = self._pending
        self._pending = ""
        return visible

    def flush(self) -> str:
        if self._suppressing:
            self._pending = ""
            return ""
        rem = self._pending
        self._pending = ""
        return rem

    @property
    def raw_text(self) -> str:
        return "".join(self._raw_parts)
