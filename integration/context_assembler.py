"""Deterministic provenance-tagged context assembly and deduplication (stdlib only)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from integration.context_budget import allocate_budget
from integration.contracts import (
    TRUST_LABEL,
    ContextItem,
    IntegrationError,
    approx_tokens_from_bytes,
    redact_sensitive,
    utf8_bytes,
)

_RANGE_MERGE_SOURCE_TYPES = frozenset({"source", "symbol"})
_EVIDENCE_SOURCE_TYPES = frozenset(
    {"dependency", "knowledge", "map", "source", "symbol", "test"}
)

_FRESHNESS_RANK: dict[str, int] = {
    "stale": 0,
    "expired": 0,
    "outdated": 0,
    "missing": 1,
    "invalid": 1,
    "unknown": 2,
    "current": 3,
    "fresh": 4,
}


def _valid_line_range(line_range: Any) -> tuple[int, int] | None:
    if line_range is None:
        return None
    if isinstance(line_range, (list, tuple)) and len(line_range) == 2:
        start, end = line_range
        if (
            not isinstance(start, bool)
            and not isinstance(end, bool)
            and isinstance(start, int)
            and isinstance(end, int)
            and 1 <= start <= end
        ):
            return (start, end)
    return None


def _conservative_freshness(first: str, second: str) -> str:
    f1 = first.strip().lower()
    f2 = second.strip().lower()
    if f1 == f2:
        return first
    r1 = _FRESHNESS_RANK.get(f1, 1)
    r2 = _FRESHNESS_RANK.get(f2, 1)
    return first if r1 <= r2 else second


def _merge_snippet_contents(
    content_a: str,
    range_a: tuple[int, int],
    content_b: str,
    range_b: tuple[int, int],
) -> str:
    lines_a = content_a.splitlines()
    lines_b = content_b.splitlines()
    span_a = range_a[1] - range_a[0] + 1
    span_b = range_b[1] - range_b[0] + 1

    # Exact line-span alignment when content lines correspond 1:1 with range lines.
    if len(lines_a) == span_a and len(lines_b) == span_b:
        if range_b[1] <= range_a[1]:
            return content_a
        overlap = range_a[1] - range_b[0] + 1
        return "\n".join(lines_a + lines_b[max(0, overlap):])

    # Fallback: longest exact suffix-prefix overlap between line arrays.
    max_overlap = min(len(lines_a), len(lines_b))
    overlap = 0
    for k in range(max_overlap, 0, -1):
        if lines_a[-k:] == lines_b[:k]:
            overlap = k
            break
    if overlap == len(lines_b):
        return content_a
    return "\n".join(lines_a + lines_b[overlap:])


def _merge_line_range_items(first: ContextItem, second: ContextItem) -> ContextItem:
    assert first.line_range is not None and second.line_range is not None
    r1 = first.line_range
    r2 = second.line_range
    merged_range = (min(r1[0], r2[0]), max(r1[1], r2[1]))

    if r2[1] <= r1[1] and r2[0] >= r1[0]:
        merged_content = first.content
    else:
        merged_content = _merge_snippet_contents(first.content, r1, second.content, r2)

    primary = first if (first.priority, first.item_id) <= (second.priority, second.item_id) else second
    other = second if primary is first else first

    if primary.section_or_symbol and other.section_or_symbol and primary.section_or_symbol != other.section_or_symbol:
        sec_parts = sorted({primary.section_or_symbol, other.section_or_symbol})
        section_or_symbol = ", ".join(sec_parts)
    else:
        section_or_symbol = primary.section_or_symbol or other.section_or_symbol

    if primary.selection_reason == other.selection_reason:
        selection_reason = primary.selection_reason
    else:
        reason_parts = [p for p in (primary.selection_reason, other.selection_reason) if p]
        selection_reason = "; ".join(dict.fromkeys(reason_parts))

    return ContextItem(
        item_id=primary.item_id,
        priority=min(first.priority, second.priority),
        source_type=primary.source_type,
        source_ref=primary.source_ref,
        section_or_symbol=section_or_symbol,
        content=merged_content,
        required=bool(first.required or second.required),
        freshness_status=_conservative_freshness(
            first.freshness_status, second.freshness_status
        ),
        selection_reason=selection_reason,
        snapshot_id=primary.snapshot_id or other.snapshot_id,
        line_range=merged_range,
        trust=TRUST_LABEL,
    )


def _normalize_item(item: ContextItem) -> ContextItem:
    return ContextItem(
        item_id=item.item_id,
        priority=item.priority,
        source_type=item.source_type,
        source_ref=item.source_ref,
        section_or_symbol=item.section_or_symbol,
        content=redact_sensitive(item.content),
        required=item.required,
        freshness_status=item.freshness_status,
        selection_reason=redact_sensitive(item.selection_reason),
        snapshot_id=item.snapshot_id,
        line_range=_valid_line_range(item.line_range),
        trust=TRUST_LABEL,
    )


def deduplicate_items(items: list[ContextItem]) -> tuple[list[ContextItem], int]:
    """Deduplicate context items deterministically.

    - Merges/deduplicates overlapping ``line_range`` entries sharing ``source_ref``
      across ``source`` and ``symbol`` items.
    - Removes duplicate exact content for non-P0 items while preserving distinct
      ``priority==0`` constraints (different ``item_id``).
    - Removes duplicate ``(source_ref, section_or_symbol)`` pairs keeping the
      higher-priority / earlier item (preserving distinct P0 constraints).
    """
    normalized: list[ContextItem] = []
    for idx, item in enumerate(items):
        if not isinstance(item, ContextItem):
            raise IntegrationError(
                f"expected ContextItem at index {idx}, got {type(item).__name__}"
            )
        normalized.append(_normalize_item(item))

    dedup_count = 0

    # Pass 1: Merge overlapping line_range items for same source_ref (source/symbol).
    grouped_ranges: dict[str, list[ContextItem]] = {}
    passthrough: list[ContextItem] = []

    for item in normalized:
        if (
            item.source_type in _RANGE_MERGE_SOURCE_TYPES
            and item.source_ref
            and item.line_range is not None
            and item.priority != 0
        ):
            grouped_ranges.setdefault(item.source_ref, []).append(item)
        else:
            passthrough.append(item)

    merged_range_items: list[ContextItem] = []
    for source_ref in sorted(grouped_ranges):
        group = sorted(
            grouped_ranges[source_ref],
            key=lambda i: (i.line_range[0], i.priority, -i.line_range[1], i.item_id),  # type: ignore[index]
        )
        current = group[0]
        for candidate in group[1:]:
            assert current.line_range is not None and candidate.line_range is not None
            if candidate.line_range[0] <= current.line_range[1]:
                current = _merge_line_range_items(current, candidate)
                dedup_count += 1
            else:
                merged_range_items.append(current)
                current = candidate
        merged_range_items.append(current)

    # Pass 2: Deterministic id, exact content, and (source_ref, section_or_symbol) dedup.
    combined = passthrough + merged_range_items
    combined.sort(key=lambda i: (i.priority, i.source_type, i.item_id))

    result: list[ContextItem] = []
    seen_ids: set[str] = set()
    seen_contents: set[str] = set()
    seen_sections: dict[tuple[str, str], ContextItem] = {}

    for item in combined:
        if item.item_id in seen_ids:
            dedup_count += 1
            continue

        norm_content = item.content.strip()
        section_key = (item.source_ref, item.section_or_symbol)
        has_section_key = bool(item.source_ref and item.section_or_symbol)

        if item.priority == 0:
            # Always keep distinct P0 constraints even with identical wording or section.
            seen_ids.add(item.item_id)
            if norm_content:
                seen_contents.add(norm_content)
            if has_section_key:
                seen_sections.setdefault(section_key, item)
            result.append(item)
            continue

        if norm_content and norm_content in seen_contents:
            dedup_count += 1
            continue

        if has_section_key and section_key in seen_sections:
            existing = seen_sections[section_key]
            # Preserve distinct non-overlapping source/symbol line ranges even if section label matches.
            both_ranged_source = (
                item.source_type in _RANGE_MERGE_SOURCE_TYPES
                and existing.source_type in _RANGE_MERGE_SOURCE_TYPES
                and item.line_range is not None
                and existing.line_range is not None
            )
            if not both_ranged_source:
                dedup_count += 1
                continue

        seen_ids.add(item.item_id)
        if norm_content:
            seen_contents.add(norm_content)
        if has_section_key:
            seen_sections.setdefault(section_key, item)
        result.append(item)

    result.sort(key=lambda i: (i.priority, i.source_type, i.item_id))
    return result, dedup_count


def _compact_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _format_refused_stale(item: ContextItem, reason: str) -> dict[str, Any]:
    safe_content = redact_sensitive(item.content)
    n_bytes = utf8_bytes(safe_content)
    return {
        "item_id": item.item_id,
        "priority": item.priority,
        "source_type": item.source_type,
        "source_ref": item.source_ref,
        "section_or_symbol": item.section_or_symbol,
        "line_range": list(item.line_range) if item.line_range else None,
        "snapshot_id": item.snapshot_id,
        "freshness_status": item.freshness_status,
        "selection_reason": item.selection_reason,
        "required": bool(item.required or item.priority == 0),
        "trust": TRUST_LABEL,
        "bytes": n_bytes,
        "estimated_tokens": approx_tokens_from_bytes(n_bytes),
        "compacted": False,
        "reason": reason,
    }


def _dedup_warnings(warnings: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for warning in warnings:
        safe = redact_sensitive(warning)
        if safe not in seen:
            seen.add(safe)
            out.append(safe)
    return sorted(out)


def assemble_context(
    *,
    task: str,
    constraints: list[str] | tuple[str, ...] = (),
    workflow_requirements: list[str] | tuple[str, ...] = (),
    state_summary: dict[str, Any] | None = None,
    freshness: dict[str, Any] | None = None,
    flowmap_items: list[dict[str, Any]] | None = None,
    knowledge_results: list[dict[str, Any]] | None = None,
    candidate_tests: list[dict[str, Any]] | None = None,
    decisions: list[str] | None = None,
    handoff_summary: str | None = None,
    extra_items: list[ContextItem] | None = None,
    budget_amount: int = 8192,
    budget_unit: str = "bytes",
    reserve_output: int = 0,
    safety_margin: int = 0,
    require_fresh: bool = False,
    tokenizer_fn: Callable[[str], int] | None = None,
) -> dict[str, Any]:
    """Assemble provenance-tagged, secret-redacted context within an explicit budget."""
    if not isinstance(task, str) or not task.strip():
        raise IntegrationError("task must be a non-empty string")

    top_freshness_status = "unknown"
    top_snapshot_id: str | None = None
    if freshness is not None:
        raw_status = freshness.get("status") or freshness.get("freshness_status") or "unknown"
        top_freshness_status = str(raw_status).strip().lower() or "unknown"
        raw_snap = freshness.get("snapshot_id")
        top_snapshot_id = str(raw_snap) if raw_snap is not None else None

    candidates: list[ContextItem] = []

    # P0 (required): user constraints and mandatory workflow requirements.
    for idx, text in enumerate(constraints):
        if text is None or not str(text).strip():
            continue
        candidates.append(
            ContextItem(
                item_id=f"constraint-{idx:03d}",
                priority=0,
                source_type="constraint",
                source_ref="user:constraints",
                section_or_symbol=f"constraint-{idx:03d}",
                content=redact_sensitive(str(text)),
                required=True,
                freshness_status="current",
                selection_reason="mandatory user constraint",
                trust=TRUST_LABEL,
            )
        )

    for idx, text in enumerate(workflow_requirements):
        if text is None or not str(text).strip():
            continue
        candidates.append(
            ContextItem(
                item_id=f"workflow-{idx:03d}",
                priority=0,
                source_type="workflow",
                source_ref="workflow:requirements",
                section_or_symbol=f"requirement-{idx:03d}",
                content=redact_sensitive(str(text)),
                required=True,
                freshness_status="current",
                selection_reason="mandatory workflow requirement",
                trust=TRUST_LABEL,
            )
        )

    # P1 (required for task): task description, project state, freshness status, blockers.
    candidates.append(
        ContextItem(
            item_id="task-000",
            priority=1,
            source_type="state",
            source_ref="user:task",
            section_or_symbol="task",
            content=redact_sensitive(task),
            required=True,
            freshness_status="current",
            selection_reason="active task definition",
            trust=TRUST_LABEL,
        )
    )

    if state_summary:
        state_freshness = str(
            state_summary.get("freshness_status")
            or (top_freshness_status if freshness is not None else "current")
        )
        candidates.append(
            ContextItem(
                item_id="state-000",
                priority=1,
                source_type="state",
                source_ref=str(state_summary.get("source_ref") or "project:state"),
                section_or_symbol="project-state",
                content=redact_sensitive(_compact_json(state_summary)),
                required=True,
                freshness_status=state_freshness,
                selection_reason="project state summary",
                snapshot_id=(
                    str(state_summary["snapshot_id"])
                    if state_summary.get("snapshot_id") is not None
                    else top_snapshot_id
                ),
                trust=TRUST_LABEL,
            )
        )
        blockers = state_summary.get("blockers")
        if blockers:
            blocker_text = (
                _compact_json(blockers) if not isinstance(blockers, str) else blockers
            )
            candidates.append(
                ContextItem(
                    item_id="state-blockers-000",
                    priority=1,
                    source_type="state",
                    source_ref=str(state_summary.get("source_ref") or "project:state"),
                    section_or_symbol="blockers",
                    content=redact_sensitive(blocker_text),
                    required=True,
                    freshness_status=state_freshness,
                    selection_reason="known project blockers",
                    snapshot_id=top_snapshot_id,
                    trust=TRUST_LABEL,
                )
            )

    if freshness is not None:
        candidates.append(
            ContextItem(
                item_id="freshness-000",
                priority=1,
                source_type="state",
                source_ref=str(freshness.get("source_ref") or "flowmap:freshness"),
                section_or_symbol="freshness-status",
                content=redact_sensitive(_compact_json(freshness)),
                required=True,
                freshness_status=top_freshness_status,
                selection_reason="snapshot freshness status",
                snapshot_id=top_snapshot_id,
                trust=TRUST_LABEL,
            )
        )

    # P2: flowmap symbols/source/dependencies and technical decisions.
    for idx, raw in enumerate(flowmap_items or ()):
        source_type = str(raw.get("source_type") or "symbol")
        source_ref = str(
            raw.get("source_ref") or raw.get("file") or raw.get("path") or ""
        )
        section = str(
            raw.get("section_or_symbol") or raw.get("symbol") or raw.get("name") or ""
        )
        content = str(
            raw.get("content") or raw.get("snippet") or raw.get("summary") or ""
        )
        item_freshness = str(
            raw.get("freshness_status")
            or raw.get("freshness")
            or (top_freshness_status if freshness is not None else "unknown")
        )
        item_snapshot = raw.get("snapshot_id")
        candidates.append(
            ContextItem(
                item_id=str(raw.get("item_id") or f"flowmap-{idx:03d}"),
                priority=int(raw.get("priority", 2)),
                source_type=source_type,
                source_ref=source_ref,
                section_or_symbol=section,
                content=redact_sensitive(content),
                required=bool(raw.get("required", False)),
                freshness_status=item_freshness,
                selection_reason=str(
                    raw.get("selection_reason") or "relevant flowmap evidence"
                ),
                snapshot_id=(
                    str(item_snapshot) if item_snapshot is not None else top_snapshot_id
                ),
                line_range=_valid_line_range(raw.get("line_range")),
                trust=TRUST_LABEL,
            )
        )

    for idx, text in enumerate(decisions or ()):
        if text is None or not str(text).strip():
            continue
        candidates.append(
            ContextItem(
                item_id=f"decision-{idx:03d}",
                priority=2,
                source_type="decision",
                source_ref="project:decisions",
                section_or_symbol=f"decision-{idx:03d}",
                content=redact_sensitive(str(text)),
                required=False,
                freshness_status="current",
                selection_reason="relevant technical decision",
                trust=TRUST_LABEL,
            )
        )

    # P3: routed knowledge entries and candidate tests.
    for idx, raw in enumerate(knowledge_results or ()):
        source_ref = str(
            raw.get("source_ref") or raw.get("path") or raw.get("source") or ""
        )
        section = str(
            raw.get("section_or_symbol")
            or raw.get("section")
            or raw.get("title")
            or raw.get("heading")
            or ""
        )
        content = str(
            raw.get("content")
            or raw.get("excerpt")
            or raw.get("summary")
            or raw.get("text")
            or ""
        )
        item_snapshot = raw.get("snapshot_id")
        candidates.append(
            ContextItem(
                item_id=str(raw.get("item_id") or f"knowledge-{idx:03d}"),
                priority=int(raw.get("priority", 3)),
                source_type="knowledge",
                source_ref=source_ref,
                section_or_symbol=section,
                content=redact_sensitive(content),
                required=bool(raw.get("required", False)),
                freshness_status=str(
                    raw.get("freshness_status") or raw.get("freshness") or "unknown"
                ),
                selection_reason=str(
                    raw.get("selection_reason") or "routed knowledge entry"
                ),
                snapshot_id=str(item_snapshot) if item_snapshot is not None else None,
                line_range=_valid_line_range(raw.get("line_range")),
                trust=TRUST_LABEL,
            )
        )

    for idx, raw in enumerate(candidate_tests or ()):
        source_ref = str(
            raw.get("source_ref") or raw.get("path") or raw.get("file") or ""
        )
        section = str(
            raw.get("section_or_symbol")
            or raw.get("test")
            or raw.get("symbol")
            or raw.get("name")
            or ""
        )
        default_content = (
            f"{source_ref}::{section}"
            if source_ref and section
            else (source_ref or section)
        )
        content = str(
            raw.get("content")
            or raw.get("reason")
            or raw.get("summary")
            or default_content
        )
        item_snapshot = raw.get("snapshot_id")
        candidates.append(
            ContextItem(
                item_id=str(raw.get("item_id") or f"test-{idx:03d}"),
                priority=int(raw.get("priority", 3)),
                source_type="test",
                source_ref=source_ref,
                section_or_symbol=section,
                content=redact_sensitive(content),
                required=bool(raw.get("required", False)),
                freshness_status=str(
                    raw.get("freshness_status")
                    or (top_freshness_status if freshness is not None else "unknown")
                ),
                selection_reason=str(
                    raw.get("selection_reason") or "candidate verification test"
                ),
                snapshot_id=(
                    str(item_snapshot) if item_snapshot is not None else top_snapshot_id
                ),
                line_range=_valid_line_range(raw.get("line_range")),
                trust=TRUST_LABEL,
            )
        )

    # P4: optional handoff background.
    if handoff_summary and str(handoff_summary).strip():
        candidates.append(
            ContextItem(
                item_id="handoff-000",
                priority=4,
                source_type="handoff",
                source_ref="project:handoff",
                section_or_symbol="handoff-summary",
                content=redact_sensitive(str(handoff_summary)),
                required=False,
                freshness_status="current",
                selection_reason="optional handoff background",
                trust=TRUST_LABEL,
            )
        )

    for idx, extra in enumerate(extra_items or ()):
        if not isinstance(extra, ContextItem):
            raise IntegrationError(
                f"expected ContextItem in extra_items at index {idx}, "
                f"got {type(extra).__name__}"
            )
        candidates.append(_normalize_item(extra))

    # Detect missing provenance and conflicting freshness statuses across candidates.
    warnings: list[str] = []
    evidence_freshness_statuses: set[str] = set()
    if freshness is not None and top_freshness_status and top_freshness_status != "current":
        evidence_freshness_statuses.add(top_freshness_status)

    for item in candidates:
        if item.source_type in _EVIDENCE_SOURCE_TYPES:
            if not item.source_ref.strip():
                warnings.append(
                    f"missing source_ref provenance on item {item.item_id!r} "
                    f"({item.source_type})"
                )
            norm_f = item.freshness_status.strip().lower()
            if not norm_f or norm_f == "unknown":
                warnings.append(
                    f"missing or unknown freshness_status on item {item.item_id!r} "
                    f"({item.source_type})"
                )
            if norm_f and norm_f != "current":
                evidence_freshness_statuses.add(norm_f)

    if len(evidence_freshness_statuses) > 1:
        warnings.append(
            "conflicting freshness statuses detected: "
            f"{sorted(evidence_freshness_statuses)}"
        )

    # Enforce require_fresh BEFORE deduplication so stale items are explicitly
    # refused and never masked by a duplicate fresh item sharing the same section.
    refused_stale: list[dict[str, Any]] = []
    stale_refused = False
    snapshot_not_fresh = freshness is not None and top_freshness_status != "fresh"

    if require_fresh:
        fresh_candidates: list[ContextItem] = []
        if snapshot_not_fresh:
            stale_refused = True
            warnings.append(
                f"require_fresh=True refused source/symbol evidence because snapshot "
                f"freshness status is {top_freshness_status!r}"
            )
        for item in candidates:
            norm_f = item.freshness_status.strip().lower()
            if item.source_type in _RANGE_MERGE_SOURCE_TYPES and (
                snapshot_not_fresh or norm_f != "fresh"
            ):
                stale_refused = True
                refused_stale.append(
                    _format_refused_stale(item, "refused-stale-require-fresh")
                )
                warnings.append(
                    f"refused stale {item.source_type} item {item.item_id!r} "
                    f"(freshness={norm_f!r}) because require_fresh=True"
                )
            else:
                fresh_candidates.append(item)
    else:
        fresh_candidates = candidates

    # Deduplicate eligible items before budget allocation.
    eligible, pre_dedup_count = deduplicate_items(fresh_candidates)

    allocation = allocate_budget(
        eligible,
        budget_amount=budget_amount,
        budget_unit=budget_unit,
        reserve_output=reserve_output,
        safety_margin=safety_margin,
        tokenizer_fn=tokenizer_fn,
    )

    all_omitted = sorted(
        list(allocation["omitted_items"]) + refused_stale,
        key=lambda e: (e["priority"], e["source_type"], e["item_id"], e["reason"]),
    )
    all_warnings = _dedup_warnings(warnings + list(allocation["warnings"]))

    final_status = "stale" if stale_refused else str(allocation["status"])

    provenance = [
        {
            "item_id": entry["item_id"],
            "source_type": entry["source_type"],
            "source_ref": entry["source_ref"],
            "section_or_symbol": entry["section_or_symbol"],
            "line_range": entry["line_range"],
            "snapshot_id": entry["snapshot_id"],
            "freshness_status": entry["freshness_status"],
            "trust": entry["trust"],
        }
        for entry in allocation["selected_items"]
    ]

    result = dict(allocation)
    result["status"] = final_status
    result["trust"] = TRUST_LABEL
    result["freshness_status"] = top_freshness_status
    result["require_fresh"] = require_fresh
    result["refused_stale_count"] = len(refused_stale)
    result["deduplicated_count"] = pre_dedup_count + int(allocation["deduplicated_count"])
    result["omitted_items"] = all_omitted
    result["warnings"] = all_warnings
    result["provenance"] = provenance
    return result
