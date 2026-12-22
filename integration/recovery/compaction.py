"""Deterministic, zero-LLM, evidence-preserving structured context compaction (stdlib only)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any

from integration.context_budget import allocate_budget
from integration.contracts import ContextItem

from .contracts import (
    MANDATORY_COMPACTION_FIELDS,
    TOKEN_ESTIMATOR_LABEL,
    TRUST_LABEL,
    approx_tokens_from_bytes,
    utf8_bytes,
)
from .security import redact_secrets, sanitize_memory_payload, validate_test_evidence_strict

_BODY_KEYS = frozenset({"body", "content", "document", "full_content", "source", "text"})
_SECRET_DICT_KEYS = frozenset({
    "api_key",
    "apikey",
    "access_token",
    "auth_token",
    "client_secret",
    "passwd",
    "password",
    "secret_key",
})
_PATH_LINE_RE = re.compile(r"^(?P<path>.+?):(?P<start>\d+)(?:-(?P<end>\d+))?$")
_SYMBOL_DEF_RE = re.compile(r"^\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_RESOLVED_CONFLICT_STATUSES = frozenset({"resolved", "closed", "dismissed", "superseded"})


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sanitize_payload(value: Any) -> Any:
    """Sanitize recursively via recovery.security and redact secret-named dict values."""
    cleaned = sanitize_memory_payload(value)

    def _redact_dict_keys(obj: Any) -> Any:
        if isinstance(obj, list):
            return [_redact_dict_keys(item) for item in obj]
        if isinstance(obj, dict):
            out: dict[str, Any] = {}
            for k, v in obj.items():
                key_s = str(k)
                if key_s.casefold() in _SECRET_DICT_KEYS and isinstance(v, str) and v.strip():
                    out[key_s] = "[REDACTED]"
                else:
                    out[key_s] = _redact_dict_keys(v)
            return out
        return obj

    return _redact_dict_keys(cleaned)


def _normalize_path(raw: str) -> str:
    text = redact_secrets(raw).strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    parts = [p for p in text.split("/") if p and p != "."]
    return "/".join(parts) if parts else text


def _parse_line_range(value: Any, *, start_alt: Any = None, end_alt: Any = None) -> tuple[int, int] | None:
    start: int | None = None
    end: int | None = None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        raw_s, raw_e = value[0], value[1]
        if (
            not isinstance(raw_s, bool)
            and isinstance(raw_s, int)
            and not isinstance(raw_e, bool)
            and isinstance(raw_e, int)
        ):
            start, end = raw_s, raw_e
    elif isinstance(value, str):
        match = re.fullmatch(r"\s*(\d+)(?:\s*-\s*(\d+))?\s*", value)
        if match:
            start = int(match.group(1))
            end = int(match.group(2)) if match.group(2) is not None else start
    elif start_alt is not None or end_alt is not None:
        raw_s = start_alt if start_alt is not None else end_alt
        raw_e = end_alt if end_alt is not None else start_alt
        if (
            not isinstance(raw_s, bool)
            and isinstance(raw_s, int)
            and not isinstance(raw_e, bool)
            and isinstance(raw_e, int)
        ):
            start, end = raw_s, raw_e
    if start is None or end is None or start < 1 or end < 1:
        return None
    if end < start:
        start, end = end, start
    return (start, end)


def _merge_ranges(ranges: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], int]:
    """Merge overlapping or adjacent line ranges; return (merged, merges_performed)."""
    if not ranges:
        return [], 0
    ordered = sorted(ranges)
    merged: list[tuple[int, int]] = [ordered[0]]
    merges = 0
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1:
            merged[-1] = (prev_start, max(prev_end, end))
            merges += 1
        else:
            merged.append((start, end))
    return merged, merges


def _extract_symbol_from_body(text: str) -> str | None:
    for line in text.splitlines():
        match = _SYMBOL_DEF_RE.match(line)
        if match:
            return match.group(1)
    return None


def _compact_embedded_dict(
    raw: dict[str, Any],
) -> tuple[dict[str, Any], int]:
    """Sanitize a dict and replace embedded source/knowledge bodies with concise references."""
    cleaned = _sanitize_payload(raw)
    if not isinstance(cleaned, dict):
        return {}, 0
    compacted = 0
    present_body_keys = [k for k in _BODY_KEYS if k in cleaned and isinstance(cleaned[k], str) and cleaned[k].strip()]
    if present_body_keys:
        body_text = cleaned[present_body_keys[0]]
        is_knowledge = any(k in cleaned for k in ("entry_id", "doc_id", "knowledge_id")) or cleaned.get("kind") == "knowledge"
        is_source = any(
            k in cleaned for k in ("path", "file", "source_ref", "symbol", "name", "line_range", "start_line")
        ) or cleaned.get("kind") in ("source", "file", "symbol")
        if is_knowledge:
            entry_id = str(cleaned.get("entry_id") or cleaned.get("doc_id") or cleaned.get("knowledge_id") or "").strip()
            section = str(cleaned.get("section") or "").strip()
            ref: dict[str, Any] = {"entry_id": entry_id}
            if section:
                ref["section"] = section
            if isinstance(cleaned.get("version"), str) and cleaned["version"].strip():
                ref["version"] = cleaned["version"].strip()
            compacted += 1
            return ref, compacted
        if is_source:
            path_val = str(cleaned.get("path") or cleaned.get("file") or cleaned.get("source_ref") or "").strip()
            symbol_val = str(cleaned.get("symbol") or cleaned.get("name") or "").strip()
            if not symbol_val:
                inferred = _extract_symbol_from_body(body_text)
                if inferred:
                    symbol_val = inferred
            line_range = _parse_line_range(
                cleaned.get("line_range"),
                start_alt=cleaned.get("start_line"),
                end_alt=cleaned.get("end_line"),
            )
            out: dict[str, Any] = {}
            for k, v in sorted(cleaned.items()):
                if k in _BODY_KEYS:
                    continue
                out[k] = v
            if path_val:
                out["path"] = _normalize_path(path_val)
            if symbol_val:
                out["symbol"] = symbol_val
            if line_range is not None:
                out["line_range"] = list(line_range)
            compacted += 1
            return out, compacted
    return cleaned, compacted


def _dedupe_strings(values: Sequence[str]) -> tuple[list[str], int]:
    seen: set[str] = set()
    kept: list[str] = []
    removed = 0
    for item in values:
        safe = redact_secrets(str(item)).strip()
        if not safe:
            continue
        if safe in seen:
            removed += 1
            continue
        seen.add(safe)
        kept.append(safe)
    return kept, removed


def _dedupe_structured(
    values: Sequence[dict[str, Any] | str],
) -> tuple[list[dict[str, Any] | str], int, int]:
    seen: set[str] = set()
    kept: list[dict[str, Any] | str] = []
    duplicates_removed = 0
    references_compacted = 0
    for item in values:
        if isinstance(item, dict):
            cleaned, comp = _compact_embedded_dict(item)
            references_compacted += comp
            if not cleaned:
                continue
            key = _canonical_json(cleaned)
            if key in seen:
                duplicates_removed += 1
                continue
            seen.add(key)
            kept.append(cleaned)
        else:
            safe = redact_secrets(str(item)).strip()
            if not safe:
                continue
            key = _canonical_json(safe)
            if key in seen:
                duplicates_removed += 1
                continue
            seen.add(key)
            kept.append(safe)
    return kept, duplicates_removed, references_compacted


def _consolidate_file_refs(
    file_refs: Sequence[dict[str, Any] | str],
) -> tuple[list[dict[str, Any]], int, int]:
    """Normalize, strip embedded bodies, merge duplicate refs and overlapping line ranges per file."""
    grouped: dict[str, dict[str, Any]] = {}
    duplicates_removed = 0
    references_compacted = 0

    for item in file_refs:
        path_raw = ""
        line_range: tuple[int, int] | None = None
        symbols: set[str] = set()
        reasons: set[str] = set()
        had_body = False

        if isinstance(item, str):
            text = redact_secrets(item).strip()
            if not text:
                continue
            match = _PATH_LINE_RE.match(text)
            if match:
                path_raw = match.group("path")
                start = int(match.group("start"))
                end = int(match.group("end")) if match.group("end") is not None else start
                line_range = _parse_line_range((start, end))
            else:
                path_raw = text
        elif isinstance(item, dict):
            cleaned = _sanitize_payload(item)
            if not isinstance(cleaned, dict):
                continue
            path_raw = str(cleaned.get("path") or cleaned.get("file") or cleaned.get("source_ref") or "").strip()
            line_range = _parse_line_range(
                cleaned.get("line_range"),
                start_alt=cleaned.get("start_line"),
                end_alt=cleaned.get("end_line"),
            )
            sym_val = cleaned.get("symbol") or cleaned.get("name")
            if isinstance(sym_val, str) and sym_val.strip():
                symbols.add(sym_val.strip())
            syms_val = cleaned.get("symbols")
            if isinstance(syms_val, list):
                for s in syms_val:
                    if isinstance(s, str) and s.strip():
                        symbols.add(s.strip())
            reason_val = cleaned.get("reason")
            if isinstance(reason_val, str) and reason_val.strip():
                reasons.add(reason_val.strip())
            for body_key in _BODY_KEYS:
                raw_body = cleaned.get(body_key)
                if isinstance(raw_body, str) and raw_body.strip():
                    had_body = True
                    if not symbols:
                        inferred = _extract_symbol_from_body(raw_body)
                        if inferred:
                            symbols.add(inferred)
                    break
            if had_body:
                references_compacted += 1
        else:
            continue

        norm_path = _normalize_path(path_raw)
        if not norm_path:
            continue

        bucket = grouped.get(norm_path)
        if bucket is None:
            bucket = {
                "path": norm_path,
                "exact_seen": set(),
                "ranges": [],
                "symbols": set(),
                "reasons": set(),
                "compacted_body": False,
            }
            grouped[norm_path] = bucket

        exact_key = (line_range, tuple(sorted(symbols)), tuple(sorted(reasons)))
        if exact_key in bucket["exact_seen"]:
            duplicates_removed += 1
            if had_body:
                bucket["compacted_body"] = True
            continue
        bucket["exact_seen"].add(exact_key)

        if line_range is not None:
            if line_range in bucket["ranges"]:
                duplicates_removed += 1
            else:
                bucket["ranges"].append(line_range)
        bucket["symbols"].update(symbols)
        bucket["reasons"].update(reasons)
        if had_body:
            bucket["compacted_body"] = True

    consolidated: list[dict[str, Any]] = []
    for path in sorted(grouped):
        bucket = grouped[path]
        merged_ranges, merge_count = _merge_ranges(bucket["ranges"])
        references_compacted += merge_count
        entry: dict[str, Any] = {"path": path}
        if merged_ranges:
            entry["line_ranges"] = [[s, e] for s, e in merged_ranges]
            if len(merged_ranges) == 1:
                entry["line_range"] = [merged_ranges[0][0], merged_ranges[0][1]]
        if bucket["symbols"]:
            entry["symbols"] = sorted(bucket["symbols"])
        if bucket["reasons"]:
            entry["reasons"] = sorted(bucket["reasons"])
        if bucket["compacted_body"]:
            entry["body_compacted"] = True
        consolidated.append(entry)

    return consolidated, duplicates_removed, references_compacted


def _consolidate_symbol_refs(
    symbol_refs: Sequence[dict[str, Any] | str],
) -> tuple[list[dict[str, Any]], int, int]:
    """Normalize, strip embedded source bodies, and consolidate symbol references."""
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    duplicates_removed = 0
    references_compacted = 0

    for item in symbol_refs:
        path_norm = ""
        symbol_name = ""
        line_range: tuple[int, int] | None = None
        signature: str | None = None
        had_body = False

        if isinstance(item, str):
            text = redact_secrets(item).strip()
            if not text:
                continue
            if "::" in text:
                raw_path, raw_sym = text.split("::", 1)
                path_norm = _normalize_path(raw_path)
                symbol_name = raw_sym.strip()
            else:
                symbol_name = text
        elif isinstance(item, dict):
            cleaned = _sanitize_payload(item)
            if not isinstance(cleaned, dict):
                continue
            path_raw = str(cleaned.get("path") or cleaned.get("file") or cleaned.get("source_ref") or "").strip()
            if path_raw:
                path_norm = _normalize_path(path_raw)
            symbol_name = str(cleaned.get("symbol") or cleaned.get("name") or "").strip()
            line_range = _parse_line_range(
                cleaned.get("line_range"),
                start_alt=cleaned.get("start_line"),
                end_alt=cleaned.get("end_line"),
            )
            sig_val = cleaned.get("signature")
            if isinstance(sig_val, str) and sig_val.strip():
                signature = sig_val.strip()
            for body_key in _BODY_KEYS:
                raw_body = cleaned.get(body_key)
                if isinstance(raw_body, str) and raw_body.strip():
                    had_body = True
                    if not symbol_name:
                        inferred = _extract_symbol_from_body(raw_body)
                        if inferred:
                            symbol_name = inferred
                    break
            if had_body:
                references_compacted += 1
        else:
            continue

        if not symbol_name and not path_norm:
            continue

        key = (path_norm, symbol_name)
        bucket = grouped.get(key)
        if bucket is None:
            bucket = {
                "path": path_norm,
                "symbol": symbol_name,
                "exact_seen": set(),
                "ranges": [],
                "signature": None,
                "compacted_body": False,
            }
            grouped[key] = bucket

        exact_key = (line_range, signature)
        if exact_key in bucket["exact_seen"]:
            duplicates_removed += 1
            if had_body:
                bucket["compacted_body"] = True
            continue
        bucket["exact_seen"].add(exact_key)

        if line_range is not None:
            if line_range in bucket["ranges"]:
                duplicates_removed += 1
            else:
                bucket["ranges"].append(line_range)
        if signature and not bucket["signature"]:
            bucket["signature"] = signature
        if had_body:
            bucket["compacted_body"] = True

    consolidated: list[dict[str, Any]] = []
    for path_norm, symbol_name in sorted(grouped):
        bucket = grouped[(path_norm, symbol_name)]
        merged_ranges, merge_count = _merge_ranges(bucket["ranges"])
        references_compacted += merge_count
        entry: dict[str, Any] = {}
        if path_norm:
            entry["path"] = path_norm
        if symbol_name:
            entry["symbol"] = symbol_name
        if merged_ranges:
            entry["line_ranges"] = [[s, e] for s, e in merged_ranges]
            if len(merged_ranges) == 1:
                entry["line_range"] = [merged_ranges[0][0], merged_ranges[0][1]]
        if bucket["signature"]:
            entry["signature"] = bucket["signature"]
        if bucket["compacted_body"]:
            entry["body_compacted"] = True
        consolidated.append(entry)

    return consolidated, duplicates_removed, references_compacted


def _consolidate_knowledge_refs(
    knowledge_refs: Sequence[dict[str, Any] | str],
) -> tuple[list[dict[str, Any]], int, int]:
    """Merge repeated knowledge refs and replace full doc bodies with (entry_id, section) refs."""
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    duplicates_removed = 0
    references_compacted = 0

    for item in knowledge_refs:
        entry_id = ""
        section = ""
        version: str | None = None
        had_body = False

        if isinstance(item, str):
            text = redact_secrets(item).strip()
            if not text:
                continue
            if "#" in text:
                entry_id, section = (part.strip() for part in text.split("#", 1))
            else:
                entry_id = text
        elif isinstance(item, dict):
            cleaned = _sanitize_payload(item)
            if not isinstance(cleaned, dict):
                continue
            entry_id = str(
                cleaned.get("entry_id") or cleaned.get("id") or cleaned.get("doc_id") or ""
            ).strip()
            section = str(cleaned.get("section") or "").strip()
            ver_val = cleaned.get("version")
            if isinstance(ver_val, str) and ver_val.strip():
                version = ver_val.strip()
            for body_key in _BODY_KEYS:
                raw_body = cleaned.get(body_key)
                if isinstance(raw_body, str) and raw_body.strip():
                    had_body = True
                    break
            if had_body:
                references_compacted += 1
        else:
            continue

        if not entry_id:
            continue

        key = (entry_id, section)
        existing = grouped.get(key)
        if existing is None:
            grouped[key] = {
                "entry_id": entry_id,
                "section": section,
                "version": version,
                "doc_compacted": had_body,
            }
        else:
            duplicates_removed += 1
            if had_body:
                existing["doc_compacted"] = True
            if version and not existing["version"]:
                existing["version"] = version

    consolidated: list[dict[str, Any]] = []
    for entry_id, section in sorted(grouped):
        bucket = grouped[(entry_id, section)]
        entry: dict[str, Any] = {"entry_id": entry_id}
        if section:
            entry["section"] = section
        if bucket["version"]:
            entry["version"] = bucket["version"]
        if bucket["doc_compacted"]:
            entry["doc_compacted"] = True
        consolidated.append(entry)

    return consolidated, duplicates_removed, references_compacted


def _is_unresolved_conflict(conflict: dict[str, Any]) -> bool:
    if conflict.get("resolved") is True:
        return False
    status = str(conflict.get("status", "unresolved")).strip().lower()
    return status not in _RESOLVED_CONFLICT_STATUSES


def _format_item_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    return _canonical_json(value)


def _decode_item_value(item_id: str, entry: dict[str, Any], original: Any) -> Any:
    if entry.get("compacted", False):
        return entry["content"]
    return original


def compact_recovery_context(
    *,
    objective: str,
    constraints: list[str] | tuple[str, ...] = (),
    security_restrictions: list[str] | tuple[str, ...] = (),
    approval_boundaries: list[str] | tuple[str, ...] = (),
    active_task: dict[str, Any] | str | None = None,
    completed_work: list[str] | tuple[str, ...] = (),
    incomplete_work: list[str] | tuple[str, ...] = (),
    failed_tests: list[dict[str, Any] | str] | tuple[dict[str, Any] | str, ...] = (),
    test_evidence: dict[str, Any] | list[dict[str, Any]] | None = None,
    blockers: list[str] | tuple[str, ...] = (),
    decisions: list[dict[str, Any] | str] | tuple[dict[str, Any] | str, ...] = (),
    conflicts: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    snapshot_id: str | None = None,
    file_refs: list[dict[str, Any] | str] | tuple[dict[str, Any] | str, ...] = (),
    symbol_refs: list[dict[str, Any] | str] | tuple[dict[str, Any] | str, ...] = (),
    knowledge_refs: list[dict[str, Any] | str] | tuple[dict[str, Any] | str, ...] = (),
    handoff_notes: list[str] | tuple[str, ...] = (),
    next_action: str | None = None,
    budget_amount: int = 8192,
    budget_unit: str = "bytes",
    reserve_output: int = 0,
    safety_margin: int = 0,
    tokenizer_fn: Callable[[str], int] | None = None,
) -> dict[str, Any]:
    """Deterministically compact recovery context while preserving all mandatory fields.

    Delegates final budgeting strictly to ``integration.context_budget.allocate_budget``.
    Never performs LLM calls, network calls, or silent truncation of mandatory items.
    """
    raw_input_snapshot = _sanitize_payload(
        {
            "active_task": active_task,
            "approval_boundaries": list(approval_boundaries),
            "blockers": list(blockers),
            "completed_work": list(completed_work),
            "conflicts": list(conflicts),
            "constraints": list(constraints),
            "decisions": list(decisions),
            "failed_tests": list(failed_tests),
            "file_refs": list(file_refs),
            "handoff_notes": list(handoff_notes),
            "incomplete_work": list(incomplete_work),
            "knowledge_refs": list(knowledge_refs),
            "next_action": next_action,
            "objective": objective,
            "security_restrictions": list(security_restrictions),
            "snapshot_id": snapshot_id,
            "symbol_refs": list(symbol_refs),
            "test_evidence": test_evidence,
        }
    )
    input_bytes = utf8_bytes(_canonical_json(raw_input_snapshot))

    duplicates_removed = 0
    references_compacted = 0
    warnings: list[str] = []

    clean_objective = redact_secrets(objective).strip() if isinstance(objective, str) else ""
    clean_snapshot_id = redact_secrets(snapshot_id).strip() if isinstance(snapshot_id, str) and snapshot_id.strip() else None
    clean_next_action = redact_secrets(next_action).strip() if isinstance(next_action, str) and next_action.strip() else None

    clean_constraints, dup = _dedupe_strings(constraints)
    duplicates_removed += dup

    clean_security, dup = _dedupe_strings(security_restrictions)
    duplicates_removed += dup

    clean_approvals, dup = _dedupe_strings(approval_boundaries)
    duplicates_removed += dup

    clean_completed, dup = _dedupe_strings(completed_work)
    duplicates_removed += dup

    clean_incomplete, dup = _dedupe_strings(incomplete_work)
    duplicates_removed += dup

    clean_blockers, dup = _dedupe_strings(blockers)
    duplicates_removed += dup

    clean_handoff_notes, dup = _dedupe_strings(handoff_notes)
    duplicates_removed += dup

    clean_active_task: dict[str, Any] | str | None = None
    if isinstance(active_task, dict):
        comp_task, comp = _compact_embedded_dict(active_task)
        references_compacted += comp
        if comp_task:
            clean_active_task = comp_task
    elif isinstance(active_task, str) and active_task.strip():
        clean_active_task = redact_secrets(active_task).strip()

    clean_failed_tests_raw, dup, comp = _dedupe_structured(failed_tests)
    duplicates_removed += dup
    references_compacted += comp
    clean_failed_tests: list[Any] = []
    for item in clean_failed_tests_raw:
        if isinstance(item, dict) and ("status" in item or "passed" in item or "failed" in item or "errors" in item):
            chk = validate_test_evidence_strict(item)
            if not chk["valid"]:
                warnings.append(f"failed_tests validation warning: {chk['reason']}")
                item = {
                    **item,
                    "original_status": item.get("status"),
                    "status": "invalid",
                    "valid": False,
                    "validation_error": chk["reason"],
                }
        clean_failed_tests.append(item)

    clean_decisions, dup, comp = _dedupe_structured(decisions)
    duplicates_removed += dup
    references_compacted += comp

    unresolved_conflicts: list[dict[str, Any]] = []
    seen_conflicts: set[str] = set()
    for raw_conflict in conflicts:
        if not isinstance(raw_conflict, dict):
            continue
        cleaned_conflict, comp = _compact_embedded_dict(raw_conflict)
        references_compacted += comp
        if not cleaned_conflict or not _is_unresolved_conflict(cleaned_conflict):
            continue
        ckey = _canonical_json(cleaned_conflict)
        if ckey in seen_conflicts:
            duplicates_removed += 1
            continue
        seen_conflicts.add(ckey)
        unresolved_conflicts.append(cleaned_conflict)

    clean_test_evidence: dict[str, Any] | list[dict[str, Any]] | None = None
    if isinstance(test_evidence, dict):
        ev_sanitized, comp = _compact_embedded_dict(test_evidence)
        references_compacted += comp
        if ev_sanitized:
            chk = validate_test_evidence_strict(ev_sanitized)
            if not chk["valid"]:
                warnings.append(f"test_evidence validation warning: {chk['reason']}")
                ev_sanitized = {
                    **ev_sanitized,
                    "original_status": ev_sanitized.get("status"),
                    "status": "invalid",
                    "valid": False,
                    "validation_error": chk["reason"],
                }
            clean_test_evidence = ev_sanitized
    elif isinstance(test_evidence, list):
        ev_list: list[dict[str, Any]] = []
        seen_ev: set[str] = set()
        for raw_ev in test_evidence:
            if not isinstance(raw_ev, dict):
                continue
            ev_sanitized, comp = _compact_embedded_dict(raw_ev)
            references_compacted += comp
            if not ev_sanitized:
                continue
            chk = validate_test_evidence_strict(ev_sanitized)
            if not chk["valid"]:
                warnings.append(f"test_evidence validation warning: {chk['reason']}")
                ev_sanitized = {
                    **ev_sanitized,
                    "original_status": ev_sanitized.get("status"),
                    "status": "invalid",
                    "valid": False,
                    "validation_error": chk["reason"],
                }
            ev_key = _canonical_json(ev_sanitized)
            if ev_key in seen_ev:
                duplicates_removed += 1
                continue
            seen_ev.add(ev_key)
            ev_list.append(ev_sanitized)
        if ev_list:
            clean_test_evidence = ev_list

    clean_file_refs, dup, comp = _consolidate_file_refs(file_refs)
    duplicates_removed += dup
    references_compacted += comp

    clean_symbol_refs, dup, comp = _consolidate_symbol_refs(symbol_refs)
    duplicates_removed += dup
    references_compacted += comp

    clean_knowledge_refs, dup, comp = _consolidate_knowledge_refs(knowledge_refs)
    duplicates_removed += dup
    references_compacted += comp

    source_references: list[dict[str, Any]] = []
    for ref in clean_file_refs:
        source_references.append({"kind": "file", **ref})
    for ref in clean_symbol_refs:
        source_references.append({"kind": "symbol", **ref})
    for ref in clean_knowledge_refs:
        source_references.append({"kind": "knowledge", **ref})

    provenance_parts: list[str] = []
    if clean_snapshot_id:
        provenance_parts.append(f"snapshot:{clean_snapshot_id}")
    for ref in clean_file_refs:
        suffix = f":{ref['line_range'][0]}-{ref['line_range'][1]}" if "line_range" in ref else ""
        provenance_parts.append(f"file:{ref['path']}{suffix}")
    for ref in clean_symbol_refs:
        label = f"{ref['path']}::{ref['symbol']}" if ref.get("path") and ref.get("symbol") else ref.get("symbol") or ref.get("path", "")
        if label:
            provenance_parts.append(f"symbol:{label}")
    for ref in clean_knowledge_refs:
        suffix = f"#{ref['section']}" if ref.get("section") else ""
        provenance_parts.append(f"knowledge:{ref['entry_id']}{suffix}")
    if clean_test_evidence is not None:
        provenance_parts.append("evidence:test_evidence")
    provenance_entries = sorted(set(provenance_parts))

    # Build ContextItem list and metadata map for faithful reconstruction.
    items: list[ContextItem] = []
    item_meta: dict[str, tuple[str, str, Any]] = {}  # item_id -> (field_name, kind, value)
    snapshot_ref = clean_snapshot_id or "unspecified"

    def _add_item(
        item_id: str,
        *,
        field_name: str,
        kind: str,
        value: Any,
        priority: int,
        source_type: str,
        source_ref: str,
        required: bool,
        reason: str,
        line_range: tuple[int, int] | None = None,
    ) -> None:
        items.append(
            ContextItem(
                item_id=item_id,
                priority=priority,
                source_type=source_type,
                source_ref=source_ref,
                section_or_symbol=field_name,
                content=_format_item_content(value),
                required=required,
                freshness_status="current" if clean_snapshot_id else "unknown",
                selection_reason=reason,
                snapshot_id=clean_snapshot_id,
                line_range=line_range,
                trust=TRUST_LABEL,
            )
        )
        item_meta[item_id] = (field_name, kind, value)

    # All 12 mandatory fields (+ unresolved conflicts) -> required=True, priority=0.
    if clean_objective:
        _add_item(
            "mandatory:objective",
            field_name="objective",
            kind="scalar",
            value=clean_objective,
            priority=0,
            source_type="constraint",
            source_ref=f"snapshot:{snapshot_ref}#objective",
            required=True,
            reason="mandatory-objective",
        )
    for idx, val in enumerate(clean_constraints):
        _add_item(
            f"mandatory:constraints:{idx:04d}",
            field_name="constraints",
            kind="list",
            value=val,
            priority=0,
            source_type="constraint",
            source_ref=f"snapshot:{snapshot_ref}#constraints",
            required=True,
            reason="mandatory-constraint",
        )
    for idx, val in enumerate(clean_security):
        _add_item(
            f"mandatory:security:{idx:04d}",
            field_name="security",
            kind="list",
            value=val,
            priority=0,
            source_type="constraint",
            source_ref=f"snapshot:{snapshot_ref}#security",
            required=True,
            reason="mandatory-security-restriction",
        )
    for idx, val in enumerate(clean_approvals):
        _add_item(
            f"mandatory:approval_boundaries:{idx:04d}",
            field_name="approval_boundaries",
            kind="list",
            value=val,
            priority=0,
            source_type="constraint",
            source_ref=f"snapshot:{snapshot_ref}#approval_boundaries",
            required=True,
            reason="mandatory-approval-boundary",
        )
    if clean_active_task is not None:
        _add_item(
            "mandatory:active_task",
            field_name="active_task",
            kind="scalar",
            value=clean_active_task,
            priority=0,
            source_type="state",
            source_ref=f"snapshot:{snapshot_ref}#active_task",
            required=True,
            reason="mandatory-active-task",
        )
    for idx, val in enumerate(clean_incomplete):
        _add_item(
            f"mandatory:incomplete_work:{idx:04d}",
            field_name="incomplete_work",
            kind="list",
            value=val,
            priority=0,
            source_type="state",
            source_ref=f"snapshot:{snapshot_ref}#incomplete_work",
            required=True,
            reason="mandatory-incomplete-work",
        )
    for idx, val in enumerate(clean_failed_tests):
        _add_item(
            f"mandatory:failed_tests:{idx:04d}",
            field_name="failed_tests",
            kind="list",
            value=val,
            priority=0,
            source_type="test",
            source_ref=f"snapshot:{snapshot_ref}#failed_tests",
            required=True,
            reason="mandatory-failed-test",
        )
    for idx, val in enumerate(clean_blockers):
        _add_item(
            f"mandatory:blockers:{idx:04d}",
            field_name="blockers",
            kind="list",
            value=val,
            priority=0,
            source_type="state",
            source_ref=f"snapshot:{snapshot_ref}#blockers",
            required=True,
            reason="mandatory-blocker",
        )
    for idx, val in enumerate(clean_decisions):
        _add_item(
            f"mandatory:decisions:{idx:04d}",
            field_name="decisions",
            kind="list",
            value=val,
            priority=0,
            source_type="decision",
            source_ref=f"snapshot:{snapshot_ref}#decisions",
            required=True,
            reason="mandatory-decision",
        )
    if clean_snapshot_id is not None:
        _add_item(
            "mandatory:snapshot_id",
            field_name="snapshot_id",
            kind="scalar",
            value=clean_snapshot_id,
            priority=0,
            source_type="state",
            source_ref=f"snapshot:{snapshot_ref}#snapshot_id",
            required=True,
            reason="mandatory-snapshot-id",
        )
    if provenance_entries:
        _add_item(
            "mandatory:provenance",
            field_name="provenance",
            kind="scalar",
            value=provenance_entries,
            priority=0,
            source_type="state",
            source_ref=f"snapshot:{snapshot_ref}#provenance",
            required=True,
            reason="mandatory-provenance",
        )
    if clean_next_action is not None:
        _add_item(
            "mandatory:next_action",
            field_name="next_action",
            kind="scalar",
            value=clean_next_action,
            priority=0,
            source_type="workflow",
            source_ref=f"snapshot:{snapshot_ref}#next_action",
            required=True,
            reason="mandatory-next-action",
        )
    for idx, val in enumerate(unresolved_conflicts):
        _add_item(
            f"mandatory:conflicts:{idx:04d}",
            field_name="conflicts",
            kind="list",
            value=val,
            priority=0,
            source_type="state",
            source_ref=f"snapshot:{snapshot_ref}#conflicts",
            required=True,
            reason="mandatory-unresolved-conflict",
        )

    # Optional context items -> shed cleanly under tight budget.
    if clean_test_evidence is not None:
        _add_item(
            "optional:test_evidence",
            field_name="test_evidence",
            kind="scalar",
            value=clean_test_evidence,
            priority=2,
            source_type="test",
            source_ref=f"snapshot:{snapshot_ref}#test_evidence",
            required=False,
            reason="optional-test-evidence",
        )
    for idx, ref in enumerate(clean_file_refs):
        lr = tuple(ref["line_range"]) if "line_range" in ref else None
        _add_item(
            f"optional:file_refs:{idx:04d}",
            field_name="file_refs",
            kind="list",
            value=ref,
            priority=2,
            source_type="source",
            source_ref=ref["path"],
            required=False,
            reason="consolidated-file-reference",
            line_range=lr,
        )
    for idx, ref in enumerate(clean_symbol_refs):
        lr = tuple(ref["line_range"]) if "line_range" in ref else None
        _add_item(
            f"optional:symbol_refs:{idx:04d}",
            field_name="symbol_refs",
            kind="list",
            value=ref,
            priority=2,
            source_type="symbol",
            source_ref=ref.get("path") or ref.get("symbol") or "symbol",
            required=False,
            reason="consolidated-symbol-reference",
            line_range=lr,
        )
    for idx, ref in enumerate(clean_knowledge_refs):
        section_suffix = f"#{ref['section']}" if ref.get("section") else ""
        _add_item(
            f"optional:knowledge_refs:{idx:04d}",
            field_name="knowledge_refs",
            kind="list",
            value=ref,
            priority=3,
            source_type="knowledge",
            source_ref=f"{ref['entry_id']}{section_suffix}",
            required=False,
            reason="consolidated-knowledge-reference",
        )
    for idx, val in enumerate(clean_completed):
        _add_item(
            f"optional:completed_work:{idx:04d}",
            field_name="completed_work",
            kind="list",
            value=val,
            priority=3,
            source_type="state",
            source_ref=f"snapshot:{snapshot_ref}#completed_work",
            required=False,
            reason="optional-completed-work",
        )
    for idx, val in enumerate(clean_handoff_notes):
        _add_item(
            f"optional:handoff_notes:{idx:04d}",
            field_name="handoff_notes",
            kind="list",
            value=val,
            priority=4,
            source_type="handoff",
            source_ref=f"snapshot:{snapshot_ref}#handoff_notes",
            required=False,
            reason="optional-handoff-note",
        )

    allocation = allocate_budget(
        items,
        budget_amount=budget_amount,
        budget_unit=budget_unit,
        reserve_output=reserve_output,
        safety_margin=safety_margin,
        task_category="recovery-compaction",
        tokenizer_fn=tokenizer_fn,
    )

    duplicates_removed += int(allocation.get("deduplicated_count", 0))
    all_warnings = sorted(set(warnings + list(allocation.get("warnings", []))))

    selected_items = allocation["selected_items"]
    omitted_items = allocation["omitted_items"]

    compact_package: dict[str, Any] = {"trust": TRUST_LABEL}
    required_fields_present_set: set[str] = set()
    optional_retained_count = 0

    if allocation["status"] != "insufficient-budget":
        for entry in selected_items:
            item_id = entry["item_id"]
            field_name, kind, original = item_meta[item_id]
            decoded = _decode_item_value(item_id, entry, original)
            if kind == "list":
                compact_package.setdefault(field_name, []).append(decoded)
            else:
                compact_package[field_name] = decoded
            if field_name in MANDATORY_COMPACTION_FIELDS:
                required_fields_present_set.add(field_name)
            if not entry["required"]:
                optional_retained_count += 1

    required_fields_present = sorted(required_fields_present_set)
    missing_required_fields = [f for f in MANDATORY_COMPACTION_FIELDS if f not in required_fields_present_set]

    output_bytes = int(allocation["used_bytes"])
    compression_ratio = round(output_bytes / max(input_bytes, 1), 4)
    estimated_tokens = (
        int(allocation["estimated_tokens"])
        if allocation["status"] != "insufficient-budget"
        else approx_tokens_from_bytes(output_bytes)
    )

    result: dict[str, Any] = {
        "status": allocation["status"],
        "compact_package": compact_package,
        "required_retained": bool(allocation["required_retained"]),
        "required_fields_present": required_fields_present,
        "missing_required_fields": missing_required_fields,
        "optional_retained_count": optional_retained_count,
        "duplicates_removed": duplicates_removed,
        "references_compacted": references_compacted,
        "omitted_items": omitted_items,
        "unresolved_conflicts": unresolved_conflicts,
        "source_references": source_references,
        "input_bytes": input_bytes,
        "output_bytes": output_bytes,
        "required_bytes": int(allocation["required_bytes"]),
        "budget_unit": allocation["budget_unit"],
        "budget_amount": allocation["budget_amount"],
        "budget_bytes": int(allocation["budget_bytes"]),
        "effective_budget_bytes": int(allocation["effective_budget_bytes"]),
        "compression_ratio": compression_ratio,
        "estimated_tokens": estimated_tokens,
        "token_measurement": allocation["token_measurement"],
        "token_estimator": allocation["token_estimator"] or TOKEN_ESTIMATOR_LABEL,
        "recommendation": allocation["recommendation"],
        "warnings": all_warnings,
    }
    if "shortfall_bytes" in allocation:
        result["shortfall_bytes"] = int(allocation["shortfall_bytes"])
    if "effective_budget_tokens" in allocation:
        result["effective_budget_tokens"] = int(allocation["effective_budget_tokens"])
    if "used_tokens" in allocation:
        result["used_tokens"] = int(allocation["used_tokens"])
    if "required_tokens" in allocation:
        result["required_tokens"] = int(allocation["required_tokens"])
    return result


__all__ = ["compact_recovery_context"]
