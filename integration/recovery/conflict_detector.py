"""Explicit 11-category conflict detector and safe deterministic reconciler."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .contracts import (
    CONFLICT_CATEGORIES,
    IntegrationError,
    RecoveryError,
    normalize_rel_path,
)
from .security import redact_secrets, validate_test_evidence_strict

_VOLATILE_KEYS = frozenset({
    "timestamp",
    "created_at",
    "updated_at",
    "recorded_at",
    "modified_at",
    "ts",
    "checksum",
    "content_sha256",
})

_SAFE_RECONCILIATION_RULES = frozenset({
    "exact-duplicate",
    "explicit-supersession",
    "confirmed-rename",
    "identical-state",
})

_PROTECTED_CONSTRAINT_CATEGORIES = frozenset({
    "approved-constraint",
    "constraint",
    "constraints",
    "approval-requirement",
    "security-constraint",
})

_NEVER_AUTO_RECONCILE_NON_IDENTICAL = frozenset({
    "project-identity",
    "approval-state",
    "schema-version",
    "platform-capability",
    "test-evidence",
})

_SEVERITY_ORDER = ("error", "warning", "informational")


def _safe_norm_path(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return normalize_rel_path(raw.strip())
    except IntegrationError:
        return None


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _strip_volatile(obj: Any, *, drop_id: bool = False) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k in sorted(obj.keys(), key=str):
            ks = str(k)
            if ks.casefold() in _VOLATILE_KEYS:
                continue
            if drop_id and ks in {"record_id", "id"}:
                continue
            out[ks] = _strip_volatile(obj[k], drop_id=drop_id)
        return out
    if isinstance(obj, (list, tuple)):
        return [_strip_volatile(v, drop_id=drop_id) for v in obj]
    return obj


def _deterministic_conflict_id(category: str, key: str, items: list[dict[str, Any]]) -> str:
    payload = {
        "category": category,
        "key": key,
        "items": sorted(_canonical_json(_strip_volatile(i)) for i in items),
    }
    digest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    return f"cnf-{digest[:12]}"


def _extract_id(item: dict[str, Any], *keys: str) -> str | None:
    for k in keys:
        val = item.get(k)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_provenance(items: list[dict[str, Any]]) -> list[Any]:
    seen: set[str] = set()
    out: list[Any] = []
    for item in items:
        prov = item.get("provenance") or item.get("source")
        if prov is None:
            continue
        norm = _strip_volatile(prov)
        sig = _canonical_json(norm)
        if sig not in seen:
            seen.add(sig)
            out.append(norm)
    out.sort(key=_canonical_json)
    return out


def _extract_snapshots(items: list[dict[str, Any]]) -> list[str]:
    snaps: set[str] = set()
    for item in items:
        for key in ("source_snapshot_id", "snapshot_id"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                snaps.add(val.strip())
    return sorted(snaps)


def _redact_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return redact_secrets(obj)
    if isinstance(obj, dict):
        return {str(k): _redact_obj(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_redact_obj(v) for v in obj]
    return obj


def _make_conflict(
    *,
    category: str,
    group_key: str,
    affected_records: list[dict[str, Any]],
    severity: str,
    evidence: dict[str, Any],
    resolution_status: str,
    auto_reconcilable: bool,
    suggested_next_action: str,
    reconciliation_rule: str | None = None,
    canonical_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if category not in CONFLICT_CATEGORIES:
        raise RecoveryError(f"invalid conflict category: {category!r}")
    if severity not in _SEVERITY_ORDER:
        raise RecoveryError(f"invalid severity: {severity!r}")
    preserved = sorted((_redact_obj(r) for r in affected_records), key=_canonical_json)
    conflict_id = _deterministic_conflict_id(category, group_key, preserved)
    return {
        "conflict_id": conflict_id,
        "category": category,
        "affected_records": preserved,
        "provenance": _extract_provenance(preserved),
        "snapshots": _extract_snapshots(preserved),
        "severity": severity,
        "evidence": _redact_obj(evidence),
        "resolution_status": resolution_status,
        "auto_reconcilable": auto_reconcilable,
        "reconciliation_rule": reconciliation_rule,
        "canonical_record": _redact_obj(canonical_record) if canonical_record is not None else None,
        "suggested_next_action": redact_secrets(suggested_next_action),
    }


def _all_exact_duplicates(items: list[dict[str, Any]], *, drop_id: bool = False) -> bool:
    if len(items) < 2:
        return False
    first = _canonical_json(_strip_volatile(items[0], drop_id=drop_id))
    return all(_canonical_json(_strip_volatile(i, drop_id=drop_id)) == first for i in items[1:])


def _resolve_supersession_chain(
    items: list[dict[str, Any]],
    id_keys: tuple[str, ...] = ("record_id", "decision_id", "task_id", "id"),
) -> tuple[dict[str, Any] | None, str]:
    """Check if items form a single explicit acyclic `superseded_by` chain.

    Returns (canonical_head_record, status) where status is one of:
    - "resolved": single terminal head reached by every superseded record
    - "cycle": supersession cycle detected
    - "none": no complete explicit supersession chain
    """
    by_id: dict[str, dict[str, Any]] = {}
    for item in items:
        item_id = _extract_id(item, *id_keys)
        if item_id:
            if item_id in by_id:
                return None, "none"
            by_id[item_id] = item
    if len(by_id) != len(items) or len(items) < 2:
        return None, "none"

    has_any_link = False
    terminals: set[str] = set()
    for item_id, item in by_id.items():
        curr_id = item_id
        seen = {curr_id}
        while True:
            curr = by_id[curr_id]
            target = curr.get("superseded_by")
            if not isinstance(target, str) or not target.strip():
                terminals.add(curr_id)
                break
            target = target.strip()
            has_any_link = True
            if target in seen:
                return None, "cycle"
            if target not in by_id:
                return None, "none"
            seen.add(target)
            curr_id = target

    if has_any_link and len(terminals) == 1:
        head_id = next(iter(terminals))
        return by_id[head_id], "resolved"
    return None, "none"


def _follow_rename(path: str, renamed_map: dict[str, str]) -> tuple[str | None, bool, bool]:
    curr = path
    seen = {curr}
    renamed = False
    while curr in renamed_map:
        nxt = renamed_map[curr]
        if nxt in seen:
            return None, True, True
        seen.add(nxt)
        curr = nxt
        renamed = True
    return curr, renamed, False


def _detect_task_state_conflicts(task_states: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in task_states:
        if not isinstance(item, dict):
            continue
        key = _extract_id(item, "task_id", "id")
        if key:
            groups.setdefault(key, []).append(item)

    conflicts: list[dict[str, Any]] = []
    for task_id in sorted(groups):
        items = groups[task_id]
        if len(items) < 2:
            continue
        if _all_exact_duplicates(items):
            conflicts.append(_make_conflict(
                category="task-state",
                group_key=task_id,
                affected_records=items,
                severity="informational",
                evidence={"task_id": task_id, "reason": "exact duplicate task state records"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="exact-duplicate",
                canonical_record=items[0],
                suggested_next_action="Deduplicate identical task-state entries.",
            ))
            continue
        states = sorted({str(i.get("state") or i.get("status") or "").strip().lower() for i in items})
        if len(states) == 1 and states[0]:
            conflicts.append(_make_conflict(
                category="task-state",
                group_key=task_id,
                affected_records=items,
                severity="informational",
                evidence={"task_id": task_id, "states": states, "reason": "identical task state across records"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="identical-state",
                canonical_record=items[0],
                suggested_next_action="Keep single canonical record for identical task state.",
            ))
            continue
        head, sup_status = _resolve_supersession_chain(items, id_keys=("record_id", "id"))
        if sup_status == "resolved" and head is not None:
            conflicts.append(_make_conflict(
                category="task-state",
                group_key=task_id,
                affected_records=items,
                severity="informational",
                evidence={"task_id": task_id, "states": states, "reason": "explicit superseded_by chain"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="explicit-supersession",
                canonical_record=head,
                suggested_next_action="Retain terminal superseding task-state record.",
            ))
        else:
            reason = "supersession cycle in task-state records" if sup_status == "cycle" else "conflicting task states without explicit supersession"
            conflicts.append(_make_conflict(
                category="task-state",
                group_key=task_id,
                affected_records=items,
                severity="error",
                evidence={"task_id": task_id, "states": states, "reason": reason},
                resolution_status="unresolved",
                auto_reconcilable=False,
                suggested_next_action="Manually verify actual task state; do not assume newest timestamp wins.",
            ))
    return conflicts


def _detect_decision_conflicts(decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in decisions:
        if not isinstance(item, dict):
            continue
        key = _extract_id(item, "topic", "key", "decision_id", "id")
        if key:
            groups.setdefault(key, []).append(item)

    conflicts: list[dict[str, Any]] = []
    for topic in sorted(groups):
        items = groups[topic]
        if len(items) < 2:
            continue
        if _all_exact_duplicates(items):
            conflicts.append(_make_conflict(
                category="decision",
                group_key=topic,
                affected_records=items,
                severity="informational",
                evidence={"topic": topic, "reason": "exact duplicate decision records"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="exact-duplicate",
                canonical_record=items[0],
                suggested_next_action="Deduplicate identical decision records.",
            ))
            continue
        choices = sorted({
            _canonical_json({
                "choice": i.get("choice") or i.get("decision") or i.get("value") or i.get("content"),
                "status": i.get("status"),
            })
            for i in items
        })
        if len(choices) == 1:
            conflicts.append(_make_conflict(
                category="decision",
                group_key=topic,
                affected_records=items,
                severity="informational",
                evidence={"topic": topic, "reason": "identical decision outcome across records"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="identical-state",
                canonical_record=items[0],
                suggested_next_action="Consolidate duplicate matching decision records.",
            ))
            continue
        head, sup_status = _resolve_supersession_chain(items, id_keys=("record_id", "decision_id", "id"))
        if sup_status == "resolved" and head is not None:
            conflicts.append(_make_conflict(
                category="decision",
                group_key=topic,
                affected_records=items,
                severity="informational",
                evidence={"topic": topic, "reason": "explicit superseded_by decision chain"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="explicit-supersession",
                canonical_record=head,
                suggested_next_action="Adopt terminal decision referenced by superseded_by chain.",
            ))
        else:
            reason = "supersession cycle in decision records" if sup_status == "cycle" else "conflicting architectural/technical decisions"
            conflicts.append(_make_conflict(
                category="decision",
                group_key=topic,
                affected_records=items,
                severity="error",
                evidence={
                    "topic": topic,
                    "distinct_choices": len(choices),
                    "reason": reason,
                },
                resolution_status="unresolved",
                auto_reconcilable=False,
                suggested_next_action="Request explicit human review to select or supersede conflicting decision.",
            ))
    return conflicts


def _detect_source_ref_conflicts(
    source_refs: list[dict[str, Any]],
    renamed_map: dict[str, str] | None,
) -> list[dict[str, Any]]:
    norm_renames: dict[str, str] = {}
    if isinstance(renamed_map, dict):
        for old_raw, new_raw in renamed_map.items():
            old_p = _safe_norm_path(old_raw)
            new_p = _safe_norm_path(new_raw)
            if old_p and new_p and old_p != new_p:
                norm_renames[old_p] = new_p

    groups: dict[tuple[str, str], list[tuple[dict[str, Any], str, bool]]] = {}
    conflicts: list[dict[str, Any]] = []

    for ref in source_refs:
        if not isinstance(ref, dict):
            continue
        orig_path = _safe_norm_path(ref.get("path"))
        if orig_path is None:
            continue
        canon_path, was_renamed, has_cycle = _follow_rename(orig_path, norm_renames)
        if has_cycle or canon_path is None:
            conflicts.append(_make_conflict(
                category="source-ref",
                group_key=f"rename-cycle:{orig_path}",
                affected_records=[ref],
                severity="error",
                evidence={"path": orig_path, "reason": "rename cycle in renamed_map"},
                resolution_status="unresolved",
                auto_reconcilable=False,
                suggested_next_action="Fix cyclic renamed_map entries before reconciling source references.",
            ))
            continue
        symbol = str(ref.get("symbol") or "").strip()
        groups.setdefault((canon_path, symbol), []).append((ref, orig_path, was_renamed))

    for (canon_path, symbol), entries in sorted(groups.items()):
        if len(entries) < 2:
            continue
        items = [e[0] for e in entries]
        orig_paths = sorted({e[1] for e in entries})
        has_rename = any(e[2] for e in entries)
        ranges = sorted({(i.get("start_line"), i.get("end_line")) for i in items})
        fps = sorted({str(i.get("fingerprint") or i.get("sha256")) for i in items if i.get("fingerprint") or i.get("sha256")})
        deleted_flags = {bool(i.get("deleted") or i.get("missing")) for i in items}

        group_key = f"{canon_path}#{symbol}" if symbol else canon_path

        if len(deleted_flags) > 1:
            conflicts.append(_make_conflict(
                category="source-ref",
                group_key=group_key,
                affected_records=items,
                severity="error",
                evidence={"path": canon_path, "symbol": symbol or None, "reason": "source ref marked both existing and deleted/missing"},
                resolution_status="unresolved",
                auto_reconcilable=False,
                suggested_next_action="Verify whether the source file/symbol exists in the current workspace.",
            ))
        elif len(fps) > 1:
            conflicts.append(_make_conflict(
                category="source-ref",
                group_key=group_key,
                affected_records=items,
                severity="warning",
                evidence={"path": canon_path, "symbol": symbol or None, "fingerprints": fps, "reason": "conflicting file fingerprints"},
                resolution_status="unresolved",
                auto_reconcilable=False,
                suggested_next_action="Re-read current file content and refresh source fingerprints.",
            ))
        elif has_rename and len(orig_paths) > 1 and len(ranges) == 1:
            canonical = dict(items[0])
            canonical["path"] = canon_path
            conflicts.append(_make_conflict(
                category="source-ref",
                group_key=group_key,
                affected_records=items,
                severity="informational",
                evidence={
                    "canonical_path": canon_path,
                    "original_paths": orig_paths,
                    "symbol": symbol or None,
                    "reason": "confirmed rename mapping aligns source references",
                },
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="confirmed-rename",
                canonical_record=canonical,
                suggested_next_action=f"Update legacy source reference(s) to canonical renamed path {canon_path}.",
            ))
        elif len(ranges) > 1:
            conflicts.append(_make_conflict(
                category="source-ref",
                group_key=group_key,
                affected_records=items,
                severity="warning",
                evidence={
                    "path": canon_path,
                    "symbol": symbol or None,
                    "ranges": [list(r) for r in ranges],
                    "reason": "conflicting line ranges for same source target",
                },
                resolution_status="unresolved",
                auto_reconcilable=False,
                suggested_next_action="Re-verify symbol line range against the current symbol map.",
            ))
        elif _all_exact_duplicates(items):
            conflicts.append(_make_conflict(
                category="source-ref",
                group_key=group_key,
                affected_records=items,
                severity="informational",
                evidence={"path": canon_path, "symbol": symbol or None, "reason": "exact duplicate source references"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="exact-duplicate",
                canonical_record=items[0],
                suggested_next_action="Deduplicate identical source reference entries.",
            ))
        elif has_rename and len(orig_paths) > 1:
            canonical = dict(items[0])
            canonical["path"] = canon_path
            conflicts.append(_make_conflict(
                category="source-ref",
                group_key=group_key,
                affected_records=items,
                severity="informational",
                evidence={"canonical_path": canon_path, "original_paths": orig_paths, "reason": "confirmed rename mapping"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="confirmed-rename",
                canonical_record=canonical,
                suggested_next_action=f"Update legacy reference to renamed path {canon_path}.",
            ))
    return conflicts


def _detect_workflow_stage_conflicts(workflow_stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in workflow_stages:
        if not isinstance(item, dict):
            continue
        key = _extract_id(item, "workflow_id", "task_id", "session_id") or "__default__"
        groups.setdefault(key, []).append(item)

    conflicts: list[dict[str, Any]] = []
    for key in sorted(groups):
        items = groups[key]
        if len(items) < 2:
            continue
        stages = sorted({str(i.get("stage") or i.get("workflow_stage") or "").strip().lower() for i in items})
        if _all_exact_duplicates(items):
            conflicts.append(_make_conflict(
                category="workflow-stage",
                group_key=key,
                affected_records=items,
                severity="informational",
                evidence={"workflow_key": key, "stages": stages, "reason": "exact duplicate workflow stage entries"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="exact-duplicate",
                canonical_record=items[0],
                suggested_next_action="Deduplicate identical workflow-stage records.",
            ))
        elif len(stages) == 1 and stages[0]:
            conflicts.append(_make_conflict(
                category="workflow-stage",
                group_key=key,
                affected_records=items,
                severity="informational",
                evidence={"workflow_key": key, "stages": stages, "reason": "identical workflow stage across records"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="identical-state",
                canonical_record=items[0],
                suggested_next_action="Consolidate matching workflow-stage records.",
            ))
        else:
            head, sup_status = _resolve_supersession_chain(items, id_keys=("record_id", "id"))
            if sup_status == "resolved" and head is not None:
                conflicts.append(_make_conflict(
                    category="workflow-stage",
                    group_key=key,
                    affected_records=items,
                    severity="informational",
                    evidence={"workflow_key": key, "stages": stages, "reason": "explicit superseded_by workflow stage"},
                    resolution_status="auto-reconciled",
                    auto_reconcilable=True,
                    reconciliation_rule="explicit-supersession",
                    canonical_record=head,
                    suggested_next_action="Follow terminal superseding workflow-stage record.",
                ))
            else:
                conflicts.append(_make_conflict(
                    category="workflow-stage",
                    group_key=key,
                    affected_records=items,
                    severity="warning",
                    evidence={"workflow_key": key, "stages": stages, "reason": "conflicting workflow stages"},
                    resolution_status="unresolved",
                    auto_reconcilable=False,
                    suggested_next_action="Confirm current workflow stage before resuming execution.",
                ))
    return conflicts


def _detect_test_evidence_conflicts(test_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    conflicts: list[dict[str, Any]] = []
    groups: dict[str, list[dict[str, Any]]] = {}

    for idx, item in enumerate(test_results):
        if not isinstance(item, dict):
            continue
        check = validate_test_evidence_strict(item)
        suite_key = _extract_id(item, "suite", "test_id", "target", "name", "command") or f"__default__"
        if not check["valid"]:
            conflicts.append(_make_conflict(
                category="test-evidence",
                group_key=f"invalid:{suite_key}:{idx}",
                affected_records=[item],
                severity="error",
                evidence={"suite": suite_key, "reason": check["reason"], "validation_status": check["status"]},
                resolution_status="unresolved",
                auto_reconcilable=False,
                suggested_next_action="Reject contradictory test evidence and re-run verification suite.",
            ))
        groups.setdefault(suite_key, []).append(item)

    for suite_key in sorted(groups):
        items = groups[suite_key]
        if len(items) < 2:
            continue
        outcomes = sorted({
            _canonical_json({
                "status": str(i.get("status", "unknown")).strip().lower(),
                "passed": i.get("passed"),
                "failed": i.get("failed"),
                "errors": i.get("errors"),
                "skipped": i.get("skipped"),
                "snapshot_id": i.get("snapshot_id") or i.get("source_snapshot_id"),
            })
            for i in items
        })
        invalid_any = any(not validate_test_evidence_strict(i)["valid"] for i in items)
        if not invalid_any and _all_exact_duplicates(items):
            conflicts.append(_make_conflict(
                category="test-evidence",
                group_key=suite_key,
                affected_records=items,
                severity="informational",
                evidence={"suite": suite_key, "reason": "exact duplicate test evidence"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="exact-duplicate",
                canonical_record=items[0],
                suggested_next_action="Deduplicate identical test-evidence entries.",
            ))
        elif not invalid_any and len(outcomes) == 1:
            conflicts.append(_make_conflict(
                category="test-evidence",
                group_key=suite_key,
                affected_records=items,
                severity="informational",
                evidence={"suite": suite_key, "reason": "identical test outcomes across records"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="identical-state",
                canonical_record=items[0],
                suggested_next_action="Consolidate matching test-evidence records.",
            ))
        else:
            statuses = sorted({str(i.get("status", "unknown")).strip().lower() for i in items})
            conflicts.append(_make_conflict(
                category="test-evidence",
                group_key=suite_key,
                affected_records=items,
                severity="error",
                evidence={"suite": suite_key, "statuses": statuses, "reason": "contradictory test outcomes"},
                resolution_status="unresolved",
                auto_reconcilable=False,
                suggested_next_action="Preserve all test outcomes and re-run tests; never auto-pick newest timestamp.",
            ))
    return conflicts


def _detect_approval_state_conflicts(approvals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in approvals:
        if not isinstance(item, dict):
            continue
        scope = str(item.get("scope") or item.get("action") or item.get("flag") or item.get("name") or "").strip()
        target = str(item.get("approval_id") or item.get("target") or item.get("id") or "").strip()
        key = f"{scope}:{target}" if (scope or target) else "__default__"
        groups.setdefault(key, []).append(item)

    conflicts: list[dict[str, Any]] = []
    for key in sorted(groups):
        items = groups[key]
        if len(items) < 2:
            continue
        states = sorted({
            _canonical_json({
                "approved": i.get("approved"),
                "allowed": i.get("allowed"),
                "status": str(i.get("status")).strip().lower() if i.get("status") is not None else None,
                "decision": str(i.get("decision")).strip().lower() if i.get("decision") is not None else None,
            })
            for i in items
        })
        if _all_exact_duplicates(items):
            conflicts.append(_make_conflict(
                category="approval-state",
                group_key=key,
                affected_records=items,
                severity="informational",
                evidence={"approval_key": key, "reason": "exact duplicate approval records"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="exact-duplicate",
                canonical_record=items[0],
                suggested_next_action="Deduplicate identical approval records.",
            ))
        elif len(states) == 1:
            conflicts.append(_make_conflict(
                category="approval-state",
                group_key=key,
                affected_records=items,
                severity="informational",
                evidence={"approval_key": key, "reason": "identical approval state across records"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="identical-state",
                canonical_record=items[0],
                suggested_next_action="Consolidate matching approval records.",
            ))
        else:
            conflicts.append(_make_conflict(
                category="approval-state",
                group_key=key,
                affected_records=items,
                severity="error",
                evidence={"approval_key": key, "distinct_states": len(states), "reason": "conflicting approval states"},
                resolution_status="unresolved",
                auto_reconcilable=False,
                suggested_next_action="Fail closed and require explicit human approval confirmation.",
            ))
    return conflicts


def _detect_project_identity_conflicts(
    project_ids: list[str],
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ids: set[str] = set()
    affected: list[dict[str, Any]] = []
    for pid in project_ids:
        if isinstance(pid, str) and pid.strip():
            clean = pid.strip()
            ids.add(clean)
            affected.append({"source": "project_ids", "project_id": clean})
    for rec in records:
        if not isinstance(rec, dict):
            continue
        pid = rec.get("project_id")
        if isinstance(pid, str) and pid.strip():
            clean = pid.strip()
            ids.add(clean)
            affected.append({
                "source": "record",
                "record_id": _extract_id(rec, "record_id", "id"),
                "project_id": clean,
            })

    if len(ids) > 1:
        sorted_ids = sorted(ids)
        return [_make_conflict(
            category="project-identity",
            group_key="|".join(sorted_ids),
            affected_records=affected,
            severity="error",
            evidence={"project_ids": sorted_ids, "reason": "mismatched project identities detected"},
            resolution_status="unresolved",
            auto_reconcilable=False,
            suggested_next_action="Stop recovery and isolate records by project_id; never merge cross-project state.",
        )]
    return []


def _detect_schema_version_conflicts(schema_versions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in schema_versions:
        if not isinstance(item, dict):
            continue
        component = str(item.get("component") or item.get("schema") or "__default__").strip()
        groups.setdefault(component, []).append(item)

    conflicts: list[dict[str, Any]] = []
    for component in sorted(groups):
        items = groups[component]
        if len(items) < 2:
            continue
        versions = sorted({str(i.get("version") if "version" in i else i.get("schema_version")) for i in items})
        if _all_exact_duplicates(items):
            conflicts.append(_make_conflict(
                category="schema-version",
                group_key=component,
                affected_records=items,
                severity="informational",
                evidence={"component": component, "versions": versions, "reason": "exact duplicate schema version records"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="exact-duplicate",
                canonical_record=items[0],
                suggested_next_action="Deduplicate identical schema-version records.",
            ))
        elif len(versions) == 1:
            conflicts.append(_make_conflict(
                category="schema-version",
                group_key=component,
                affected_records=items,
                severity="informational",
                evidence={"component": component, "versions": versions, "reason": "identical schema version across sources"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="identical-state",
                canonical_record=items[0],
                suggested_next_action="Consolidate matching schema-version records.",
            ))
        else:
            conflicts.append(_make_conflict(
                category="schema-version",
                group_key=component,
                affected_records=items,
                severity="error",
                evidence={"component": component, "versions": versions, "reason": "conflicting schema versions"},
                resolution_status="unresolved",
                auto_reconcilable=False,
                suggested_next_action="Verify schema compatibility or run an approved migration before proceeding.",
            ))
    return conflicts


def _detect_memory_record_conflicts(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    conflicts: list[dict[str, Any]] = []
    seen_conflict_keys: set[str] = set()

    # 1. Exact duplicate semantic payloads (including differing record_id or timestamps).
    by_payload: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        sig = _canonical_json(_strip_volatile(rec, drop_id=True))
        by_payload.setdefault(sig, []).append(rec)

    for sig in sorted(by_payload):
        items = by_payload[sig]
        if len(items) < 2:
            continue
        key = f"dup:{hashlib.sha256(sig.encode('utf-8')).hexdigest()[:10]}"
        seen_conflict_keys.add(key)
        conflicts.append(_make_conflict(
            category="memory-record",
            group_key=key,
            affected_records=items,
            severity="informational",
            evidence={"reason": "exact duplicate memory records", "duplicate_count": len(items)},
            resolution_status="auto-reconciled",
            auto_reconcilable=True,
            reconciliation_rule="exact-duplicate",
            canonical_record=items[0],
            suggested_next_action="Retain one canonical copy of the duplicate memory record.",
        ))

    # 2. Group by record_id and by (category, logical key) for contradictions/supersession.
    by_id: dict[str, list[dict[str, Any]]] = {}
    by_logical: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        rec_id = _extract_id(rec, "record_id", "id")
        if rec_id:
            by_id.setdefault(rec_id, []).append(rec)
        cat = str(rec.get("category") or "").strip().lower()
        logical_key = _extract_id(rec, "key", "topic", "subject")
        if cat and logical_key:
            by_logical.setdefault(f"{cat}:{logical_key}", []).append(rec)

    for rec_id in sorted(by_id):
        items = by_id[rec_id]
        if len(items) < 2:
            continue
        if _all_exact_duplicates(items):
            continue
        conflicts.append(_make_conflict(
            category="memory-record",
            group_key=f"id:{rec_id}",
            affected_records=items,
            severity="error",
            evidence={"record_id": rec_id, "reason": "conflicting memory records share the same record_id"},
            resolution_status="unresolved",
            auto_reconcilable=False,
            suggested_next_action="Inspect divergent records sharing record_id; do not overwrite silently.",
        ))

    for lkey in sorted(by_logical):
        items = by_logical[lkey]
        if len(items) < 2:
            continue
        if _all_exact_duplicates(items, drop_id=True):
            continue
        # Only inspect if they disagree on content/value/state.
        bodies = sorted({
            _canonical_json({
                "content": i.get("content"),
                "value": i.get("value"),
                "state": i.get("state") or i.get("status"),
            })
            for i in items
        })
        if len(bodies) < 2:
            continue
        cat = lkey.split(":", 1)[0]
        is_constraint = cat in _PROTECTED_CONSTRAINT_CATEGORIES
        head, sup_status = _resolve_supersession_chain(items, id_keys=("record_id", "id"))
        if not is_constraint and sup_status == "resolved" and head is not None:
            conflicts.append(_make_conflict(
                category="memory-record",
                group_key=f"logical:{lkey}",
                affected_records=items,
                severity="informational",
                evidence={"logical_key": lkey, "reason": "explicit superseded_by memory chain"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="explicit-supersession",
                canonical_record=head,
                suggested_next_action="Retain terminal record in explicit superseded_by chain.",
            ))
        else:
            reason = (
                "conflicting user/approved constraints" if is_constraint else (
                    "supersession cycle in memory records" if sup_status == "cycle" else "conflicting memory record values"
                )
            )
            conflicts.append(_make_conflict(
                category="memory-record",
                group_key=f"logical:{lkey}",
                affected_records=items,
                severity="error",
                evidence={"logical_key": lkey, "category": cat, "reason": reason},
                resolution_status="unresolved",
                auto_reconcilable=False,
                suggested_next_action="Preserve both records and request explicit user review.",
            ))

    # 3. Also detect standalone explicit supersession chains linked only via superseded_by.
    id_map: dict[str, dict[str, Any]] = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        rid = _extract_id(rec, "record_id", "id")
        if rid and rid not in id_map:
            id_map[rid] = rec
    visited_chain_ids: set[str] = set()
    for rid in sorted(id_map):
        if rid in visited_chain_ids:
            continue
        rec = id_map[rid]
        sup = rec.get("superseded_by")
        if not isinstance(sup, str) or not sup.strip() or sup.strip() not in id_map:
            continue
        cat = str(rec.get("category") or "").strip().lower()
        chain_items: list[dict[str, Any]] = []
        curr = rid
        seen_local: set[str] = set()
        while curr in id_map and curr not in seen_local:
            seen_local.add(curr)
            chain_items.append(id_map[curr])
            nxt = id_map[curr].get("superseded_by")
            if isinstance(nxt, str) and nxt.strip() in id_map:
                curr = nxt.strip()
            else:
                break
        visited_chain_ids.update(seen_local)
        if len(chain_items) < 2:
            continue
        lkey = f"{cat}:{_extract_id(rec, 'key', 'topic', 'subject')}" if (cat and _extract_id(rec, "key", "topic", "subject")) else None
        if lkey and any(c["evidence"].get("logical_key") == lkey for c in conflicts):
            continue
        head, sup_status = _resolve_supersession_chain(chain_items, id_keys=("record_id", "id"))
        if sup_status == "resolved" and head is not None and cat not in _PROTECTED_CONSTRAINT_CATEGORIES:
            conflicts.append(_make_conflict(
                category="memory-record",
                group_key=f"superseded:{rid}",
                affected_records=chain_items,
                severity="informational",
                evidence={"reason": "explicit superseded_by chain", "terminal_id": _extract_id(head, "record_id", "id")},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="explicit-supersession",
                canonical_record=head,
                suggested_next_action="Use terminal superseding memory record.",
            ))
        elif sup_status == "cycle":
            conflicts.append(_make_conflict(
                category="memory-record",
                group_key=f"cycle:{rid}",
                affected_records=chain_items,
                severity="error",
                evidence={"reason": "supersession cycle in memory records"},
                resolution_status="unresolved",
                auto_reconcilable=False,
                suggested_next_action="Break supersession cycle manually before reconciling records.",
            ))

    return conflicts


def _detect_platform_capability_conflicts(platform_capabilities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in platform_capabilities:
        if not isinstance(item, dict):
            continue
        key = _extract_id(item, "capability", "name", "tool", "id")
        if key:
            groups.setdefault(key, []).append(item)

    conflicts: list[dict[str, Any]] = []
    for cap in sorted(groups):
        items = groups[cap]
        if len(items) < 2:
            continue
        states = sorted({
            _canonical_json({
                "available": i.get("available"),
                "supported": i.get("supported"),
                "status": str(i.get("status")).strip().lower() if i.get("status") is not None else None,
                "mode": str(i.get("mode")).strip().lower() if i.get("mode") is not None else None,
            })
            for i in items
        })
        if _all_exact_duplicates(items):
            conflicts.append(_make_conflict(
                category="platform-capability",
                group_key=cap,
                affected_records=items,
                severity="informational",
                evidence={"capability": cap, "reason": "exact duplicate platform capability entries"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="exact-duplicate",
                canonical_record=items[0],
                suggested_next_action="Deduplicate identical platform-capability entries.",
            ))
        elif len(states) == 1:
            conflicts.append(_make_conflict(
                category="platform-capability",
                group_key=cap,
                affected_records=items,
                severity="informational",
                evidence={"capability": cap, "reason": "identical platform capability status"},
                resolution_status="auto-reconciled",
                auto_reconcilable=True,
                reconciliation_rule="identical-state",
                canonical_record=items[0],
                suggested_next_action="Consolidate matching platform-capability records.",
            ))
        else:
            conflicts.append(_make_conflict(
                category="platform-capability",
                group_key=cap,
                affected_records=items,
                severity="warning",
                evidence={"capability": cap, "distinct_states": len(states), "reason": "conflicting platform capability declarations"},
                resolution_status="unresolved",
                auto_reconcilable=False,
                suggested_next_action="Re-probe runtime capabilities before invoking optional platform features.",
            ))
    return conflicts


def _detect_stale_vs_current_conflicts(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        freshness = str(rec.get("freshness_state") or rec.get("freshness") or rec.get("state") or "").strip().lower()
        if freshness not in {"current", "stale", "partially-stale"}:
            continue
        cat = str(rec.get("category") or "").strip().lower()
        logical_key = _extract_id(rec, "key", "topic", "subject")
        if logical_key:
            gkey = f"{cat}:{logical_key}" if cat else logical_key
        else:
            gkey = _extract_id(rec, "record_id", "id") or ""
        if gkey:
            groups.setdefault(gkey, []).append(rec)

    conflicts: list[dict[str, Any]] = []
    for gkey in sorted(groups):
        items = groups[gkey]
        states = {
            str(i.get("freshness_state") or i.get("freshness") or i.get("state") or "").strip().lower()
            for i in items
        }
        if "current" not in states or not (states & {"stale", "partially-stale"}):
            continue
        head, sup_status = _resolve_supersession_chain(items, id_keys=("record_id", "id"))
        if sup_status == "resolved" and head is not None:
            head_state = str(head.get("freshness_state") or head.get("freshness") or head.get("state") or "").strip().lower()
            if head_state == "current":
                conflicts.append(_make_conflict(
                    category="stale-vs-current",
                    group_key=gkey,
                    affected_records=items,
                    severity="informational",
                    evidence={"logical_key": gkey, "states": sorted(states), "reason": "stale record explicitly superseded by current record"},
                    resolution_status="auto-reconciled",
                    auto_reconcilable=True,
                    reconciliation_rule="explicit-supersession",
                    canonical_record=head,
                    suggested_next_action="Use current terminal record from superseded_by chain.",
                ))
                continue
        conflicts.append(_make_conflict(
            category="stale-vs-current",
            group_key=gkey,
            affected_records=items,
            severity="warning",
            evidence={"logical_key": gkey, "states": sorted(states), "reason": "stale and current records compete without explicit supersession"},
            resolution_status="unresolved",
            auto_reconcilable=False,
            suggested_next_action="Verify current source and explicitly supersede or retire the stale record.",
        ))
    return conflicts


def detect_conflicts(
    *,
    records: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    task_states: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    decisions: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    approvals: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    test_results: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    source_refs: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    workflow_stages: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    project_ids: list[str] | tuple[str, ...] = (),
    schema_versions: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    platform_capabilities: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    renamed_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Detect conflicts across all 11 CONFLICT_CATEGORIES without assuming newest timestamp wins."""
    rec_list = list(records)
    conflicts: list[dict[str, Any]] = []
    conflicts.extend(_detect_task_state_conflicts(list(task_states)))
    conflicts.extend(_detect_decision_conflicts(list(decisions)))
    conflicts.extend(_detect_source_ref_conflicts(list(source_refs), renamed_map))
    conflicts.extend(_detect_workflow_stage_conflicts(list(workflow_stages)))
    conflicts.extend(_detect_test_evidence_conflicts(list(test_results)))
    conflicts.extend(_detect_approval_state_conflicts(list(approvals)))
    conflicts.extend(_detect_project_identity_conflicts(list(project_ids), rec_list))
    conflicts.extend(_detect_schema_version_conflicts(list(schema_versions)))
    conflicts.extend(_detect_memory_record_conflicts(rec_list))
    conflicts.extend(_detect_platform_capability_conflicts(list(platform_capabilities)))
    conflicts.extend(_detect_stale_vs_current_conflicts(rec_list))

    conflicts.sort(key=lambda c: (c["category"], c["conflict_id"]))

    counts_by_category: dict[str, int] = {cat: 0 for cat in sorted(CONFLICT_CATEGORIES)}
    counts_by_severity: dict[str, int] = {sev: 0 for sev in _SEVERITY_ORDER}
    unresolved_count = 0
    auto_reconciled_count = 0
    blocking = False

    for conflict in conflicts:
        counts_by_category[conflict["category"]] += 1
        counts_by_severity[conflict["severity"]] += 1
        if conflict["resolution_status"] == "auto-reconciled":
            auto_reconciled_count += 1
        else:
            unresolved_count += 1
            if conflict["severity"] == "error":
                blocking = True

    return {
        "conflicts": conflicts,
        "total_conflicts": len(conflicts),
        "unresolved_count": unresolved_count,
        "auto_reconciled_count": auto_reconciled_count,
        "categories_checked": sorted(CONFLICT_CATEGORIES),
        "counts_by_category": counts_by_category,
        "counts_by_severity": counts_by_severity,
        "has_blocking_conflicts": blocking,
    }


def _is_safe_to_reconcile(conflict: dict[str, Any]) -> bool:
    if not conflict.get("auto_reconcilable"):
        return False
    rule = conflict.get("reconciliation_rule")
    if rule not in _SAFE_RECONCILIATION_RULES:
        return False
    category = conflict.get("category")
    if category in _NEVER_AUTO_RECONCILE_NON_IDENTICAL and rule not in {"exact-duplicate", "identical-state"}:
        return False
    if category == "memory-record" and rule not in {"exact-duplicate", "identical-state"}:
        ev = conflict.get("evidence") or {}
        if isinstance(ev, dict) and str(ev.get("category") or "").lower() in _PROTECTED_CONSTRAINT_CATEGORIES:
            return False
        for rec in conflict.get("affected_records") or ():
            if isinstance(rec, dict) and str(rec.get("category") or "").lower() in _PROTECTED_CONSTRAINT_CATEGORIES:
                return False
    return True


def reconcile_safe_conflicts(conflict_report: dict[str, Any]) -> dict[str, Any]:
    """Deterministically reconcile only provably safe conflicts; defer all ambiguous items."""
    if not isinstance(conflict_report, dict) or not isinstance(conflict_report.get("conflicts"), list):
        raise RecoveryError("conflict_report must be a dict containing a 'conflicts' list")

    reconciled: list[dict[str, Any]] = []
    deferred: list[dict[str, Any]] = []
    reconciled_by_rule: dict[str, int] = {}
    deferred_by_category: dict[str, int] = {}
    blocking_count = 0

    for raw in conflict_report["conflicts"]:
        if not isinstance(raw, dict):
            raise RecoveryError("each conflict entry must be a dict")
        entry = dict(raw)
        if _is_safe_to_reconcile(entry):
            entry["resolution_status"] = "auto-reconciled"
            rule = str(entry["reconciliation_rule"])
            reconciled_by_rule[rule] = reconciled_by_rule.get(rule, 0) + 1
            reconciled.append(entry)
        else:
            entry["resolution_status"] = "unresolved"
            entry["auto_reconcilable"] = False
            entry["canonical_record"] = None
            cat = str(entry.get("category") or "unknown")
            deferred_by_category[cat] = deferred_by_category.get(cat, 0) + 1
            if entry.get("severity") == "error":
                blocking_count += 1
            deferred.append(entry)

    reconciled.sort(key=lambda c: (str(c.get("category")), str(c.get("conflict_id"))))
    deferred.sort(key=lambda c: (str(c.get("category")), str(c.get("conflict_id"))))

    return {
        "reconciled": reconciled,
        "deferred_for_review": deferred,
        "summary": {
            "total": len(reconciled) + len(deferred),
            "reconciled_count": len(reconciled),
            "deferred_count": len(deferred),
            "blocking_count": blocking_count,
            "reconciled_by_rule": {k: reconciled_by_rule[k] for k in sorted(reconciled_by_rule)},
            "deferred_by_category": {k: deferred_by_category[k] for k in sorted(deferred_by_category)},
        },
    }


__all__ = [
    "detect_conflicts",
    "reconcile_safe_conflicts",
]
