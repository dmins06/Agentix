"""Read-only 15-step interrupted task recovery engine for Phase 5 Context Recovery (stdlib only)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from integration.knowledge_router import route_and_retrieve

from .checkpoint_store import WRITE_MARKER_REL, CheckpointStore
from .compaction import compact_recovery_context
from .conflict_detector import detect_conflicts, reconcile_safe_conflicts
from .contracts import (
    DEFAULT_MEMORY_APPROVAL,
    INTEGRITY_NOTE,
    RECOVERY_STATUSES,
    SCHEMA_VERSION,
    TRUST_LABEL,
    RecoveryError,
)
from .handoff import build_portable_handoff, validate_handoff_package
from .memory_store import MemoryStore
from .security import redact_secrets, validate_test_evidence_strict
from .snapshot_memory import (
    classify_test_freshness,
    evaluate_memory_freshness,
    recover_source_ranges,
)

INTERRUPTION_SCENARIOS: tuple[str, ...] = (
    "context-exhausted",
    "session-closed",
    "user-interrupt",
    "worker-failed",
    "process-crash",
    "interrupted-test",
    "partial-implementation",
    "repo-changed",
    "interrupted-checkpoint-write",
    "previous-agent-unavailable",
)

CONSEQUENTIAL_ACTION_KINDS: frozenset[str] = frozenset({
    "file-write",
    "git-mutation",
    "external-request",
    "db-write",
    "deployment",
    "package-install",
    "tool-call",
})

_UNCERTAIN_STATUSES = frozenset({
    "uncertain",
    "unknown",
    "in-progress",
    "in_progress",
    "partial",
    "interrupted",
    "crashed",
    "running",
    "sent",
    "timeout",
    "timed-out",
})

_UNSTARTED_STATUSES = frozenset({
    "not-started",
    "not_started",
    "planned",
    "queued",
})

_COMPLETED_STATUSES = frozenset({
    "completed",
    "done",
    "succeeded",
    "verified",
    "passed",
})

_SCENARIO_PROFILES: dict[str, dict[str, Any]] = {
    "context-exhausted": {
        "strategy": "compact-and-resume",
        "prefer_handoff": False,
        "treat_in_flight_as_uncertain": False,
        "note": "Compact recovery context to preserve mandatory constraints and active task state.",
    },
    "session-closed": {
        "strategy": "standard-resume",
        "prefer_handoff": False,
        "treat_in_flight_as_uncertain": False,
        "note": "Reload latest valid checkpoint and session memory before resuming.",
    },
    "user-interrupt": {
        "strategy": "confirm-before-resume",
        "prefer_handoff": False,
        "treat_in_flight_as_uncertain": False,
        "note": "Preserve active state and await explicit user confirmation before executing next task.",
    },
    "worker-failed": {
        "strategy": "handoff-or-checkpoint-recovery",
        "prefer_handoff": True,
        "treat_in_flight_as_uncertain": True,
        "note": "Recover from checkpoint or portable handoff; verify in-flight worker actions.",
    },
    "process-crash": {
        "strategy": "crash-integrity-recovery",
        "prefer_handoff": False,
        "treat_in_flight_as_uncertain": True,
        "note": "Verify checkpoint chain and write markers; treat incomplete side effects as uncertain.",
    },
    "interrupted-test": {
        "strategy": "revalidate-tests",
        "prefer_handoff": False,
        "treat_in_flight_as_uncertain": False,
        "note": "Re-verify interrupted test suite; never treat interrupted tests as passed.",
    },
    "partial-implementation": {
        "strategy": "range-and-diff-recovery",
        "prefer_handoff": False,
        "treat_in_flight_as_uncertain": False,
        "note": "Inspect partially implemented files and recover symbol line ranges before continuing.",
    },
    "repo-changed": {
        "strategy": "snapshot-reconciliation",
        "prefer_handoff": False,
        "treat_in_flight_as_uncertain": False,
        "note": "Re-evaluate stale memory records, renamed files, and reverse dependency impacts.",
    },
    "interrupted-checkpoint-write": {
        "strategy": "marker-fallback-recovery",
        "prefer_handoff": False,
        "treat_in_flight_as_uncertain": True,
        "note": "Inspect interrupted write marker and fall back to latest verified prior checkpoint.",
    },
    "previous-agent-unavailable": {
        "strategy": "portable-handoff-recovery",
        "prefer_handoff": True,
        "treat_in_flight_as_uncertain": True,
        "note": "Recover via portable handoff package without inheriting stale approvals.",
    },
}

_KIND_HINT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("git-mutation", re.compile(r"(?i)\bgit[- ](?:mutation|commit|push|rebase|reset|merge|tag|branch|checkout)\b")),
    ("db-write", re.compile(r"(?i)\b(?:db[- ]write|database[- ]write|sql[- ](?:insert|update|delete|drop|alter)|migration)\b")),
    ("deployment", re.compile(r"(?i)\b(?:deployment|deploy(?:ing|ed)?\s+to\s+\w+|release[- ]push)\b")),
    ("package-install", re.compile(r"(?i)\b(?:package[- ]install|pip\s+install|npm\s+install|pnpm\s+install|apt\s+install)\b")),
    ("external-request", re.compile(r"(?i)\b(?:external[- ]request|webhook|http[- ](?:post|put|patch|delete))\b")),
    ("file-write", re.compile(r"(?i)\b(?:file[- ]write)\b")),
    ("tool-call", re.compile(r"(?i)\b(?:tool[- ]call)\b")),
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _infer_action_kind(text: str) -> str | None:
    for kind, pattern in _KIND_HINT_PATTERNS:
        if pattern.search(text):
            return kind
    return None


def _has_valid_evidence(evidence: Any) -> tuple[bool, str | None]:
    if evidence is None or evidence is False:
        return False, None
    if isinstance(evidence, str):
        cleaned = redact_secrets(evidence).strip()
        return (bool(cleaned), cleaned or None)
    if isinstance(evidence, dict):
        if not evidence:
            return False, None
        if any(k in evidence for k in ("passed", "failed", "errors", "skipped")):
            chk = validate_test_evidence_strict(evidence)
            if not chk["valid"]:
                return False, f"invalid test_evidence: {chk['reason']}"
            return True, redact_secrets(_canonical_json(evidence))
        if "status" in evidence and str(evidence.get("status", "")).strip().lower() in _UNCERTAIN_STATUSES | {"failed", "invalid"}:
            return False, f"evidence status is {evidence.get('status')!r}"
        return True, redact_secrets(_canonical_json(evidence))
    if isinstance(evidence, list):
        return (len(evidence) > 0, redact_secrets(_canonical_json(evidence)) if evidence else None)
    return False, None


def _normalize_action(item: dict[str, Any] | str, idx: int, *, origin: str) -> dict[str, Any]:
    if isinstance(item, str):
        label = redact_secrets(item).strip()
        inferred = _infer_action_kind(label)
        return {
            "action_id": f"{origin}-{idx:04d}",
            "description": label,
            "kind": inferred,
            "status": "completed" if origin == "completed" else "pending",
            "evidence": None,
            "evidence_valid": False,
            "evidence_detail": None,
            "uncertain_flag": False,
            "attempted": False,
            "started": False,
            "verified_flag": None,
            "origin": origin,
            "raw_is_dict": False,
        }
    if isinstance(item, dict):
        action_id = str(item.get("action_id") or item.get("id") or f"{origin}-{idx:04d}").strip()
        desc = redact_secrets(
            str(item.get("description") or item.get("action") or item.get("summary") or item.get("name") or action_id)
        ).strip()
        raw_kind = item.get("kind") or item.get("action_kind") or item.get("type")
        kind = str(raw_kind).strip().lower() if isinstance(raw_kind, str) and raw_kind.strip() else _infer_action_kind(desc)
        raw_status = item.get("status") or item.get("state")
        status = (
            str(raw_status).strip().lower()
            if isinstance(raw_status, str) and raw_status.strip()
            else ("completed" if origin == "completed" else "pending")
        )
        raw_evidence = item.get("evidence")
        if raw_evidence is None:
            raw_evidence = item.get("verification_evidence")
        if raw_evidence is None:
            raw_evidence = item.get("test_evidence")
        ev_valid, ev_detail = _has_valid_evidence(raw_evidence)
        verified_flag = item.get("verified") if isinstance(item.get("verified"), bool) else None
        return {
            "action_id": redact_secrets(action_id),
            "description": desc,
            "kind": kind,
            "status": status,
            "evidence": raw_evidence,
            "evidence_valid": ev_valid,
            "evidence_detail": ev_detail,
            "uncertain_flag": bool(item.get("uncertain")),
            "attempted": bool(item.get("attempted")),
            "started": bool(item.get("started")),
            "verified_flag": verified_flag,
            "origin": origin,
            "raw_is_dict": True,
        }
    return {
        "action_id": f"{origin}-{idx:04d}",
        "description": redact_secrets(str(item)),
        "kind": None,
        "status": "unknown",
        "evidence": None,
        "evidence_valid": False,
        "evidence_detail": None,
        "uncertain_flag": True,
        "attempted": False,
        "started": False,
        "verified_flag": False,
        "origin": origin,
        "raw_is_dict": False,
    }


def classify_replay_safety(
    completed_actions: list[dict[str, Any] | str],
    pending_actions: list[dict[str, Any] | str],
) -> dict[str, Any]:
    """Classify actions into completed_with_evidence, incomplete_pending, and unknown_uncertain.

    Never recommends blind replay of completed actions or unverified consequential side effects.
    """
    completed_with_evidence: list[dict[str, Any]] = []
    incomplete_pending: list[dict[str, Any]] = []
    unknown_uncertain: list[dict[str, Any]] = []
    confirmation_reasons: list[str] = []

    for idx, raw in enumerate(completed_actions):
        act = _normalize_action(raw, idx, origin="completed")
        is_consequential = act["kind"] in CONSEQUENTIAL_ACTION_KINDS
        ev_invalid_msg = (
            act["evidence_detail"]
            if (act["evidence"] is not None and not act["evidence_valid"] and act["evidence_detail"])
            else None
        )

        if (
            act["uncertain_flag"]
            or act["verified_flag"] is False
            or act["status"] in _UNCERTAIN_STATUSES
            or act["status"] == "failed"
            or ev_invalid_msg is not None
        ):
            reason = ev_invalid_msg or f"completed action has uncertain/unverified status ({act['status']})"
            unknown_uncertain.append({
                "action_id": act["action_id"],
                "description": act["description"],
                "kind": act["kind"],
                "origin": "completed",
                "status": act["status"],
                "replay_allowed": False,
                "requires_confirmation": True,
                "verification_required": True,
                "reason": reason,
            })
            confirmation_reasons.append(f"{act['action_id']}: {reason}")
        elif is_consequential and not act["evidence_valid"]:
            reason = f"consequential action ({act['kind']}) lacks verification evidence"
            unknown_uncertain.append({
                "action_id": act["action_id"],
                "description": act["description"],
                "kind": act["kind"],
                "origin": "completed",
                "status": act["status"],
                "replay_allowed": False,
                "requires_confirmation": True,
                "verification_required": True,
                "reason": reason,
            })
            confirmation_reasons.append(f"{act['action_id']}: {reason}")
        else:
            completed_with_evidence.append({
                "action_id": act["action_id"],
                "description": act["description"],
                "kind": act["kind"],
                "origin": "completed",
                "status": act["status"],
                "evidence_strength": "verified" if act["evidence_valid"] else "recorded",
                "evidence_summary": act["evidence_detail"],
                "replay_allowed": False,
                "reason": "already completed; do not blindly replay",
            })

    for idx, raw in enumerate(pending_actions):
        act = _normalize_action(raw, idx, origin="pending")
        is_consequential = act["kind"] in CONSEQUENTIAL_ACTION_KINDS

        if act["status"] in _COMPLETED_STATUSES and act["evidence_valid"]:
            completed_with_evidence.append({
                "action_id": act["action_id"],
                "description": act["description"],
                "kind": act["kind"],
                "origin": "pending",
                "status": act["status"],
                "evidence_strength": "verified",
                "evidence_summary": act["evidence_detail"],
                "replay_allowed": False,
                "reason": "pending entry already carries verified completion evidence; do not replay",
            })
        elif (
            act["uncertain_flag"]
            or act["attempted"]
            or act["started"]
            or act["status"] in _UNCERTAIN_STATUSES
            or (is_consequential and act["status"] not in _UNSTARTED_STATUSES)
        ):
            if is_consequential and act["status"] not in _UNSTARTED_STATUSES:
                reason = f"consequential pending action ({act['kind']}) lacks verification evidence or completion proof"
            else:
                reason = f"pending action has uncertain execution state ({act['status']})"
            unknown_uncertain.append({
                "action_id": act["action_id"],
                "description": act["description"],
                "kind": act["kind"],
                "origin": "pending",
                "status": act["status"],
                "replay_allowed": False,
                "requires_confirmation": True,
                "verification_required": True,
                "reason": reason,
            })
            confirmation_reasons.append(f"{act['action_id']}: {reason}")
        else:
            incomplete_pending.append({
                "action_id": act["action_id"],
                "description": act["description"],
                "kind": act["kind"],
                "origin": "pending",
                "status": act["status"],
                "replay_allowed": True,
                "requires_confirmation": is_consequential,
                "reason": "safe candidate for resume plan"
                + (" (confirm before executing consequential side effect)" if is_consequential else ""),
            })

    completed_with_evidence.sort(key=lambda a: (a["action_id"], a["description"]))
    incomplete_pending.sort(key=lambda a: (a["action_id"], a["description"]))
    unknown_uncertain.sort(key=lambda a: (a["action_id"], a["description"]))
    unique_reasons = sorted(set(confirmation_reasons))

    return {
        "completed_with_evidence": completed_with_evidence,
        "incomplete_pending": incomplete_pending,
        "unknown_uncertain": unknown_uncertain,
        "never_replay": [a["action_id"] for a in completed_with_evidence],
        "requires_confirmation": len(unknown_uncertain) > 0,
        "confirmation_reasons": unique_reasons,
        "counts": {
            "completed_with_evidence": len(completed_with_evidence),
            "incomplete_pending": len(incomplete_pending),
            "unknown_uncertain": len(unknown_uncertain),
        },
    }


def _normalize_rename_map(renamed_files: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for entry in renamed_files:
        if not isinstance(entry, dict):
            continue
        src = entry.get("from") or entry.get("old") or entry.get("old_path") or entry.get("source") or entry.get("src")
        dst = entry.get("to") or entry.get("new") or entry.get("new_path") or entry.get("dest") or entry.get("dst")
        if isinstance(src, str) and src.strip() and isinstance(dst, str) and dst.strip():
            mapping[src.strip()] = dst.strip()
    return mapping


def _extract_source_refs_from_state(
    checkpoint: dict[str, Any] | None,
    handoff_package: dict[str, Any] | None,
    memory_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(item: Any) -> None:
        if isinstance(item, dict) and isinstance(item.get("path"), str):
            norm = dict(item)
            key = _canonical_json(norm)
            if key not in seen:
                seen.add(key)
                refs.append(norm)
        elif isinstance(item, str) and item.strip():
            norm = {"path": item.strip()}
            key = _canonical_json(norm)
            if key not in seen:
                seen.add(key)
                refs.append(norm)

    if isinstance(checkpoint, dict):
        for sym in checkpoint.get("symbol_refs") or ():
            _add(sym)
        for fref in checkpoint.get("file_refs") or ():
            _add(fref)
    if isinstance(handoff_package, dict):
        for sym in handoff_package.get("symbol_refs") or ():
            _add(sym)
        for fref in handoff_package.get("file_refs") or ():
            _add(fref)
    for rec in memory_records:
        if not isinstance(rec, dict):
            continue
        content = rec.get("content")
        if isinstance(content, dict) and isinstance(content.get("path"), str):
            _add(content)
        for sref in rec.get("source_refs") or ():
            _add(sref)
    return refs


def _select_range_refs(
    source_refs: list[dict[str, Any]],
    *,
    deleted_files: list[str] | tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Select references that carry symbol/range data (or deleted plain paths without a symbol ref)."""
    range_refs: list[dict[str, Any]] = []
    paths_with_range: set[str] = set()
    deleted_set = {p.strip().replace("\\", "/").lstrip("./") for p in deleted_files if isinstance(p, str) and p.strip()}

    for ref in source_refs:
        if not isinstance(ref, dict):
            continue
        has_symbol = isinstance(ref.get("symbol"), str) and bool(ref["symbol"].strip())
        has_range = ref.get("start_line") is not None or ref.get("end_line") is not None
        if has_symbol or has_range:
            range_refs.append(ref)
            if isinstance(ref.get("path"), str):
                paths_with_range.add(ref["path"].strip().replace("\\", "/").lstrip("./"))

    for ref in source_refs:
        if not isinstance(ref, dict) or not isinstance(ref.get("path"), str):
            continue
        norm_p = ref["path"].strip().replace("\\", "/").lstrip("./")
        has_symbol = isinstance(ref.get("symbol"), str) and bool(ref["symbol"].strip())
        has_range = ref.get("start_line") is not None or ref.get("end_line") is not None
        if not has_symbol and not has_range and norm_p in deleted_set and norm_p not in paths_with_range:
            range_refs.append(ref)
            paths_with_range.add(norm_p)

    return range_refs


def _build_freshness_records(
    checkpoint: dict[str, Any] | None,
    handoff_package: dict[str, Any] | None,
    memory_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for rec in memory_records:
        if isinstance(rec, dict):
            items.append(dict(rec))
    if isinstance(checkpoint, dict):
        snap_id = checkpoint.get("snapshot_id")
        file_paths: list[Any] = []
        for fref in checkpoint.get("file_refs") or ():
            if isinstance(fref, str) and fref.strip():
                file_paths.append(fref.strip())
            elif isinstance(fref, dict) and isinstance(fref.get("path"), str):
                file_paths.append(fref)
        for sref in checkpoint.get("symbol_refs") or ():
            if isinstance(sref, dict) and isinstance(sref.get("path"), str):
                file_paths.append(sref)
        if file_paths:
            items.append({
                "record_id": f"checkpoint:{checkpoint.get('checkpoint_id', 'active')}",
                "source_snapshot_id": snap_id,
                "source_refs": file_paths,
            })
    elif isinstance(handoff_package, dict):
        snap_id = handoff_package.get("snapshot_id")
        file_paths = list(handoff_package.get("file_refs") or ())
        if file_paths:
            items.append({
                "record_id": f"handoff:{handoff_package.get('handoff_id', 'active')}",
                "source_snapshot_id": snap_id,
                "source_refs": file_paths,
            })
    return items


class _KnowledgeSearchAdapterProxy:
    """Read-only proxy exposing AgentixAdapter.knowledge_search as .search for knowledge_router."""

    def __init__(self, adapter: Any) -> None:
        self._adapter = adapter

    def search(
        self,
        query: str,
        *,
        domain: str | None = None,
        versions: tuple[str, ...] = (),
        top_k: int = 3,
        mode: str = "summary",
        budget: int = 4096,
    ) -> dict[str, Any]:
        if hasattr(self._adapter, "search"):
            return self._adapter.search(
                query, domain=domain, versions=versions, top_k=top_k, mode=mode, budget=budget
            )
        resp = self._adapter.knowledge_search(
            query, domain=domain, versions=versions, top_k=top_k, mode=mode, budget=budget
        )
        return resp if isinstance(resp, dict) else {"status": "error", "results": []}


def _probe_adapter_snapshot(adapter: Any) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[str]]:
    """Best-effort strictly read-only snapshot & symbol probe from an optional AgentixAdapter."""
    warnings: list[str] = []
    snapshot: dict[str, Any] | None = None
    symbol_map: dict[str, Any] | None = None
    if adapter is None:
        return snapshot, symbol_map, warnings
    try:
        state_resp = adapter.flowmap_state() if hasattr(adapter, "flowmap_state") else None
        if isinstance(state_resp, dict):
            data = state_resp.get("data") if isinstance(state_resp.get("data"), dict) else state_resp
            snap_id = data.get("snapshot_id") or data.get("id")
            if isinstance(snap_id, str) and snap_id.strip():
                snapshot = {"snapshot_id": snap_id.strip()}
                if isinstance(data.get("files"), (dict, list)):
                    snapshot["files"] = data["files"]
    except Exception as exc:  # noqa: BLE001 — read-only optional probe
        warnings.append(f"adapter flowmap_state unavailable: {redact_secrets(str(exc))}")
    try:
        sym_resp = adapter.flowmap_symbols() if hasattr(adapter, "flowmap_symbols") else None
        if isinstance(sym_resp, dict):
            data = sym_resp.get("data") if isinstance(sym_resp.get("data"), dict) else sym_resp
            if isinstance(data.get("files"), dict):
                symbol_map = data
    except Exception as exc:  # noqa: BLE001 — read-only optional probe
        warnings.append(f"adapter flowmap_symbols unavailable: {redact_secrets(str(exc))}")
    return snapshot, symbol_map, warnings


def _approval_policy_snapshot() -> dict[str, bool]:
    return {
        "allow_memory_writes": DEFAULT_MEMORY_APPROVAL.allow_memory_writes,
        "allow_memory_delete": DEFAULT_MEMORY_APPROVAL.allow_memory_delete,
        "allow_checkpoint_prune": DEFAULT_MEMORY_APPROVAL.allow_checkpoint_prune,
        "allow_handoff_import": DEFAULT_MEMORY_APPROVAL.allow_handoff_import,
    }


def _collect_blockers(raw_blockers: Any) -> list[str]:
    out: list[str] = []
    if isinstance(raw_blockers, str) and raw_blockers.strip():
        out.append(redact_secrets(raw_blockers.strip()))
    elif isinstance(raw_blockers, list):
        for item in raw_blockers:
            if isinstance(item, str) and item.strip():
                out.append(redact_secrets(item.strip()))
            elif isinstance(item, dict):
                out.append(redact_secrets(str(item.get("summary") or item.get("detail") or _canonical_json(item))))
    return out


def _collect_constraints(checkpoint: dict[str, Any] | None, handoff_pkg: dict[str, Any] | None, memory_records: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for src in (checkpoint, handoff_pkg):
        if isinstance(src, dict):
            for item in src.get("constraints") or ():
                if isinstance(item, str) and item.strip():
                    out.append(redact_secrets(item.strip()))
                elif isinstance(item, dict):
                    out.append(redact_secrets(_canonical_json(item)))
    for rec in memory_records:
        if isinstance(rec, dict) and rec.get("category") == "approved-constraint" and rec.get("superseded_by") is None:
            content = rec.get("content")
            if isinstance(content, str) and content.strip():
                out.append(redact_secrets(content.strip()))
            elif isinstance(content, dict):
                out.append(redact_secrets(_canonical_json(content)))
    return sorted(set(out))


def plan_recovery(
    repo_root: Path,
    *,
    project_id: str | None = None,
    checkpoint_id: str | None = None,
    session_id: str | None = None,
    interruption_reason: str | None = None,
    current_snapshot: dict[str, Any] | None = None,
    current_symbol_map: dict[str, Any] | None = None,
    dependency_graph: dict[str, Any] | None = None,
    changed_files: list[str] | tuple[str, ...] = (),
    deleted_files: list[str] | tuple[str, ...] = (),
    renamed_files: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    knowledge_root: Path | None = None,
    budget_amount: int = 8192,
    budget_unit: str = "bytes",
    reserve_output: int = 0,
    safety_margin: int = 0,
    adapter: Any = None,
    handoff_package: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the read-only 15-step Milestone 5.4 Interrupted Task Recovery workflow.

    Returns an evidence-backed, non-executing resume plan. Never writes or modifies disk files,
    never auto-executes the next task, and never blindly replays completed or uncertain actions.
    """
    root = Path(repo_root).resolve()
    warnings: list[str] = []
    steps_executed: list[dict[str, Any]] = []

    if interruption_reason is not None and interruption_reason not in INTERRUPTION_SCENARIOS:
        raise RecoveryError(
            f"unsupported interruption_reason {interruption_reason!r}; expected one of {INTERRUPTION_SCENARIOS}"
        )
    scenario = interruption_reason or "session-closed"
    scenario_profile = _SCENARIO_PROFILES[scenario]

    # Step 1: Resolve project identity.
    cp_store = CheckpointStore(root, project_id=project_id)
    resolved_project_id = cp_store.project_id
    mem_store = MemoryStore(root, project_id=resolved_project_id)
    steps_executed.append({"step": 1, "name": "identify-project", "status": "ok", "project_id": resolved_project_id})

    # Step 2: Load latest valid checkpoint or specific checkpoint_id.
    explicit_cp_failed = False
    explicit_cp_status: str | None = None
    fallback_used = False
    marker_present = False
    marker_detail: dict[str, Any] | None = None
    skipped_checkpoints: list[dict[str, str]] = []
    active_checkpoint: dict[str, Any] | None = None
    loaded_checkpoint_id: str | None = None

    if checkpoint_id is not None:
        cp_res = cp_store.load_checkpoint(checkpoint_id)
        if cp_res["status"] == "ready":
            active_checkpoint = cp_res["checkpoint"]
            loaded_checkpoint_id = cp_res["checkpoint_id"]
        else:
            explicit_cp_failed = True
            explicit_cp_status = cp_res["status"]
            warnings.append(f"explicit checkpoint {checkpoint_id!r} failed ({cp_res['status']}): {cp_res.get('error', '')}")
    else:
        cp_res = cp_store.load_latest_valid()
        marker_present = bool(cp_res.get("marker_present"))
        marker_detail = cp_res.get("marker_detail")
        fallback_used = bool(cp_res.get("fallback_used"))
        skipped_checkpoints = list(cp_res.get("skipped") or ())
        warnings.extend(str(w) for w in cp_res.get("warnings") or ())
        if cp_res.get("checkpoint") is not None:
            active_checkpoint = cp_res["checkpoint"]
            loaded_checkpoint_id = cp_res["checkpoint_id"]

    steps_executed.append({
        "step": 2,
        "name": "load-checkpoint",
        "status": cp_res["status"],
        "checkpoint_id": loaded_checkpoint_id,
        "fallback_used": fallback_used,
    })

    # Step 3: Validate checkpoint integrity, write-marker state, and optional handoff package.
    chain_validation = cp_store.validate_chain()
    if not marker_present and chain_validation.get("marker_present"):
        marker_present = True
        marker_detail = chain_validation.get("marker_detail")
    if marker_present:
        warnings.append(f"interrupted checkpoint write marker present ({WRITE_MARKER_REL})")

    handoff_validation: dict[str, Any] | None = None
    handoff_poisoned = False
    handoff_valid = False
    if handoff_package is not None:
        handoff_validation = validate_handoff_package(
            handoff_package,
            expected_project_id=resolved_project_id,
            current_snapshot_id=(
                current_snapshot.get("snapshot_id") if isinstance(current_snapshot, dict) else None
            ),
            repo_root=root,
        )
        warnings.extend(str(w) for w in handoff_validation.get("warnings") or ())
        handoff_poisoned = bool(handoff_validation.get("poisoning_findings"))
        handoff_valid = bool(handoff_validation.get("valid")) and not handoff_poisoned
        if handoff_poisoned:
            warnings.append("handoff package blocked due to memory poisoning/safety findings")

    steps_executed.append({
        "step": 3,
        "name": "validate-integrity",
        "checkpoint_chain_valid": chain_validation["valid"],
        "marker_present": marker_present,
        "handoff_checked": handoff_package is not None,
        "handoff_valid": handoff_valid if handoff_package is not None else None,
        "handoff_poisoned": handoff_poisoned,
    })

    # Step 4: Verify snapshot / FlowMap freshness (read-only optional adapter probe).
    effective_snapshot = current_snapshot
    effective_symbol_map = current_symbol_map
    if adapter is not None and (effective_snapshot is None or effective_symbol_map is None):
        probed_snap, probed_syms, probe_warnings = _probe_adapter_snapshot(adapter)
        warnings.extend(probe_warnings)
        if effective_snapshot is None:
            effective_snapshot = probed_snap
        if effective_symbol_map is None:
            effective_symbol_map = probed_syms

    current_snapshot_id: str | None = (
        effective_snapshot.get("snapshot_id")
        if isinstance(effective_snapshot, dict) and isinstance(effective_snapshot.get("snapshot_id"), str)
        else None
    )
    recorded_snapshot_id: str | None = None
    if isinstance(active_checkpoint, dict) and isinstance(active_checkpoint.get("snapshot_id"), str):
        recorded_snapshot_id = active_checkpoint["snapshot_id"]
    elif isinstance(handoff_package, dict) and isinstance(handoff_package.get("snapshot_id"), str):
        recorded_snapshot_id = handoff_package["snapshot_id"]

    steps_executed.append({
        "step": 4,
        "name": "verify-snapshot-freshness",
        "recorded_snapshot_id": recorded_snapshot_id,
        "current_snapshot_id": current_snapshot_id,
    })

    # Determine whether we have a recoverable source of truth or must exit early with status.
    # Poisoned handoff ALWAYS blocks recovery immediately.
    primary_source: str | None = None
    if active_checkpoint is not None:
        primary_source = "checkpoint"
    elif handoff_valid:
        primary_source = "handoff"

    # Step 5: Load session memory if present.
    resolved_session_id = session_id
    if resolved_session_id is None and isinstance(active_checkpoint, dict):
        resolved_session_id = active_checkpoint.get("session_id")
    if resolved_session_id is None and isinstance(handoff_package, dict):
        resolved_session_id = handoff_package.get("session_id")

    memory_records: list[dict[str, Any]] = []
    session_status = "none"
    if isinstance(resolved_session_id, str) and resolved_session_id.strip():
        mem_res = mem_store.read_session(resolved_session_id.strip())
        session_status = mem_res["status"]
        if mem_res["status"] == "ready":
            memory_records = list(mem_res.get("records") or ())
        elif mem_res["status"] != "missing-checkpoint":
            warnings.append(f"session memory {resolved_session_id!r} unavailable ({mem_res['status']}): {mem_res.get('error', '')}")
    steps_executed.append({
        "step": 5,
        "name": "load-session-memory",
        "session_id": resolved_session_id,
        "status": session_status,
        "record_count": len(memory_records),
    })

    # Handle hard early statuses (blocked, missing-checkpoint, corrupted/incompatible explicit checkpoint).
    hard_status: str | None = None
    if handoff_poisoned or (handoff_validation is not None and handoff_validation.get("status") == "blocked"):
        hard_status = "blocked"
    elif explicit_cp_failed and not handoff_valid:
        hard_status = (
            explicit_cp_status
            if explicit_cp_status in {"corrupted-checkpoint", "incompatible-checkpoint", "missing-checkpoint", "conflict"}
            else "corrupted-checkpoint"
        )
    elif primary_source is None:
        if handoff_validation is not None and handoff_validation.get("status") in {
            "corrupted-checkpoint",
            "incompatible-checkpoint",
            "conflict",
        }:
            hard_status = handoff_validation["status"]
        elif cp_res["status"] in {"corrupted-checkpoint", "incompatible-checkpoint"}:
            hard_status = cp_res["status"]
        else:
            hard_status = "missing-checkpoint"

    if hard_status is not None:
        approval_reqs: list[dict[str, Any]] = []
        if hard_status == "blocked":
            approval_reqs.append({
                "kind": "security-review",
                "target": "handoff_package",
                "reason": "handoff package contains poisoning or safety findings; manual inspection required",
                "required": True,
            })
        resume_plan = [{
            "step": 1,
            "action": (
                "Quarantine and inspect poisoned handoff package; do not import or execute."
                if hard_status == "blocked"
                else "Locate or regenerate a valid checkpoint or portable handoff before resuming."
            ),
            "kind": "manual-recovery",
            "auto_execute": False,
            "requires_confirmation": True,
            "reason": f"recovery halted with status={hard_status}",
            "evidence_ref": loaded_checkpoint_id,
        }]
        return {
            "status": hard_status,
            "project_id": resolved_project_id,
            "checkpoint_id": loaded_checkpoint_id,
            "session_id": resolved_session_id,
            "interruption_reason": scenario,
            "scenario_profile": scenario_profile,
            "recovery_source": None,
            "fallback_used": fallback_used,
            "skipped_checkpoints": skipped_checkpoints,
            "marker_present": marker_present,
            "marker_detail": marker_detail,
            "auto_executed": False,
            "read_only": True,
            "approval_policy": _approval_policy_snapshot(),
            "steps_executed": steps_executed,
            "freshness": None,
            "replay_safety": classify_replay_safety([], []),
            "source_ranges": {"updated": [], "unchanged": [], "unresolved": [], "counts": {"updated": 0, "unchanged": 0, "unresolved": 0}},
            "test_freshness": classify_test_freshness(None, current_snapshot_id=current_snapshot_id),
            "conflicts": {"detected": None, "reconciliation": None},
            "knowledge_retrieval": None,
            "compaction": None,
            "handoff_validation": handoff_validation,
            "checkpoint_chain_valid": chain_validation["valid"],
            "resume_plan": resume_plan,
            "approval_requirements": approval_reqs,
            "warnings": sorted(set(warnings)),
            "trust": TRUST_LABEL,
            "integrity_note": INTEGRITY_NOTE,
            "schema_version": SCHEMA_VERSION,
        }

    active_state = active_checkpoint if active_checkpoint is not None else handoff_package
    assert isinstance(active_state, dict)

    # Step 6: Compare recorded vs current state (snapshot-aware freshness evaluation).
    freshness_records = _build_freshness_records(active_checkpoint, handoff_package, memory_records)
    previous_snapshot = {"snapshot_id": recorded_snapshot_id} if recorded_snapshot_id else None
    freshness = evaluate_memory_freshness(
        freshness_records,
        previous_snapshot=previous_snapshot,
        current_snapshot=effective_snapshot,
        changed_files=changed_files,
        deleted_files=deleted_files,
        renamed_files=renamed_files,
        dependency_graph=dependency_graph,
    )
    steps_executed.append({
        "step": 6,
        "name": "compare-state-freshness",
        "overall_status": freshness["overall_status"],
        "stale_count": len(freshness["stale_record_ids"]),
    })

    # Step 7: Classify replay safety.
    completed_raw = list(active_state.get("completed_work") or ())
    pending_raw = list(active_state.get("pending_work") or ())
    if scenario_profile["treat_in_flight_as_uncertain"]:
        enriched_pending: list[Any] = []
        for item in pending_raw:
            if isinstance(item, dict) and item.get("status") in _UNSTARTED_STATUSES:
                enriched_pending.append(item)
            elif isinstance(item, dict) and item.get("kind") in CONSEQUENTIAL_ACTION_KINDS:
                copy_item = dict(item)
                copy_item.setdefault("uncertain", True)
                enriched_pending.append(copy_item)
            else:
                enriched_pending.append(item)
        pending_for_safety = enriched_pending
    else:
        pending_for_safety = pending_raw

    replay_safety = classify_replay_safety(completed_raw, pending_for_safety)
    steps_executed.append({
        "step": 7,
        "name": "classify-replay-safety",
        "counts": replay_safety["counts"],
        "requires_confirmation": replay_safety["requires_confirmation"],
    })

    # Step 8: Recover source line ranges.
    rename_map = _normalize_rename_map(renamed_files)
    source_refs = _extract_source_refs_from_state(active_checkpoint, handoff_package, memory_records)
    range_refs = _select_range_refs(source_refs, deleted_files=freshness["deleted_files"])
    source_ranges = recover_source_ranges(range_refs, effective_symbol_map, renamed_map=rename_map)
    steps_executed.append({
        "step": 8,
        "name": "recover-source-ranges",
        "counts": source_ranges["counts"],
    })

    # Step 9: Classify test freshness across the 7 states.
    raw_test_ev = active_state.get("test_evidence")
    affected_tests = set(freshness["changed_files"]) | set(freshness["deleted_files"]) | set(freshness["dependency_impact"].keys())
    if scenario == "interrupted-test" and isinstance(raw_test_ev, dict):
        if str(raw_test_ev.get("status", "")).strip().lower() == "passed":
            test_freshness = classify_test_freshness(
                {**raw_test_ev, "potentially_affected": True},
                current_snapshot_id=current_snapshot_id,
                affected_test_paths=affected_tests,
            )
            warnings.append("interrupted-test scenario: prior passed test evidence must be re-executed")
        else:
            test_freshness = classify_test_freshness(
                raw_test_ev,
                current_snapshot_id=current_snapshot_id,
                affected_test_paths=affected_tests,
            )
    else:
        test_freshness = classify_test_freshness(
            raw_test_ev if isinstance(raw_test_ev, dict) else None,
            current_snapshot_id=current_snapshot_id,
            affected_test_paths=affected_tests,
        )
    if test_freshness["invalid"]:
        warnings.append(f"contradictory test_evidence detected: {test_freshness['reason']}")
    steps_executed.append({
        "step": 9,
        "name": "classify-test-freshness",
        "state": test_freshness["state"],
        "valid": test_freshness["valid"],
    })

    # Step 10: Detect and safely reconcile conflicts.
    conflict_project_ids: list[str] = [resolved_project_id]
    if isinstance(active_checkpoint, dict) and isinstance(active_checkpoint.get("project_id"), str):
        conflict_project_ids.append(active_checkpoint["project_id"])
    if isinstance(handoff_package, dict) and isinstance(handoff_package.get("project_id"), str):
        conflict_project_ids.append(handoff_package["project_id"])

    conflict_decisions: list[dict[str, Any]] = []
    for src in (active_checkpoint, handoff_package):
        if isinstance(src, dict):
            for dec in src.get("decisions") or ():
                if isinstance(dec, dict):
                    conflict_decisions.append(dec)

    conflict_test_results: list[dict[str, Any]] = []
    if isinstance(raw_test_ev, dict):
        conflict_test_results.append(raw_test_ev)
    if isinstance(active_checkpoint, dict) and isinstance(handoff_package, dict):
        h_ev = handoff_package.get("test_evidence")
        if isinstance(h_ev, dict):
            conflict_test_results.append(h_ev)

    conflict_schema_versions: list[dict[str, Any]] = []
    if isinstance(active_checkpoint, dict) and "schema_version" in active_checkpoint:
        conflict_schema_versions.append({"component": "recovery", "version": active_checkpoint["schema_version"]})
    if isinstance(handoff_package, dict) and "schema_version" in handoff_package:
        conflict_schema_versions.append({"component": "recovery", "version": handoff_package["schema_version"]})

    conflict_approvals: list[dict[str, Any]] = []
    conflict_task_states: list[dict[str, Any]] = []
    conflict_workflow_stages: list[dict[str, Any]] = []
    conflict_platform_caps: list[dict[str, Any]] = []
    for src in (active_checkpoint, handoff_package):
        if isinstance(src, dict):
            for key, dest in (
                ("approvals", conflict_approvals),
                ("task_states", conflict_task_states),
                ("workflow_stages", conflict_workflow_stages),
                ("platform_capabilities", conflict_platform_caps),
            ):
                val = src.get(key)
                if isinstance(val, list):
                    dest.extend(item for item in val if isinstance(item, dict))
                elif isinstance(val, dict):
                    dest.append(val)

    detected_conflicts = detect_conflicts(
        records=memory_records,
        decisions=conflict_decisions,
        test_results=conflict_test_results,
        source_refs=source_refs,
        project_ids=conflict_project_ids,
        schema_versions=conflict_schema_versions,
        task_states=conflict_task_states,
        workflow_stages=conflict_workflow_stages,
        approvals=conflict_approvals,
        platform_capabilities=conflict_platform_caps,
        renamed_map=rename_map,
    )
    reconciliation = reconcile_safe_conflicts(detected_conflicts)
    explicit_conflicts = list(active_state.get("conflicts") or ())
    has_blocking_conflict = (
        reconciliation["summary"]["blocking_count"] > 0
        or any(
            isinstance(c, dict) and str(c.get("severity", "error")).lower() == "error" and c.get("resolved") is not True
            for c in explicit_conflicts
        )
    )
    steps_executed.append({
        "step": 10,
        "name": "detect-and-reconcile-conflicts",
        "total_conflicts": detected_conflicts["total_conflicts"],
        "reconciled_count": reconciliation["summary"]["reconciled_count"],
        "deferred_count": reconciliation["summary"]["deferred_count"],
        "blocking_count": reconciliation["summary"]["blocking_count"],
    })

    # Step 11: Optional routed knowledge retrieval ONLY when needed.
    blockers = _collect_blockers(active_state.get("blockers"))
    constraints = _collect_constraints(active_checkpoint, handoff_package, memory_records)
    objective = redact_secrets(str(active_state.get("objective", "")).strip())
    next_action = redact_secrets(str(active_state.get("next_action", "")).strip())
    failed_tests: list[dict[str, Any] | str] = []
    if test_freshness["state"] == "failed" and isinstance(raw_test_ev, dict):
        failed_tests.append(raw_test_ev)

    needs_knowledge = bool(knowledge_root is not None and (blockers or failed_tests or source_ranges["unresolved"]))
    knowledge_retrieval: dict[str, Any] | None = None
    if needs_knowledge:
        query_task = objective or next_action or str(active_state.get("task_id") or "recovery")
        proxy = _KnowledgeSearchAdapterProxy(adapter) if adapter is not None else None
        try:
            knowledge_retrieval = route_and_retrieve(
                query_task,
                adapter=proxy,
                knowledge_root=knowledge_root,
                files=[r["path"] for r in source_refs if isinstance(r.get("path"), str)][:10],
                symbols=[r["symbol"] for r in source_refs if isinstance(r.get("symbol"), str)][:10],
            )
        except Exception as exc:  # noqa: BLE001 — optional read-only retrieval
            warnings.append(f"optional knowledge retrieval failed: {redact_secrets(str(exc))}")
    steps_executed.append({
        "step": 11,
        "name": "optional-knowledge-retrieval",
        "invoked": needs_knowledge,
        "status": knowledge_retrieval["status"] if isinstance(knowledge_retrieval, dict) else "skipped",
    })

    # Step 12: Compact bounded recovery package.
    knowledge_refs = list(active_state.get("knowledge_refs") or ())
    if isinstance(knowledge_retrieval, dict):
        for entry in knowledge_retrieval.get("results") or ():
            if isinstance(entry, dict) and entry.get("id"):
                knowledge_refs.append({"entry_id": entry["id"]})

    incomplete_for_compact = [a["description"] for a in replay_safety["incomplete_pending"]]
    incomplete_for_compact.extend(f"[UNCERTAIN] {a['description']}" for a in replay_safety["unknown_uncertain"])
    completed_for_compact = [a["description"] for a in replay_safety["completed_with_evidence"]]

    unresolved_conflict_list = list(reconciliation["deferred_for_review"]) + [
        c for c in explicit_conflicts if isinstance(c, dict) and c.get("resolved") is not True
    ]

    security_restrictions: list[str] = []
    for src in (active_checkpoint, handoff_package):
        if isinstance(src, dict):
            for item in src.get("security_restrictions") or ():
                if isinstance(item, str) and item.strip():
                    security_restrictions.append(redact_secrets(item.strip()))

    compaction = compact_recovery_context(
        objective=objective or f"Recover task {active_state.get('task_id') or 'unspecified'}",
        constraints=constraints,
        security_restrictions=sorted(set(security_restrictions)),
        approval_boundaries=[f"{k}={v}" for k, v in sorted(_approval_policy_snapshot().items())],
        active_task=active_state.get("task_id"),
        completed_work=completed_for_compact,
        incomplete_work=incomplete_for_compact,
        failed_tests=failed_tests,
        test_evidence=raw_test_ev if isinstance(raw_test_ev, dict) else None,
        blockers=blockers,
        decisions=list(active_state.get("decisions") or ()),
        conflicts=unresolved_conflict_list,
        snapshot_id=recorded_snapshot_id,
        file_refs=list(active_state.get("file_refs") or ()),
        symbol_refs=list(active_state.get("symbol_refs") or ()),
        knowledge_refs=knowledge_refs,
        handoff_notes=[scenario_profile["note"]],
        next_action=next_action or "Review recovery plan before executing next task",
        budget_amount=budget_amount,
        budget_unit=budget_unit,
        reserve_output=reserve_output,
        safety_margin=safety_margin,
    )
    steps_executed.append({
        "step": 12,
        "name": "compact-recovery-package",
        "status": compaction["status"],
        "output_bytes": compaction["output_bytes"],
        "effective_budget_bytes": compaction["effective_budget_bytes"],
    })

    # Step 13: Compute exact RECOVERY_STATUSES status with strict precedence.
    snapshot_stale = bool(
        freshness["overall_status"] in {"stale", "partially-stale"}
        or (recorded_snapshot_id and current_snapshot_id and recorded_snapshot_id != current_snapshot_id)
        or freshness["changed_files"]
        or freshness["deleted_files"]
        or freshness["renamed_files"]
    )
    missing_provenance_or_tests = bool(
        recorded_snapshot_id is None
        or current_snapshot_id is None
        or raw_test_ev is None
        or test_freshness["state"] in {"unknown", "not-executed", "skipped", "potentially-affected", "passed-previous"}
        or (handoff_validation is not None and not handoff_validation.get("snapshot_compatible", True))
    )
    if primary_source == "handoff" and not fallback_used:
        warnings.append("recovered from portable handoff package because no local checkpoint was available")
    if freshness["overall_status"] == "unverifiable":
        warnings.append("memory freshness is unverifiable against current workspace snapshot")
    if not chain_validation["valid"] and primary_source == "checkpoint":
        warnings.append("checkpoint chain has validation issues; verify prior checkpoints")

    if compaction["status"] == "insufficient-budget":
        status = "insufficient-budget"
    elif has_blocking_conflict:
        status = "conflict"
    elif replay_safety["requires_confirmation"]:
        status = "approval-required"
    elif snapshot_stale:
        status = "stale"
    elif (
        fallback_used
        or marker_present
        or warnings
        or missing_provenance_or_tests
        or test_freshness["state"] == "failed"
        or source_ranges["counts"]["unresolved"] > 0
        or primary_source == "handoff"
    ):
        status = "partial"
    else:
        status = "ready"

    assert status in RECOVERY_STATUSES
    steps_executed.append({"step": 13, "name": "compute-recovery-status", "status": status})

    # Step 14: Build ordered non-executing resume plan.
    resume_plan: list[dict[str, Any]] = []
    plan_step = 1

    def _add_plan_step(action: str, *, kind: str, requires_confirmation: bool, reason: str, evidence_ref: str | None = None) -> None:
        nonlocal plan_step
        resume_plan.append({
            "step": plan_step,
            "action": redact_secrets(action),
            "kind": kind,
            "auto_execute": False,
            "requires_confirmation": requires_confirmation,
            "reason": redact_secrets(reason),
            "evidence_ref": evidence_ref,
        })
        plan_step += 1

    if marker_present:
        _add_plan_step(
            f"Inspect interrupted write marker {WRITE_MARKER_REL} and confirm checkpoint chain health before future writes.",
            kind="integrity-check",
            requires_confirmation=True,
            reason="leftover write marker indicates an interrupted checkpoint write",
            evidence_ref=WRITE_MARKER_REL,
        )
    if has_blocking_conflict:
        _add_plan_step(
            f"Resolve {reconciliation['summary']['blocking_count'] or len(unresolved_conflict_list)} blocking conflict(s) manually before proceeding.",
            kind="conflict-resolution",
            requires_confirmation=True,
            reason="unresolved error-severity conflicts detected",
            evidence_ref=loaded_checkpoint_id,
        )
    if source_ranges["counts"]["updated"] > 0 or source_ranges["counts"]["unresolved"] > 0:
        _add_plan_step(
            f"Refresh source references ({source_ranges['counts']['updated']} updated, {source_ranges['counts']['unresolved']} unresolved).",
            kind="source-refresh",
            requires_confirmation=False,
            reason="snapshot or rename changes shifted/removed referenced ranges",
            evidence_ref=current_snapshot_id,
        )
    for uncertain_act in replay_safety["unknown_uncertain"]:
        _add_plan_step(
            f"Verify actual completion of '{uncertain_act['description']}' and confirm before retrying.",
            kind="verify-uncertain-action",
            requires_confirmation=True,
            reason=uncertain_act["reason"],
            evidence_ref=uncertain_act["action_id"],
        )
    if test_freshness["state"] in {"failed", "potentially-affected", "passed-previous", "not-executed", "unknown"}:
        _add_plan_step(
            f"Re-run relevant tests (current test freshness: {test_freshness['state']}).",
            kind="test-verification",
            requires_confirmation=False,
            reason=test_freshness["reason"],
            evidence_ref=current_snapshot_id,
        )
    for pending_act in replay_safety["incomplete_pending"]:
        _add_plan_step(
            f"Resume pending action: {pending_act['description']}",
            kind=pending_act["kind"] or "pending-task",
            requires_confirmation=pending_act["requires_confirmation"],
            reason=pending_act["reason"],
            evidence_ref=pending_act["action_id"],
        )
    if next_action and not any(next_action in s["action"] for s in resume_plan):
        _add_plan_step(
            next_action,
            kind="next-action",
            requires_confirmation=status in {"approval-required", "conflict", "insufficient-budget"},
            reason="recorded next action from verified recovery state",
            evidence_ref=loaded_checkpoint_id,
        )
    if compaction["status"] == "insufficient-budget":
        _add_plan_step(
            f"Increase recovery budget above {compaction['required_bytes']} bytes (current effective: {compaction['effective_budget_bytes']} bytes).",
            kind="budget-adjustment",
            requires_confirmation=False,
            reason="mandatory recovery fields exceeded available context budget",
            evidence_ref=loaded_checkpoint_id,
        )

    steps_executed.append({"step": 14, "name": "build-resume-plan", "step_count": len(resume_plan), "auto_executed": False})

    # Step 15: Flag approval requirements.
    approval_requirements: list[dict[str, Any]] = []
    for uncertain_act in replay_safety["unknown_uncertain"]:
        approval_requirements.append({
            "kind": "confirm-uncertain-action",
            "target": uncertain_act["action_id"],
            "action_kind": uncertain_act["kind"],
            "reason": uncertain_act["reason"],
            "required": True,
        })
    if has_blocking_conflict:
        approval_requirements.append({
            "kind": "resolve-blocking-conflict",
            "target": loaded_checkpoint_id or "recovery-state",
            "reason": "unresolved error-severity conflict requires explicit human decision",
            "required": True,
        })
    if handoff_validation is not None and handoff_validation.get("approval_claims_stripped"):
        approval_requirements.append({
            "kind": "fresh-approval-required",
            "target": "handoff_package",
            "reason": "embedded approval claims in handoff package were stripped; fresh authorization required",
            "required": True,
        })
    if scenario == "user-interrupt":
        approval_requirements.append({
            "kind": "confirm-resume-after-interrupt",
            "target": active_state.get("task_id") or "active-task",
            "reason": "previous execution stopped due to user-interrupt",
            "required": True,
        })
    steps_executed.append({
        "step": 15,
        "name": "flag-approval-requirements",
        "count": len(approval_requirements),
    })

    # Build a clean read-only handoff preview when helpful (never writes to disk).
    portable_handoff_preview: dict[str, Any] | None = None
    if primary_source == "checkpoint" and objective and next_action and active_state.get("task_id") and resolved_session_id:
        try:
            portable_handoff_preview = build_portable_handoff(
                mode="failed-worker-recovery" if scenario in {"worker-failed", "previous-agent-unavailable"} else "cross-session",
                source_role="recovery-engine",
                source_platform="local",
                project_id=resolved_project_id,
                session_id=str(resolved_session_id),
                task_id=str(active_state["task_id"]),
                objective=objective,
                completed_work=[a["description"] for a in replay_safety["completed_with_evidence"]],
                pending_work=[a["description"] for a in replay_safety["incomplete_pending"]],
                constraints=constraints,
                file_refs=list(active_state.get("file_refs") or ()),
                symbol_refs=list(active_state.get("symbol_refs") or ()),
                snapshot_id=recorded_snapshot_id,
                blockers=blockers,
                conflicts=unresolved_conflict_list,
                next_action=next_action,
            )
        except RecoveryError:
            portable_handoff_preview = None

    return {
        "status": status,
        "project_id": resolved_project_id,
        "checkpoint_id": loaded_checkpoint_id,
        "session_id": resolved_session_id,
        "interruption_reason": scenario,
        "scenario_profile": scenario_profile,
        "recovery_source": primary_source,
        "fallback_used": fallback_used,
        "skipped_checkpoints": skipped_checkpoints,
        "marker_present": marker_present,
        "marker_detail": marker_detail,
        "auto_executed": False,
        "read_only": True,
        "approval_policy": _approval_policy_snapshot(),
        "steps_executed": steps_executed,
        "freshness": freshness,
        "replay_safety": replay_safety,
        "source_ranges": source_ranges,
        "test_freshness": test_freshness,
        "conflicts": {
            "detected": detected_conflicts,
            "reconciliation": reconciliation,
            "explicit": explicit_conflicts,
        },
        "knowledge_retrieval": knowledge_retrieval,
        "compaction": compaction,
        "handoff_validation": handoff_validation,
        "handoff_preview": portable_handoff_preview,
        "checkpoint_chain_valid": chain_validation["valid"],
        "resume_plan": resume_plan,
        "approval_requirements": approval_requirements,
        "warnings": sorted(set(warnings)),
        "trust": TRUST_LABEL,
        "integrity_note": INTEGRITY_NOTE,
        "schema_version": SCHEMA_VERSION,
    }


def recovery_status(repo_root: Path, *, project_id: str | None = None) -> dict[str, Any]:
    """Return a fast, lightweight, strictly read-only summary of recovery readiness."""
    root = Path(repo_root).resolve()
    cp_store = CheckpointStore(root, project_id=project_id)
    mem_store = MemoryStore(root, project_id=cp_store.project_id)
    latest = cp_store.load_latest_valid()
    mem_status = mem_store.status()
    warnings = sorted(set(list(latest.get("warnings") or ()) + list(mem_status.get("warnings") or ())))

    if latest["status"] == "missing-checkpoint":
        status = "missing-checkpoint"
    elif latest["status"] in {"corrupted-checkpoint", "incompatible-checkpoint"}:
        status = latest["status"]
    elif latest.get("fallback_used") or latest.get("marker_present") or mem_status["status"] != "ready":
        status = "partial"
    else:
        status = "ready"

    cp_doc = latest.get("checkpoint") if isinstance(latest.get("checkpoint"), dict) else None
    return {
        "status": status,
        "project_id": cp_store.project_id,
        "schema_version": SCHEMA_VERSION,
        "latest_checkpoint_id": latest.get("checkpoint_id"),
        "latest_task_id": cp_doc.get("task_id") if cp_doc else None,
        "latest_snapshot_id": cp_doc.get("snapshot_id") if cp_doc else None,
        "fallback_used": bool(latest.get("fallback_used")),
        "marker_present": bool(latest.get("marker_present")),
        "skipped_checkpoint_count": len(latest.get("skipped") or ()),
        "memory_status": mem_status["status"],
        "session_count": mem_status["session_count"],
        "archived_count": mem_status["archived_count"],
        "total_memory_records": mem_status["total_records"],
        "warnings": warnings,
        "read_only": True,
        "trust": TRUST_LABEL,
        "integrity_note": INTEGRITY_NOTE,
    }


def validate_recovery_state(repo_root: Path, *, project_id: str | None = None) -> dict[str, Any]:
    """Validate checkpoint chain, memory store, and write markers strictly read-only."""
    root = Path(repo_root).resolve()
    cp_store = CheckpointStore(root, project_id=project_id)
    mem_store = MemoryStore(root, project_id=cp_store.project_id)
    cp_val = cp_store.validate_chain()
    mem_val = mem_store.validate_memory()

    issues = list(cp_val.get("issues") or ()) + list(mem_val.get("issues") or ())
    warnings = sorted(set(list(cp_val.get("warnings") or ()) + list(mem_val.get("warnings") or ())))
    valid = bool(cp_val["valid"] and mem_val["valid"])

    if valid:
        status = "ready"
    elif "incompatible-checkpoint" in {cp_val["status"], mem_val["status"]}:
        status = "incompatible-checkpoint"
    elif "corrupted-checkpoint" in {cp_val["status"], mem_val["status"]}:
        status = "corrupted-checkpoint"
    else:
        status = "conflict"

    return {
        "status": status,
        "valid": valid,
        "project_id": cp_store.project_id,
        "checkpoint_validation": cp_val,
        "memory_validation": mem_val,
        "marker_present": bool(cp_val.get("marker_present")),
        "marker_detail": cp_val.get("marker_detail"),
        "issues": issues,
        "warnings": warnings,
        "read_only": True,
        "trust": TRUST_LABEL,
        "integrity_note": INTEGRITY_NOTE,
    }


__all__ = [
    "CONSEQUENTIAL_ACTION_KINDS",
    "INTERRUPTION_SCENARIOS",
    "classify_replay_safety",
    "plan_recovery",
    "recovery_status",
    "validate_recovery_state",
]
