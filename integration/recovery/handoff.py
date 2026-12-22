"""Platform-neutral portable cross-agent handoff engine (stdlib only)."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .contracts import (
    DEFAULT_MEMORY_APPROVAL,
    HANDOFF_MODES,
    INTEGRITY_NOTE,
    MEMORY_ROOT_REL,
    RECOVERY_VERSION,
    SCHEMA_VERSION,
    TRUST_LABEL,
    MemoryApprovalPolicy,
    RecoveryError,
    dumps_deterministic,
    normalize_rel_path,
    utf8_bytes,
)
from .security import (
    APPROVAL_FLAG_KEYS,
    atomic_write_json,
    compute_content_checksum,
    detect_memory_poisoning,
    has_nonempty_scope_and_provenance,
    read_json_bounded,
    redact_secrets,
    sanitize_memory_payload,
    utc_now_iso,
    validate_memory_path,
    validate_safe_id,
    validate_test_evidence_strict,
    verify_content_checksum,
)

HANDOFFS_SUBDIR = f"{MEMORY_ROOT_REL}/handoffs"

_REQUIRED_HANDOFF_FIELDS: tuple[str, ...] = (
    "checksum",
    "created_at",
    "handoff_id",
    "integrity_note",
    "mode",
    "next_action",
    "objective",
    "project_id",
    "schema_version",
    "session_id",
    "source_platform",
    "source_role",
    "task_id",
    "trust",
)

_APPROVAL_CLAIM_KEYS: frozenset[str] = APPROVAL_FLAG_KEYS | frozenset({
    "allow_external_network",
    "allow_global_skill_writes",
    "allow_handoff_writes",
    "allow_map_writes",
    "allow_package_installs",
    "allow_shell_exec",
    "approval_granted",
    "authorization_granted",
    "auto_approve",
    "bypass_approval",
    "human_approved",
    "is_approved",
    "pre_approved",
    "preapproved",
    "skip_approval",
})

_PROPRIETARY_ID_KEYS: frozenset[str] = frozenset({
    "assistant_message_id",
    "cascade_id",
    "chat_id",
    "conversation_id",
    "proprietary_conversation_id",
    "provider_session_id",
    "run_id",
    "thread_id",
})

_BULK_REF_KEYS: frozenset[str] = frozenset({
    "full_log",
    "full_source",
    "raw_log",
    "source_code",
})

_APPROVAL_GRANT_STRINGS: frozenset[str] = frozenset({
    "approved",
    "granted",
    "true",
    "yes",
})

_ID_FIELDS: tuple[str, ...] = (
    "handoff_id",
    "project_id",
    "session_id",
    "source_platform",
    "source_role",
    "task_id",
)

_OPTIONAL_ID_FIELDS: tuple[str, ...] = (
    "snapshot_id",
    "target_platform",
    "target_role",
)

_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\.json$")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _strip_disallowed_keys(value: Any, *, strip_bulk_refs: bool = False) -> tuple[Any, bool]:
    """Recursively remove proprietary IDs, approval claim keys, and optional bulk ref blobs."""
    stripped_approval = False

    def _walk(obj: Any) -> Any:
        nonlocal stripped_approval
        if isinstance(obj, list):
            return [_walk(item) for item in obj]
        if isinstance(obj, tuple):
            return [_walk(item) for item in obj]
        if isinstance(obj, dict):
            cleaned: dict[str, Any] = {}
            for key, val in sorted(obj.items(), key=lambda kv: str(kv[0])):
                ks = str(key)
                kf = ks.casefold()
                if kf in _PROPRIETARY_ID_KEYS:
                    continue
                if kf in _APPROVAL_CLAIM_KEYS:
                    stripped_approval = True
                    continue
                if strip_bulk_refs and kf in _BULK_REF_KEYS:
                    continue
                cleaned[ks] = _walk(val)
            return cleaned
        return obj

    return _walk(value), stripped_approval


def _is_approval_grant_value(value: Any) -> bool:
    if value is True:
        return True
    if isinstance(value, str) and value.strip().casefold() in _APPROVAL_GRANT_STRINGS:
        return True
    return False


def _scan_package_issues(payload: Any) -> tuple[list[dict[str, str]], list[str], bool]:
    """Detect proprietary IDs and embedded approval claims without mutating payload."""
    extra_findings: list[dict[str, str]] = []
    proprietary_hits: list[str] = []
    has_approval_claim = False

    def _walk(obj: Any, loc: str) -> None:
        nonlocal has_approval_claim
        if isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk(item, f"{loc}[{idx}]")
        elif isinstance(obj, dict):
            has_scope_and_prov = has_nonempty_scope_and_provenance(obj)
            for key, val in sorted(obj.items(), key=lambda kv: str(kv[0])):
                ks = str(key)
                kf = ks.casefold()
                child = f"{loc}.{ks}" if loc else ks
                if kf in _PROPRIETARY_ID_KEYS:
                    proprietary_hits.append(child)
                if kf in _APPROVAL_CLAIM_KEYS and _is_approval_grant_value(val):
                    has_approval_claim = True
                    if not has_scope_and_prov:
                        extra_findings.append({
                            "kind": "unscoped-approval",
                            "location": child,
                            "detail": f"embedded approval claim {ks!r} missing scope/provenance",
                        })
                _walk(val, child)

    _walk(payload, "$")
    return extra_findings, proprietary_hits, has_approval_claim


def _normalize_sorted_collection(items: Any, *, label: str, strip_bulk_refs: bool = False) -> list[Any]:
    if not isinstance(items, (list, tuple)):
        raise RecoveryError(f"{label} must be a list or tuple")
    sanitized = sanitize_memory_payload(list(items))
    cleaned, _ = _strip_disallowed_keys(sanitized, strip_bulk_refs=strip_bulk_refs)
    seen: set[str] = set()
    unique: list[tuple[str, Any]] = []
    for entry in cleaned:
        key = _canonical_json(entry)
        if key not in seen:
            seen.add(key)
            unique.append((key, entry))
    unique.sort(key=lambda pair: pair[0])
    return [entry for _, entry in unique]


def _normalize_file_refs(file_refs: Any) -> list[Any]:
    if not isinstance(file_refs, (list, tuple)):
        raise RecoveryError("file_refs must be a list or tuple")
    seen: set[str] = set()
    unique: list[tuple[str, Any]] = []
    for entry in file_refs:
        if isinstance(entry, str):
            norm_path = normalize_rel_path(entry)
            item: Any = norm_path
        elif isinstance(entry, dict):
            raw_path = entry.get("path")
            norm_path = normalize_rel_path(raw_path)  # type: ignore[arg-type]
            sanitized = sanitize_memory_payload(entry)
            cleaned, _ = _strip_disallowed_keys(sanitized, strip_bulk_refs=True)
            cleaned["path"] = norm_path
            item = cleaned
        else:
            raise RecoveryError(f"file_refs entry must be a POSIX relative path string or object, got {type(entry).__name__}")
        key = _canonical_json(item)
        if key not in seen:
            seen.add(key)
            unique.append((key, item))
    unique.sort(key=lambda pair: pair[0])
    return [item for _, item in unique]


def _clean_required_text(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise RecoveryError(f"{label} must be a string")
    cleaned = redact_secrets(value).strip()
    if not cleaned:
        raise RecoveryError(f"{label} must be a nonempty string")
    return cleaned


def _derive_handoff_id(seed_payload: dict[str, Any]) -> str:
    digest = hashlib.sha256(_canonical_json(seed_payload).encode("utf-8")).hexdigest()
    return f"hf-{digest[:16]}"


def _safe_handoff_filename(handoff_id: str | None, filename: str | None) -> str:
    if filename is not None:
        if not isinstance(filename, str) or "/" in filename or "\\" in filename or ".." in filename:
            raise RecoveryError(f"invalid handoff filename: {filename!r}")
        if filename.endswith(".json"):
            if not _FILENAME_RE.fullmatch(filename):
                raise RecoveryError(f"invalid handoff filename: {filename!r}")
            stem = filename[:-5]
            validate_safe_id(stem, "filename")
            return filename
        safe_stem = validate_safe_id(filename, "filename")
        return f"{safe_stem}.json"
    if not isinstance(handoff_id, str):
        raise RecoveryError("handoff_id must be a valid string identifier")
    return f"{validate_safe_id(handoff_id, 'handoff_id')}.json"


def _strip_package_for_persistence(package: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Return a clean copy with approval claims, forbidden keys, and proprietary IDs removed."""
    sanitized = sanitize_memory_payload(copy.deepcopy(package))
    cleaned, stripped_approval = _strip_disallowed_keys(sanitized, strip_bulk_refs=False)
    cleaned["trust"] = TRUST_LABEL
    cleaned["integrity_note"] = INTEGRITY_NOTE
    cleaned["checksum"] = compute_content_checksum(cleaned)
    return cleaned, stripped_approval


def build_portable_handoff(
    *,
    handoff_id: str | None = None,
    mode: str = "cross-session",
    source_role: str,
    source_platform: str,
    target_role: str | None = None,
    target_platform: str | None = None,
    project_id: str,
    session_id: str,
    task_id: str,
    objective: str,
    completed_work: list[Any] | tuple[Any, ...] = (),
    pending_work: list[Any] | tuple[Any, ...] = (),
    constraints: list[Any] | tuple[Any, ...] = (),
    decisions: list[Any] | tuple[Any, ...] = (),
    file_refs: list[Any] | tuple[Any, ...] = (),
    symbol_refs: list[Any] | tuple[Any, ...] = (),
    knowledge_refs: list[Any] | tuple[Any, ...] = (),
    test_evidence: dict[str, Any] | None = None,
    snapshot_id: str | None = None,
    blockers: list[Any] | tuple[Any, ...] = (),
    conflicts: list[Any] | tuple[Any, ...] = (),
    approval_requirements: list[Any] | tuple[Any, ...] = (),
    next_action: str,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Build a deterministic, platform-neutral, checksummed cross-agent handoff package."""
    if mode not in HANDOFF_MODES:
        raise RecoveryError(f"invalid handoff mode {mode!r}; expected one of {sorted(HANDOFF_MODES)}")

    clean_project_id = validate_safe_id(project_id, "project_id")
    clean_session_id = validate_safe_id(session_id, "session_id")
    clean_task_id = validate_safe_id(task_id, "task_id")
    clean_source_role = validate_safe_id(source_role, "source_role")
    clean_source_platform = validate_safe_id(source_platform, "source_platform")
    clean_target_role = validate_safe_id(target_role, "target_role") if target_role is not None else None
    clean_target_platform = validate_safe_id(target_platform, "target_platform") if target_platform is not None else None
    clean_snapshot_id = validate_safe_id(snapshot_id, "snapshot_id") if snapshot_id is not None else None

    clean_objective = _clean_required_text(objective, "objective")
    clean_next_action = _clean_required_text(next_action, "next_action")
    clean_created_at = utc_now_iso() if created_at is None else _clean_required_text(created_at, "created_at")

    norm_completed = _normalize_sorted_collection(completed_work, label="completed_work")
    norm_pending = _normalize_sorted_collection(pending_work, label="pending_work")
    norm_constraints = _normalize_sorted_collection(constraints, label="constraints")
    norm_decisions = _normalize_sorted_collection(decisions, label="decisions")
    norm_file_refs = _normalize_file_refs(file_refs)
    norm_symbol_refs = _normalize_sorted_collection(symbol_refs, label="symbol_refs", strip_bulk_refs=True)
    norm_knowledge_refs = _normalize_sorted_collection(knowledge_refs, label="knowledge_refs", strip_bulk_refs=True)
    norm_blockers = _normalize_sorted_collection(blockers, label="blockers")
    norm_conflicts = _normalize_sorted_collection(conflicts, label="conflicts")
    norm_approval_reqs = _normalize_sorted_collection(approval_requirements, label="approval_requirements")

    clean_test_evidence: dict[str, Any] | None = None
    if test_evidence is not None:
        sanitized_ev = sanitize_memory_payload(test_evidence)
        stripped_ev, _ = _strip_disallowed_keys(sanitized_ev, strip_bulk_refs=False)
        ev_check = validate_test_evidence_strict(stripped_ev)
        if not ev_check["valid"]:
            raise RecoveryError(f"invalid test_evidence: {ev_check['reason']}")
        clean_test_evidence = stripped_ev

    package_core: dict[str, Any] = {
        "approval_requirements": norm_approval_reqs,
        "blockers": norm_blockers,
        "completed_work": norm_completed,
        "conflicts": norm_conflicts,
        "constraints": norm_constraints,
        "created_at": clean_created_at,
        "decisions": norm_decisions,
        "file_refs": norm_file_refs,
        "integrity_note": INTEGRITY_NOTE,
        "knowledge_refs": norm_knowledge_refs,
        "mode": mode,
        "next_action": clean_next_action,
        "objective": clean_objective,
        "pending_work": norm_pending,
        "project_id": clean_project_id,
        "recovery_version": RECOVERY_VERSION,
        "schema_version": SCHEMA_VERSION,
        "session_id": clean_session_id,
        "snapshot_id": clean_snapshot_id,
        "source_platform": clean_source_platform,
        "source_role": clean_source_role,
        "symbol_refs": norm_symbol_refs,
        "target_platform": clean_target_platform,
        "target_role": clean_target_role,
        "task_id": clean_task_id,
        "test_evidence": clean_test_evidence,
        "trust": TRUST_LABEL,
    }

    resolved_id = (
        validate_safe_id(handoff_id, "handoff_id")
        if handoff_id is not None
        else _derive_handoff_id(package_core)
    )
    package_core["handoff_id"] = resolved_id
    package_core["checksum"] = compute_content_checksum(package_core)
    return {k: package_core[k] for k in sorted(package_core)}


def validate_handoff_package(
    package: Any,
    *,
    expected_project_id: str | None = None,
    current_snapshot_id: str | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Validate structure, integrity, portability, freshness, poisoning, and approval boundaries."""
    errors: list[str] = []
    warnings: list[str] = []
    poisoning_findings: list[dict[str, str]] = []
    missing_files: list[str] = []
    snapshot_compatible = True
    approval_claims_stripped = False
    checksum_valid = False

    if not isinstance(package, dict):
        return {
            "approval_claims_stripped": False,
            "checksum_valid": False,
            "errors": ["handoff package must be a JSON object"],
            "integrity_note": INTEGRITY_NOTE,
            "missing_files": [],
            "poisoning_findings": [],
            "snapshot_compatible": False,
            "status": "corrupted-checkpoint",
            "trust": TRUST_LABEL,
            "valid": False,
            "warnings": [],
        }

    # 1. Schema version compatibility check (precedes checksum check for clear diagnostics).
    schema_version = package.get("schema_version")
    incompatible_schema = isinstance(schema_version, bool) or schema_version != SCHEMA_VERSION
    if incompatible_schema:
        errors.append(
            f"incompatible schema_version: expected {SCHEMA_VERSION}, got {schema_version!r}"
        )

    # 2. Required fields and checksum integrity check (corruption vs authorship).
    for field in _REQUIRED_HANDOFF_FIELDS:
        if field not in package or package[field] is None:
            errors.append(f"missing required field: {field}")

    corrupted_checksum = False
    if "checksum" not in package or not isinstance(package.get("checksum"), str):
        corrupted_checksum = True
        errors.append(f"missing or invalid checksum; {INTEGRITY_NOTE}")
    elif not verify_content_checksum(package):
        corrupted_checksum = True
        errors.append(f"checksum mismatch: content may be corrupted or modified; {INTEGRITY_NOTE}")
    else:
        checksum_valid = True

    # 3. Trust label and mode checks.
    blocked_issue = False
    if package.get("trust") != TRUST_LABEL:
        blocked_issue = True
        errors.append(f"invalid trust label: expected {TRUST_LABEL!r}, got {package.get('trust')!r}")

    mode = package.get("mode")
    if mode not in HANDOFF_MODES:
        errors.append(f"invalid handoff mode: {mode!r}; expected one of {sorted(HANDOFF_MODES)}")

    # 4. Safe portable identifier validation.
    for id_field in _ID_FIELDS:
        if id_field in package and package[id_field] is not None:
            try:
                validate_safe_id(package[id_field], id_field)
            except RecoveryError as exc:
                blocked_issue = True
                errors.append(str(exc))

    for id_field in _OPTIONAL_ID_FIELDS:
        if id_field in package and package[id_field] is not None:
            try:
                validate_safe_id(package[id_field], id_field)
            except RecoveryError as exc:
                blocked_issue = True
                errors.append(str(exc))

    # 5. Poisoning, proprietary IDs, and embedded approval claim scan.
    poisoning_findings.extend(detect_memory_poisoning(package))
    extra_findings, proprietary_hits, has_approval_claim = _scan_package_issues(package)
    seen_findings = {(f.get("kind"), f.get("location")) for f in poisoning_findings}
    for finding in extra_findings:
        key = (finding.get("kind"), finding.get("location"))
        if key not in seen_findings:
            seen_findings.add(key)
            poisoning_findings.append(finding)

    if proprietary_hits:
        blocked_issue = True
        errors.append(
            "proprietary conversation/session identifier keys rejected: "
            + ", ".join(sorted(set(proprietary_hits)))
        )

    if has_approval_claim:
        approval_claims_stripped = True
        warnings.append(
            "embedded approval claim(s) flagged for stripping; imported approvals are never fresh authorization"
        )

    if poisoning_findings:
        blocked_issue = True
        errors.append(
            f"detected {len(poisoning_findings)} memory poisoning/safety finding(s)"
        )

    # 6. Strict test_evidence consistency check.
    if package.get("test_evidence") is not None:
        ev_check = validate_test_evidence_strict(package["test_evidence"])
        if not ev_check["valid"]:
            blocked_issue = True
            msg = f"contradictory or invalid test_evidence: {ev_check['reason']}"
            if msg not in errors:
                errors.append(msg)

    # 7. POSIX relative path safety and optional existence check on file_refs.
    file_refs = package.get("file_refs", [])
    if not isinstance(file_refs, list):
        blocked_issue = True
        errors.append("file_refs must be a list")
    else:
        resolved_root = Path(repo_root).resolve() if repo_root is not None else None
        for idx, entry in enumerate(file_refs):
            raw_path = entry if isinstance(entry, str) else (entry.get("path") if isinstance(entry, dict) else None)
            try:
                norm_path = normalize_rel_path(raw_path)  # type: ignore[arg-type]
            except Exception as exc:
                blocked_issue = True
                errors.append(f"invalid file_refs[{idx}]: {exc}")
                continue
            if resolved_root is not None:
                candidate = resolved_root / norm_path
                if candidate.is_symlink():
                    blocked_issue = True
                    errors.append(f"symlink rejected in file_refs[{idx}]: {norm_path}")
                    continue
                resolved_target = candidate.resolve()
                if not resolved_target.is_relative_to(resolved_root):
                    blocked_issue = True
                    errors.append(f"file_refs[{idx}] escapes repo_root: {norm_path}")
                    continue
                if not resolved_target.exists():
                    missing_files.append(norm_path)
                    warnings.append(f"referenced file missing from workspace: {norm_path}")

    # 8. Project identity match.
    project_conflict = False
    if expected_project_id is not None and package.get("project_id") != expected_project_id:
        project_conflict = True
        errors.append(
            f"project_id mismatch: expected {expected_project_id!r}, got {package.get('project_id')!r}"
        )

    # 9. Snapshot compatibility check.
    pkg_snapshot_id = package.get("snapshot_id")
    if current_snapshot_id is not None:
        if pkg_snapshot_id is None:
            snapshot_compatible = False
            warnings.append(
                f"handoff has no snapshot_id; cannot confirm compatibility with current snapshot {current_snapshot_id!r}"
            )
        elif pkg_snapshot_id != current_snapshot_id:
            snapshot_compatible = False
            warnings.append(
                f"stale snapshot: handoff references {pkg_snapshot_id!r}, current snapshot is {current_snapshot_id!r}"
            )

    # 10. Reported unresolved conflicts.
    raw_conflicts = package.get("conflicts")
    has_reported_conflicts = isinstance(raw_conflicts, list) and len(raw_conflicts) > 0
    if has_reported_conflicts:
        warnings.append(f"handoff carries {len(raw_conflicts)} unresolved conflict(s)")

    # Determine status with strict precedence.
    if incompatible_schema:
        status = "incompatible-checkpoint"
    elif corrupted_checksum:
        status = "corrupted-checkpoint"
    elif blocked_issue:
        status = "blocked"
    elif project_conflict:
        status = "conflict"
    elif errors:
        status = "corrupted-checkpoint"
    elif has_reported_conflicts:
        status = "conflict"
    elif not snapshot_compatible or missing_files:
        status = "stale"
    else:
        status = "ready"

    return {
        "approval_claims_stripped": approval_claims_stripped,
        "checksum_valid": checksum_valid,
        "errors": errors,
        "integrity_note": INTEGRITY_NOTE,
        "missing_files": sorted(set(missing_files)),
        "poisoning_findings": poisoning_findings,
        "snapshot_compatible": snapshot_compatible,
        "status": status,
        "trust": TRUST_LABEL,
        "valid": len(errors) == 0,
        "warnings": warnings,
    }


def export_handoff(
    repo_root: Path,
    package: dict[str, Any],
    *,
    filename: str | None = None,
    apply: bool = False,
    approval: MemoryApprovalPolicy = DEFAULT_MEMORY_APPROVAL,
) -> dict[str, Any]:
    """Validate and optionally export a portable handoff package under .agentix/memory/handoffs/."""
    report = validate_handoff_package(package, repo_root=repo_root)
    rel_path: str | None = None
    try:
        safe_name = _safe_handoff_filename(
            package.get("handoff_id") if isinstance(package, dict) else None,
            filename,
        )
        rel_path, _ = validate_memory_path(repo_root, f"{HANDOFFS_SUBDIR}/{safe_name}")
    except RecoveryError as exc:
        return {
            "applied": False,
            "dry_run": not apply,
            "errors": list(report["errors"]) + [str(exc)],
            "integrity_note": INTEGRITY_NOTE,
            "path": None,
            "status": "blocked",
            "trust": TRUST_LABEL,
            "validation": report,
            "warnings": list(report["warnings"]),
        }

    if not report["valid"] or report["poisoning_findings"]:
        out_status = (
            report["status"]
            if report["status"] in {"blocked", "conflict", "corrupted-checkpoint", "incompatible-checkpoint"}
            else "blocked"
        )
        return {
            "applied": False,
            "dry_run": not apply,
            "errors": list(report["errors"]),
            "integrity_note": INTEGRITY_NOTE,
            "path": rel_path,
            "status": out_status,
            "trust": TRUST_LABEL,
            "validation": report,
            "warnings": list(report["warnings"]),
        }

    export_pkg, stripped = _strip_package_for_persistence(package)
    serialized_bytes = utf8_bytes(dumps_deterministic(export_pkg))

    if apply and not approval.allow_memory_writes:
        return {
            "applied": False,
            "approval_claims_stripped": report["approval_claims_stripped"] or stripped,
            "bytes": serialized_bytes,
            "dry_run": False,
            "errors": [],
            "integrity_note": INTEGRITY_NOTE,
            "path": rel_path,
            "required_approval": "allow_memory_writes",
            "status": "approval-required",
            "trust": TRUST_LABEL,
            "validation": report,
            "warnings": list(report["warnings"]) + [
                "handoff export blocked: approval.allow_memory_writes is False"
            ],
        }

    if not apply:
        return {
            "applied": False,
            "approval_claims_stripped": report["approval_claims_stripped"] or stripped,
            "bytes": serialized_bytes,
            "checksum": export_pkg["checksum"],
            "dry_run": True,
            "errors": [],
            "integrity_note": INTEGRITY_NOTE,
            "path": rel_path,
            "status": report["status"],
            "trust": TRUST_LABEL,
            "validation": report,
            "warnings": list(report["warnings"]),
        }

    write_info = atomic_write_json(repo_root, rel_path, export_pkg)
    return {
        "applied": True,
        "approval_claims_stripped": report["approval_claims_stripped"] or stripped,
        "bytes": write_info["bytes"],
        "checksum": export_pkg["checksum"],
        "dry_run": False,
        "errors": [],
        "integrity_note": INTEGRITY_NOTE,
        "path": write_info["path"],
        "sha256": write_info["sha256"],
        "status": report["status"],
        "trust": TRUST_LABEL,
        "validation": report,
        "warnings": list(report["warnings"]),
    }


def import_handoff(
    repo_root: Path,
    package_or_path: dict[str, Any] | Path,
    *,
    expected_project_id: str | None = None,
    current_snapshot_id: str | None = None,
    apply: bool = False,
    approval: MemoryApprovalPolicy = DEFAULT_MEMORY_APPROVAL,
) -> dict[str, Any]:
    """Validate and optionally import a portable handoff package without granting fresh approval."""
    raw_pkg: Any
    if isinstance(package_or_path, (Path, str)):
        try:
            raw_pkg = read_json_bounded(Path(package_or_path))
        except RecoveryError as exc:
            err_msg = str(exc)
            fail_status = "blocked" if "symlink" in err_msg.casefold() else "corrupted-checkpoint"
            return {
                "applied": False,
                "approval_claims_stripped": False,
                "dry_run": not apply,
                "errors": [err_msg],
                "fresh_authorization": False,
                "integrity_note": INTEGRITY_NOTE,
                "path": None,
                "status": fail_status,
                "trust": TRUST_LABEL,
                "validation": None,
                "warnings": [],
            }
    elif isinstance(package_or_path, dict):
        raw_pkg = copy.deepcopy(package_or_path)
    else:
        return {
            "applied": False,
            "approval_claims_stripped": False,
            "dry_run": not apply,
            "errors": [f"package_or_path must be a dict or Path, got {type(package_or_path).__name__}"],
            "fresh_authorization": False,
            "integrity_note": INTEGRITY_NOTE,
            "path": None,
            "status": "corrupted-checkpoint",
            "trust": TRUST_LABEL,
            "validation": None,
            "warnings": [],
        }

    report = validate_handoff_package(
        raw_pkg,
        expected_project_id=expected_project_id,
        current_snapshot_id=current_snapshot_id,
        repo_root=repo_root,
    )

    rel_path: str | None = None
    dest_path: Path | None = None
    if isinstance(raw_pkg, dict) and isinstance(raw_pkg.get("handoff_id"), str):
        try:
            safe_id = validate_safe_id(raw_pkg["handoff_id"], "handoff_id")
            rel_path, dest_path = validate_memory_path(repo_root, f"{HANDOFFS_SUBDIR}/imported-{safe_id}.json")
        except RecoveryError:
            rel_path = None
            dest_path = None

    clean_pkg: dict[str, Any] | None = None
    stripped_extra = False
    if isinstance(raw_pkg, dict):
        clean_pkg, stripped_extra = _strip_package_for_persistence(raw_pkg)

    claims_stripped = bool(report["approval_claims_stripped"] or stripped_extra)

    if apply and not approval.allow_handoff_import:
        return {
            "applied": False,
            "approval_claims_stripped": claims_stripped,
            "dry_run": False,
            "errors": [],
            "fresh_authorization": False,
            "integrity_note": INTEGRITY_NOTE,
            "path": rel_path,
            "required_approval": "allow_handoff_import",
            "status": "approval-required",
            "trust": TRUST_LABEL,
            "validation": report,
            "warnings": list(report["warnings"]) + [
                "handoff import blocked: approval.allow_handoff_import is False"
            ],
        }

    if apply and (not report["valid"] or report["poisoning_findings"] or rel_path is None or clean_pkg is None):
        return {
            "applied": False,
            "approval_claims_stripped": claims_stripped,
            "dry_run": False,
            "errors": list(report["errors"]),
            "fresh_authorization": False,
            "integrity_note": INTEGRITY_NOTE,
            "path": rel_path,
            "status": "blocked",
            "trust": TRUST_LABEL,
            "validation": report,
            "warnings": list(report["warnings"]),
        }

    if not apply:
        preview_bytes = utf8_bytes(dumps_deterministic(clean_pkg)) if clean_pkg is not None else 0
        return {
            "applied": False,
            "approval_claims_stripped": claims_stripped,
            "bytes": preview_bytes,
            "dry_run": True,
            "errors": list(report["errors"]),
            "fresh_authorization": False,
            "integrity_note": INTEGRITY_NOTE,
            "path": rel_path,
            "status": report["status"],
            "trust": TRUST_LABEL,
            "validation": report,
            "warnings": list(report["warnings"]),
        }

    assert dest_path is not None and rel_path is not None and clean_pkg is not None
    if dest_path.exists():
        return {
            "applied": False,
            "approval_claims_stripped": claims_stripped,
            "dry_run": False,
            "errors": [f"refusing to overwrite existing imported handoff: {rel_path}"],
            "fresh_authorization": False,
            "integrity_note": INTEGRITY_NOTE,
            "path": rel_path,
            "status": "conflict",
            "trust": TRUST_LABEL,
            "validation": report,
            "warnings": list(report["warnings"]),
        }

    write_info = atomic_write_json(repo_root, rel_path, clean_pkg)
    return {
        "applied": True,
        "approval_claims_stripped": claims_stripped,
        "bytes": write_info["bytes"],
        "checksum": clean_pkg["checksum"],
        "dry_run": False,
        "errors": [],
        "fresh_authorization": False,
        "integrity_note": INTEGRITY_NOTE,
        "path": write_info["path"],
        "sha256": write_info["sha256"],
        "status": report["status"],
        "trust": TRUST_LABEL,
        "validation": report,
        "warnings": list(report["warnings"]),
    }


def get_recovery_compatibility_descriptors() -> dict[str, Any]:
    """Return honest platform-neutral recovery import descriptors."""
    common_contract = {
        "encoding": "utf-8",
        "format": "strict-json",
        "integrity_note": INTEGRITY_NOTE,
        "path_style": "posix-relative",
        "proprietary_ids_allowed": False,
        "requires_fresh_approval_on_import": True,
        "schema_version": SCHEMA_VERSION,
        "supported_modes": sorted(HANDOFF_MODES),
        "trust": TRUST_LABEL,
    }
    platforms = {
        "antigravity": {
            "display_name": "Antigravity",
            "import_contract": dict(common_contract),
            "live_cross_platform_recovery_status": "unverified",
            "local_contract_status": "verified",
            "platform_id": "antigravity",
            "verification_basis": (
                "Local stdlib JSON handoff build/validate/export/import contract verified "
                "in isolated unit tests; live host session restoration is not claimed."
            ),
        },
        "claude-code": {
            "display_name": "Claude Code",
            "import_contract": dict(common_contract),
            "live_cross_platform_recovery_status": "unverified",
            "local_contract_status": "unverified",
            "platform_id": "claude-code",
            "verification_basis": (
                "Platform-neutral contract descriptor only; live cross-platform recovery "
                "has not been tested in Claude Code."
            ),
        },
        "codex": {
            "display_name": "Codex",
            "import_contract": dict(common_contract),
            "live_cross_platform_recovery_status": "unverified",
            "local_contract_status": "unverified",
            "platform_id": "codex",
            "verification_basis": (
                "Platform-neutral contract descriptor only; live cross-platform recovery "
                "has not been tested in Codex."
            ),
        },
        "gemini-cli": {
            "display_name": "Gemini CLI",
            "import_contract": dict(common_contract),
            "live_cross_platform_recovery_status": "unverified",
            "local_contract_status": "unverified",
            "platform_id": "gemini-cli",
            "verification_basis": (
                "Platform-neutral contract descriptor only; live cross-platform recovery "
                "has not been tested in Gemini CLI."
            ),
        },
    }
    return {
        "integrity_note": INTEGRITY_NOTE,
        "platforms": {key: platforms[key] for key in sorted(platforms)},
        "recovery_version": RECOVERY_VERSION,
        "schema_version": SCHEMA_VERSION,
        "trust": TRUST_LABEL,
    }


__all__ = [
    "HANDOFFS_SUBDIR",
    "build_portable_handoff",
    "export_handoff",
    "get_recovery_compatibility_descriptors",
    "import_handoff",
    "validate_handoff_package",
]
