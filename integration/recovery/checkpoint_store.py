"""Persistent, integrity-checked, chain-validated checkpoint store for Phase 5 Context Recovery (stdlib only)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover — non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from .contracts import (
    DEFAULT_MEMORY_APPROVAL,
    INTEGRITY_NOTE,
    MEMORY_ROOT_REL,
    SCHEMA_VERSION,
    MemoryApprovalPolicy,
    RecoveryError,
)
from .security import (
    atomic_write_json,
    compute_content_checksum,
    detect_memory_poisoning,
    read_json_bounded,
    sanitize_memory_payload,
    utc_now_iso,
    validate_memory_path,
    validate_safe_id,
    validate_test_evidence_strict,
    verify_content_checksum,
)

CHECKPOINTS_DIR_REL = f"{MEMORY_ROOT_REL}/checkpoints"
WRITE_MARKER_REL = f"{CHECKPOINTS_DIR_REL}/.write-in-progress.json"
LOCK_FILE_REL = f"{CHECKPOINTS_DIR_REL}/.lock"

_SEQ_RE = re.compile(r"^cp-(\d+)-")
_RESOLVED_STATUSES = frozenset({"resolved", "closed", "done", "completed", "verified"})
_UNRESOLVED_DECISION_STATUSES = frozenset({"open", "unresolved", "pending", "proposed", "needs-approval", "blocked"})

_SEMANTIC_FIELDS = (
    "project_id",
    "session_id",
    "task_id",
    "workflow_stage",
    "snapshot_id",
    "objective",
    "completed_work",
    "pending_work",
    "constraints",
    "decisions",
    "file_refs",
    "symbol_refs",
    "test_evidence",
    "blockers",
    "approval_state",
    "next_action",
    "pinned",
)


def _derive_project_id(repo_root: Path) -> str:
    resolved = repo_root.resolve()
    raw_name = resolved.name or "project"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", raw_name).strip(".-") or "project"
    slug = slug[:48]
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
    return validate_safe_id(f"{slug}-{digest}", "project_id")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _compute_state_hash(checkpoint_fields: dict[str, Any]) -> str:
    semantic = {k: checkpoint_fields.get(k) for k in _SEMANTIC_FIELDS}
    return hashlib.sha256(_canonical_json(semantic).encode("utf-8")).hexdigest()


def _has_unresolved_blockers(blockers: Any) -> bool:
    if isinstance(blockers, str):
        return bool(blockers.strip())
    if isinstance(blockers, dict):
        if not blockers:
            return False
        if blockers.get("resolved") is True:
            return False
        return str(blockers.get("status", "open")).strip().lower() not in _RESOLVED_STATUSES
    if isinstance(blockers, list):
        for item in blockers:
            if isinstance(item, str) and item.strip():
                return True
            if isinstance(item, dict):
                if item.get("resolved") is True:
                    continue
                if str(item.get("status", "open")).strip().lower() not in _RESOLVED_STATUSES:
                    return True
    return False


def _has_unresolved_decisions(decisions: Any) -> bool:
    if isinstance(decisions, dict):
        if not decisions:
            return False
        if decisions.get("resolved") is False:
            return True
        return str(decisions.get("status", "")).strip().lower() in _UNRESOLVED_DECISION_STATUSES
    if isinstance(decisions, list):
        for item in decisions:
            if isinstance(item, dict):
                if item.get("resolved") is False:
                    return True
                if str(item.get("status", "")).strip().lower() in _UNRESOLVED_DECISION_STATUSES:
                    return True
    return False


def _has_required_evidence(test_evidence: Any) -> bool:
    if not isinstance(test_evidence, dict):
        return False
    if test_evidence.get("required") is True:
        return True
    if str(test_evidence.get("status", "")).strip().lower() == "failed":
        return True
    return False


class CheckpointStore:
    """Persistent checkpoint store with no-op skipping, conflict guards, fallback, and bounded retention."""

    def __init__(self, repo_root: Path, *, project_id: str | None = None) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.project_id = validate_safe_id(project_id, "project_id") if project_id is not None else _derive_project_id(self.repo_root)
        self.checkpoints_dir = self.repo_root / CHECKPOINTS_DIR_REL

    def _checkpoint_rel(self, checkpoint_id: str) -> str:
        safe_id = validate_safe_id(checkpoint_id, "checkpoint_id")
        return f"{CHECKPOINTS_DIR_REL}/{safe_id}.json"

    @contextlib.contextmanager
    def _checkpoint_lock(self) -> Iterator[None]:
        """Advisory inter-process lock guarding expected_latest_id check + write + marker unlink."""
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        _, lock_path = validate_memory_path(self.repo_root, LOCK_FILE_REL)
        if fcntl is None:  # pragma: no cover
            yield
            return
        flags = os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(str(lock_path), flags, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _list_checkpoint_ids(self, *, reverse: bool = False) -> list[str]:
        if not self.checkpoints_dir.exists() or self.checkpoints_dir.is_symlink() or not self.checkpoints_dir.is_dir():
            return []
        ids: list[str] = []
        has_non_seq = False
        for entry in self.checkpoints_dir.iterdir():
            if entry.suffix != ".json" or entry.name.startswith("."):
                continue
            cid = entry.stem
            ids.append(cid)
            if not _SEQ_RE.match(cid):
                has_non_seq = True
        if not has_non_seq:
            def _seq_key(cid: str) -> tuple[int, str]:
                m = _SEQ_RE.match(cid)
                return (int(m.group(1)) if m else 0, cid)
            ids.sort(key=_seq_key, reverse=reverse)
            return ids

        def _hybrid_key(cid: str) -> tuple[str, int, str]:
            created = ""
            try:
                raw = read_json_bounded(self.checkpoints_dir / f"{cid}.json")
                if isinstance(raw, dict) and isinstance(raw.get("created_at"), str):
                    created = raw["created_at"]
            except RecoveryError:
                created = ""
            m = _SEQ_RE.match(cid)
            return (created, int(m.group(1)) if m else 0, cid)

        ids.sort(key=_hybrid_key, reverse=reverse)
        return ids

    def _next_sequence(self) -> int:
        max_seq = 0
        for cid in self._list_checkpoint_ids(reverse=False):
            m = _SEQ_RE.match(cid)
            if m:
                max_seq = max(max_seq, int(m.group(1)))
        return max_seq + 1

    def _inspect_marker(self) -> tuple[bool, dict[str, Any] | None, str | None]:
        _, marker_path = validate_memory_path(self.repo_root, WRITE_MARKER_REL)
        if not marker_path.exists() and not marker_path.is_symlink():
            return False, None, None
        try:
            detail = read_json_bounded(marker_path)
            if not isinstance(detail, dict):
                return True, None, "interrupted write marker is not a JSON object"
            return True, detail, None
        except RecoveryError as exc:
            return True, None, str(exc)

    def _build_checkpoint_doc(
        self,
        payload: dict[str, Any],
        *,
        event: str,
        previous_checkpoint_id: str | None,
    ) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise RecoveryError("checkpoint payload must be a dict")
        findings = detect_memory_poisoning(payload)
        if findings:
            summary = "; ".join(f"{f['kind']} at {f['location']}: {f['detail']}" for f in findings)
            raise RecoveryError(f"checkpoint rejected due to poisoning/forbidden content: {summary}")

        raw_ev = payload.get("test_evidence")
        if raw_ev is not None:
            chk = validate_test_evidence_strict(raw_ev)
            if not chk["valid"]:
                raise RecoveryError(f"invalid test_evidence: {chk['reason']}")

        clean = sanitize_memory_payload(payload)
        pinned = clean.get("pinned", False)
        if not isinstance(pinned, bool):
            raise RecoveryError(f"pinned must be a bool, got {type(pinned).__name__}")

        session_id = clean.get("session_id")
        if session_id is not None:
            session_id = validate_safe_id(session_id, "session_id")
        task_id = clean.get("task_id")
        if task_id is not None:
            task_id = validate_safe_id(task_id, "task_id")
        snapshot_id = clean.get("snapshot_id")
        if snapshot_id is not None:
            snapshot_id = validate_safe_id(snapshot_id, "snapshot_id")

        semantic: dict[str, Any] = {
            "approval_state": clean.get("approval_state") if isinstance(clean.get("approval_state"), dict) else {},
            "blockers": list(clean.get("blockers") or []) if isinstance(clean.get("blockers"), list) else (clean.get("blockers") or []),
            "completed_work": list(clean.get("completed_work") or []) if isinstance(clean.get("completed_work"), list) else (clean.get("completed_work") or []),
            "constraints": list(clean.get("constraints") or []) if isinstance(clean.get("constraints"), list) else (clean.get("constraints") or []),
            "decisions": list(clean.get("decisions") or []) if isinstance(clean.get("decisions"), list) else (clean.get("decisions") or []),
            "file_refs": sorted(clean["file_refs"]) if isinstance(clean.get("file_refs"), list) and all(isinstance(x, str) for x in clean["file_refs"]) else (clean.get("file_refs") or []),
            "next_action": str(clean.get("next_action", "")),
            "objective": str(clean.get("objective", "")),
            "pending_work": list(clean.get("pending_work") or []) if isinstance(clean.get("pending_work"), list) else (clean.get("pending_work") or []),
            "pinned": pinned,
            "project_id": self.project_id,
            "session_id": session_id,
            "snapshot_id": snapshot_id,
            "symbol_refs": clean.get("symbol_refs") if isinstance(clean.get("symbol_refs"), list) else (clean.get("symbol_refs") or []),
            "task_id": task_id,
            "test_evidence": clean.get("test_evidence"),
            "workflow_stage": str(clean.get("workflow_stage", "define")),
        }

        state_hash = _compute_state_hash(semantic)
        explicit_id = clean.get("checkpoint_id")
        if explicit_id is not None:
            checkpoint_id = validate_safe_id(explicit_id, "checkpoint_id")
        else:
            seq = self._next_sequence()
            checkpoint_id = f"cp-{seq:06d}-{state_hash[:12]}"

        doc: dict[str, Any] = {
            **semantic,
            "checkpoint_id": checkpoint_id,
            "created_at": str(clean.get("created_at") or utc_now_iso()),
            "event": str(event),
            "generation_status": str(clean.get("generation_status", "complete")),
            "integrity_note": INTEGRITY_NOTE,
            "previous_checkpoint_id": previous_checkpoint_id,
            "schema_version": SCHEMA_VERSION,
            "state_hash": state_hash,
        }
        doc["checksum"] = compute_content_checksum(doc)
        return doc

    def load_checkpoint(self, checkpoint_id: str) -> dict[str, Any]:
        """Load and validate a single checkpoint by ID."""
        try:
            safe_id = validate_safe_id(checkpoint_id, "checkpoint_id")
        except RecoveryError as exc:
            return {
                "status": "corrupted-checkpoint",
                "checkpoint_id": checkpoint_id,
                "checkpoint": None,
                "checksum_valid": False,
                "error": str(exc),
            }
        rel = self._checkpoint_rel(safe_id)
        _, path = validate_memory_path(self.repo_root, rel)
        if not path.exists() and not path.is_symlink():
            return {
                "status": "missing-checkpoint",
                "checkpoint_id": safe_id,
                "checkpoint": None,
                "checksum_valid": False,
                "error": f"checkpoint not found: {safe_id}",
            }
        try:
            doc = read_json_bounded(path)
        except RecoveryError as exc:
            return {
                "status": "corrupted-checkpoint",
                "checkpoint_id": safe_id,
                "checkpoint": None,
                "checksum_valid": False,
                "error": str(exc),
            }
        if not isinstance(doc, dict):
            return {
                "status": "corrupted-checkpoint",
                "checkpoint_id": safe_id,
                "checkpoint": None,
                "checksum_valid": False,
                "error": "checkpoint document must be a JSON object",
            }
        if doc.get("schema_version") != SCHEMA_VERSION:
            return {
                "status": "incompatible-checkpoint",
                "checkpoint_id": safe_id,
                "checkpoint": None,
                "checksum_valid": False,
                "found_schema_version": doc.get("schema_version"),
                "expected_schema_version": SCHEMA_VERSION,
                "error": f"incompatible schema_version: {doc.get('schema_version')!r}",
            }
        if doc.get("project_id") != self.project_id:
            return {
                "status": "conflict",
                "checkpoint_id": safe_id,
                "checkpoint": None,
                "checksum_valid": False,
                "found_project_id": doc.get("project_id"),
                "error": f"project_id mismatch: expected {self.project_id!r}, got {doc.get('project_id')!r}",
            }
        if doc.get("checkpoint_id") != safe_id:
            return {
                "status": "corrupted-checkpoint",
                "checkpoint_id": safe_id,
                "checkpoint": None,
                "checksum_valid": False,
                "error": f"checkpoint_id mismatch: filename {safe_id!r} != payload {doc.get('checkpoint_id')!r}",
            }
        if not verify_content_checksum(doc):
            return {
                "status": "corrupted-checkpoint",
                "checkpoint_id": safe_id,
                "checkpoint": None,
                "checksum_valid": False,
                "error": "checkpoint checksum verification failed",
            }
        expected_hash = _compute_state_hash(doc)
        if doc.get("state_hash") != expected_hash:
            return {
                "status": "corrupted-checkpoint",
                "checkpoint_id": safe_id,
                "checkpoint": None,
                "checksum_valid": True,
                "error": "checkpoint state_hash mismatch",
            }
        poison_findings = detect_memory_poisoning(doc)
        if poison_findings:
            return {
                "status": "blocked",
                "checkpoint_id": safe_id,
                "checkpoint": None,
                "checksum_valid": True,
                "findings": poison_findings,
                "error": f"checkpoint blocked due to {len(poison_findings)} memory poisoning/safety finding(s)",
            }
        return {
            "status": "ready",
            "checkpoint_id": safe_id,
            "checkpoint": doc,
            "checksum_valid": True,
            "integrity_note": INTEGRITY_NOTE,
        }

    def load_latest_valid(self) -> dict[str, Any]:
        """Scan newest -> oldest, warn on corrupted/incomplete checkpoints, and fall back cleanly."""
        warnings: list[str] = []
        skipped: list[dict[str, str]] = []
        marker_present, marker_detail, marker_err = self._inspect_marker()
        if marker_present:
            detail_msg = marker_err or f"checkpoint_id={marker_detail.get('checkpoint_id')!r}" if marker_detail else "unknown"
            warnings.append(f"interrupted write marker detected ({WRITE_MARKER_REL}: {detail_msg})")

        ids_desc = self._list_checkpoint_ids(reverse=True)
        if not ids_desc:
            return {
                "status": "missing-checkpoint",
                "checkpoint_id": None,
                "checkpoint": None,
                "fallback_used": False,
                "skipped": [],
                "warnings": warnings,
                "marker_present": marker_present,
                "marker_detail": marker_detail,
                "integrity_note": INTEGRITY_NOTE,
            }

        for cid in ids_desc:
            loaded = self.load_checkpoint(cid)
            if loaded["status"] == "ready":
                fallback_used = len(skipped) > 0
                status = "partial" if (fallback_used or marker_present) else "ready"
                if fallback_used:
                    warnings.append(f"fell back to valid checkpoint {cid} after skipping {len(skipped)} invalid checkpoint(s)")
                return {
                    "status": status,
                    "checkpoint_id": cid,
                    "checkpoint": loaded["checkpoint"],
                    "fallback_used": fallback_used,
                    "skipped": skipped,
                    "warnings": warnings,
                    "marker_present": marker_present,
                    "marker_detail": marker_detail,
                    "integrity_note": INTEGRITY_NOTE,
                }
            skipped.append({"checkpoint_id": cid, "status": loaded["status"], "error": loaded.get("error", "")})
            warnings.append(f"skipped invalid checkpoint {cid} ({loaded['status']}): {loaded.get('error', '')}")

        all_incompat = all(item["status"] == "incompatible-checkpoint" for item in skipped)
        all_blocked = all(item["status"] == "blocked" for item in skipped)
        final_status = (
            "blocked" if all_blocked
            else ("incompatible-checkpoint" if all_incompat else "corrupted-checkpoint")
        )
        return {
            "status": final_status,
            "checkpoint_id": None,
            "checkpoint": None,
            "fallback_used": False,
            "skipped": skipped,
            "warnings": warnings,
            "marker_present": marker_present,
            "marker_detail": marker_detail,
            "integrity_note": INTEGRITY_NOTE,
        }

    def save_checkpoint(
        self,
        payload: dict[str, Any],
        *,
        event: str = "manual",
        expected_latest_id: str | None = None,
        expect_empty: bool = False,
        approval: MemoryApprovalPolicy = DEFAULT_MEMORY_APPROVAL,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Save a checkpoint (dry-run by default) with no-op skip, conflict guard, and recovery marker."""
        if not isinstance(payload, dict):
            raise RecoveryError("checkpoint payload must be a dict")
        if payload.get("project_id") is not None and payload.get("project_id") != self.project_id:
            return {
                "status": "conflict",
                "event": event,
                "dry_run": dry_run,
                "written": False,
                "error": f"project_id mismatch: expected {self.project_id!r}, got {payload.get('project_id')!r}",
            }

        def _check_and_prepare() -> dict[str, Any]:
            ids_desc = self._list_checkpoint_ids(reverse=True)
            actual_latest_id = ids_desc[0] if ids_desc else None
            if expect_empty and actual_latest_id is not None:
                return {
                    "_done": True,
                    "result": {
                        "status": "conflict",
                        "event": event,
                        "dry_run": dry_run,
                        "written": False,
                        "expected_latest_id": None,
                        "actual_latest_id": actual_latest_id,
                        "error": "concurrent-write conflict: expected empty checkpoint store",
                    },
                }
            if expected_latest_id is not None and expected_latest_id != actual_latest_id:
                return {
                    "_done": True,
                    "result": {
                        "status": "conflict",
                        "event": event,
                        "dry_run": dry_run,
                        "written": False,
                        "expected_latest_id": expected_latest_id,
                        "actual_latest_id": actual_latest_id,
                        "error": "concurrent-write conflict: latest checkpoint ID changed",
                    },
                }

            latest_result = self.load_latest_valid()
            latest_valid = latest_result.get("checkpoint")
            previous_id = latest_valid["checkpoint_id"] if isinstance(latest_valid, dict) else None

            doc = self._build_checkpoint_doc(payload, event=event, previous_checkpoint_id=previous_id)
            if isinstance(latest_valid, dict) and latest_valid.get("state_hash") == doc["state_hash"]:
                return {
                    "_done": True,
                    "result": {
                        "status": "no-op",
                        "event": event,
                        "dry_run": dry_run,
                        "written": False,
                        "checkpoint_id": latest_valid["checkpoint_id"],
                        "state_hash": doc["state_hash"],
                        "reason": "state unchanged since latest valid checkpoint",
                        "integrity_note": INTEGRITY_NOTE,
                    },
                }

            explicit_id = payload.get("checkpoint_id")
            if explicit_id is not None and explicit_id in ids_desc:
                return {
                    "_done": True,
                    "result": {
                        "status": "conflict",
                        "event": event,
                        "dry_run": dry_run,
                        "written": False,
                        "checkpoint_id": explicit_id,
                        "error": f"checkpoint_id already exists: {explicit_id}",
                    },
                }
            return {"_done": False, "doc": doc, "previous_id": previous_id}

        if dry_run:
            prep = _check_and_prepare()
            if prep["_done"]:
                return prep["result"]
            doc = prep["doc"]
            return {
                "status": "ready",
                "event": event,
                "dry_run": True,
                "written": False,
                "would_write": True,
                "checkpoint_id": doc["checkpoint_id"],
                "previous_checkpoint_id": prep["previous_id"],
                "state_hash": doc["state_hash"],
                "checkpoint": doc,
                "integrity_note": INTEGRITY_NOTE,
            }

        if not approval.allow_memory_writes:
            prep = _check_and_prepare()
            if prep["_done"]:
                return prep["result"]
            doc = prep["doc"]
            return {
                "status": "approval-required",
                "event": event,
                "dry_run": False,
                "written": False,
                "required_approval": "allow_memory_writes",
                "checkpoint_id": doc["checkpoint_id"],
                "state_hash": doc["state_hash"],
                "warnings": ["saving checkpoints requires approval.allow_memory_writes=True"],
            }

        with self._checkpoint_lock():
            prep = _check_and_prepare()
            if prep["_done"]:
                return prep["result"]
            doc = prep["doc"]
            previous_id = prep["previous_id"]
            marker = {
                "checkpoint_id": doc["checkpoint_id"],
                "event": str(event),
                "previous_checkpoint_id": previous_id,
                "project_id": self.project_id,
                "schema_version": SCHEMA_VERSION,
                "started_at": utc_now_iso(),
                "state_hash": doc["state_hash"],
                "status": "in-progress",
            }
            atomic_write_json(self.repo_root, WRITE_MARKER_REL, marker)
            write_res = atomic_write_json(self.repo_root, self._checkpoint_rel(doc["checkpoint_id"]), doc)
            _, marker_path = validate_memory_path(self.repo_root, WRITE_MARKER_REL)
            if marker_path.exists():
                os.unlink(marker_path)

        return {
            "status": "ready",
            "event": event,
            "dry_run": False,
            "written": True,
            "checkpoint_id": doc["checkpoint_id"],
            "previous_checkpoint_id": previous_id,
            "state_hash": doc["state_hash"],
            "path": write_res["path"],
            "checksum": doc["checksum"],
            "checkpoint": doc,
            "integrity_note": INTEGRITY_NOTE,
        }

    def validate_chain(self) -> dict[str, Any]:
        """Verify checksums, schema versions, previous_checkpoint_id links, and leftover write markers."""
        issues: list[dict[str, str]] = []
        warnings: list[str] = []
        marker_present, marker_detail, marker_err = self._inspect_marker()
        if marker_present:
            detail_msg = marker_err or (f"checkpoint_id={marker_detail.get('checkpoint_id')!r}" if marker_detail else "unknown")
            issues.append({"kind": "interrupted-write-marker", "location": WRITE_MARKER_REL, "detail": detail_msg})
            warnings.append(f"leftover recovery marker detected: {WRITE_MARKER_REL}")

        ids_asc = self._list_checkpoint_ids(reverse=False)
        seen_valid_ids: set[str] = set()
        seen_all_ids: set[str] = set(ids_asc)

        for cid in ids_asc:
            rel = self._checkpoint_rel(cid)
            loaded = self.load_checkpoint(cid)
            if loaded["status"] != "ready":
                issues.append({
                    "kind": loaded["status"],
                    "location": rel,
                    "detail": loaded.get("error", "invalid checkpoint"),
                })
                continue
            doc = loaded["checkpoint"]
            prev_id = doc.get("previous_checkpoint_id")
            if prev_id is not None:
                if prev_id == cid:
                    issues.append({"kind": "self-link", "location": rel, "detail": "previous_checkpoint_id points to self"})
                elif prev_id not in seen_all_ids:
                    issues.append({
                        "kind": "broken-link",
                        "location": rel,
                        "detail": f"previous_checkpoint_id {prev_id!r} not found",
                    })
                elif prev_id not in seen_valid_ids:
                    issues.append({
                        "kind": "broken-link-invalid-parent",
                        "location": rel,
                        "detail": f"previous_checkpoint_id {prev_id!r} is invalid or out-of-order",
                    })
            if doc.get("test_evidence") is not None:
                chk = validate_test_evidence_strict(doc["test_evidence"])
                if not chk["valid"]:
                    issues.append({"kind": "contradictory-test-evidence", "location": rel, "detail": chk["reason"]})
            for finding in detect_memory_poisoning(doc):
                issues.append({
                    "kind": f"poisoning-{finding['kind']}",
                    "location": f"{rel}:{finding['location']}",
                    "detail": finding["detail"],
                })
            seen_valid_ids.add(cid)

        valid = len(issues) == 0
        if valid:
            status = "ready"
        elif any(i["kind"] == "incompatible-checkpoint" for i in issues):
            status = "incompatible-checkpoint"
        elif any(i["kind"] in {"corrupted-checkpoint", "interrupted-write-marker"} for i in issues):
            status = "corrupted-checkpoint"
        else:
            status = "conflict"

        return {
            "status": status,
            "valid": valid,
            "project_id": self.project_id,
            "checkpoint_count": len(ids_asc),
            "valid_count": len(seen_valid_ids),
            "marker_present": marker_present,
            "marker_detail": marker_detail,
            "issues": issues,
            "warnings": warnings,
            "integrity_note": INTEGRITY_NOTE,
        }

    def prune_checkpoints(
        self,
        *,
        keep_last: int = 5,
        dry_run: bool = True,
        approval: MemoryApprovalPolicy = DEFAULT_MEMORY_APPROVAL,
    ) -> dict[str, Any]:
        """Bounded retention pruning preserving latest, active-task, pinned, unresolved, and required-evidence checkpoints."""
        if isinstance(keep_last, bool) or not isinstance(keep_last, int) or keep_last < 0:
            raise RecoveryError(f"keep_last must be a non-negative integer, got {keep_last!r}")
        if not dry_run and not approval.allow_checkpoint_prune:
            return {
                "status": "approval-required",
                "dry_run": False,
                "written": False,
                "required_approval": "allow_checkpoint_prune",
                "would_delete": [],
                "deleted": [],
                "preserved": [],
                "warnings": ["pruning checkpoints requires approval.allow_checkpoint_prune=True"],
            }

        ids_desc = self._list_checkpoint_ids(reverse=True)
        warnings: list[str] = []
        valid_docs: list[dict[str, Any]] = []
        invalid_ids: list[str] = []

        for cid in ids_desc:
            loaded = self.load_checkpoint(cid)
            if loaded["status"] == "ready":
                valid_docs.append(loaded["checkpoint"])
            else:
                invalid_ids.append(cid)
                warnings.append(f"preserved unverified/invalid checkpoint during pruning: {cid} ({loaded['status']})")

        latest_valid = valid_docs[0] if valid_docs else None
        active_task_id = latest_valid.get("task_id") if isinstance(latest_valid, dict) else None

        preserved: list[dict[str, Any]] = []
        to_delete: list[str] = []
        for idx, doc in enumerate(valid_docs):
            cid = doc["checkpoint_id"]
            reasons: list[str] = []
            if idx == 0:
                reasons.append("latest-valid")
            if idx < keep_last:
                reasons.append("within-keep-last")
            if doc.get("pinned") is True:
                reasons.append("pinned")
            if active_task_id and doc.get("task_id") == active_task_id:
                reasons.append("active-task")
            if _has_unresolved_blockers(doc.get("blockers")):
                reasons.append("unresolved-blockers")
            if _has_unresolved_decisions(doc.get("decisions")):
                reasons.append("unresolved-decisions")
            if _has_required_evidence(doc.get("test_evidence")):
                reasons.append("required-evidence")

            if reasons:
                preserved.append({"checkpoint_id": cid, "reasons": reasons})
            else:
                to_delete.append(cid)

        deleted: list[str] = []
        if not dry_run:
            for cid in to_delete:
                _, path = validate_memory_path(self.repo_root, self._checkpoint_rel(cid))
                if path.exists():
                    os.unlink(path)
                    deleted.append(cid)

        return {
            "status": "ready",
            "dry_run": dry_run,
            "written": len(deleted) > 0,
            "keep_last": keep_last,
            "would_delete": to_delete,
            "deleted": deleted,
            "preserved": preserved,
            "invalid_skipped": invalid_ids,
            "warnings": warnings,
            "integrity_note": INTEGRITY_NOTE,
        }


__all__ = ["CHECKPOINTS_DIR_REL", "WRITE_MARKER_REL", "CheckpointStore"]
