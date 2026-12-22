"""Project-local structured session memory store for Phase 5 Context Recovery (stdlib only)."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from .contracts import (
    DEFAULT_MEMORY_APPROVAL,
    FORBIDDEN_MEMORY_KEYS,
    INTEGRITY_NOTE,
    MEMORY_CATEGORIES,
    MEMORY_RECORD_TYPES,
    MEMORY_ROOT_REL,
    SCHEMA_VERSION,
    SENSITIVITY_LEVELS,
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
    verify_content_checksum,
)

MANIFEST_REL = f"{MEMORY_ROOT_REL}/manifest.json"
SESSIONS_DIR_REL = f"{MEMORY_ROOT_REL}/sessions"
ARCHIVE_DIR_REL = f"{MEMORY_ROOT_REL}/archive"

_IMMUTABLE_RECORD_FIELDS = frozenset({"record_id", "project_id", "session_id", "created_at", "checksum"})
_UPDATABLE_RECORD_FIELDS = frozenset({
    "record_type",
    "category",
    "content",
    "task_id",
    "provenance",
    "snapshot_id",
    "verification_status",
    "required",
    "sensitivity",
    "superseded_by",
})
_UNRESOLVED_REQUIRED_CATEGORIES = frozenset({"active-task", "pending-task", "blocker"})
_RESOLVED_STATUSES = frozenset({"completed", "verified", "passed", "resolved", "done", "closed"})


def _derive_project_id(repo_root: Path) -> str:
    resolved = repo_root.resolve()
    raw_name = resolved.name or "project"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", raw_name).strip(".-") or "project"
    slug = slug[:48]
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
    return validate_safe_id(f"{slug}-{digest}", "project_id")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _deterministic_record_id(fields: dict[str, Any]) -> str:
    key_material = {
        "project_id": fields["project_id"],
        "session_id": fields["session_id"],
        "record_type": fields["record_type"],
        "category": fields["category"],
        "task_id": fields["task_id"],
        "content": fields["content"],
        "snapshot_id": fields["snapshot_id"],
        "sensitivity": fields["sensitivity"],
    }
    digest = hashlib.sha256(_canonical_json(key_material).encode("utf-8")).hexdigest()[:16]
    return f"rec-{digest}"


def _record_semantic_fingerprint(record: dict[str, Any]) -> str:
    payload = {
        "project_id": record.get("project_id"),
        "session_id": record.get("session_id"),
        "record_type": record.get("record_type"),
        "category": record.get("category"),
        "task_id": record.get("task_id"),
        "content": record.get("content"),
        "snapshot_id": record.get("snapshot_id"),
        "required": record.get("required"),
        "sensitivity": record.get("sensitivity"),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _is_unresolved_required(record: dict[str, Any]) -> bool:
    if record.get("superseded_by") is not None:
        return False
    if record.get("required") is not True:
        return False
    category = record.get("category")
    vstatus = str(record.get("verification_status", "")).strip().lower()
    if category in _UNRESOLVED_REQUIRED_CATEGORIES:
        return vstatus not in _RESOLVED_STATUSES
    if category == "approval-requirement":
        return vstatus not in _RESOLVED_STATUSES
    return False


class MemoryStore:
    """Structured, integrity-checked, approval-gated session memory store under `.agentix/memory/`."""

    def __init__(self, repo_root: Path, *, project_id: str | None = None) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.project_id = validate_safe_id(project_id, "project_id") if project_id is not None else _derive_project_id(self.repo_root)
        self.memory_root = self.repo_root / MEMORY_ROOT_REL

    def _session_rel(self, session_id: str, *, archived: bool = False) -> str:
        safe_id = validate_safe_id(session_id, "session_id")
        base = ARCHIVE_DIR_REL if archived else SESSIONS_DIR_REL
        return f"{base}/{safe_id}.json"

    def _load_manifest_raw(self) -> tuple[dict[str, Any] | None, str | None]:
        _, path = validate_memory_path(self.repo_root, MANIFEST_REL)
        if not path.exists() and not path.is_symlink():
            return None, None
        try:
            doc = read_json_bounded(path)
        except RecoveryError as exc:
            return None, str(exc)
        if not isinstance(doc, dict):
            return None, "manifest must be a JSON object"
        return doc, None

    def _build_and_save_manifest(self, *, active_session_id: str | None = None, existing: dict[str, Any] | None = None) -> dict[str, Any]:
        sessions_index: dict[str, dict[str, Any]] = {}
        for archived in (False, True):
            dir_rel = ARCHIVE_DIR_REL if archived else SESSIONS_DIR_REL
            dir_path = self.repo_root / dir_rel
            if not dir_path.exists() or dir_path.is_symlink() or not dir_path.is_dir():
                continue
            for entry in sorted(dir_path.iterdir(), key=lambda p: p.name):
                if entry.suffix != ".json" or entry.name.startswith("."):
                    continue
                sid = entry.stem
                try:
                    validate_safe_id(sid, "session_id")
                except RecoveryError:
                    continue
                rel = f"{dir_rel}/{entry.name}"
                try:
                    _, checked = validate_memory_path(self.repo_root, rel)
                    doc = read_json_bounded(checked)
                except RecoveryError:
                    sessions_index[sid] = {
                        "archived": archived,
                        "path": rel,
                        "record_count": 0,
                        "status": "corrupted-checkpoint",
                        "updated_at": "",
                    }
                    continue
                if isinstance(doc, dict):
                    records = doc.get("records") if isinstance(doc.get("records"), list) else []
                    sessions_index[sid] = {
                        "archived": archived,
                        "path": rel,
                        "record_count": len(records),
                        "status": "archived" if archived else "active",
                        "updated_at": str(doc.get("updated_at", "")),
                    }

        resolved_active = active_session_id
        if resolved_active is None and isinstance(existing, dict):
            prev_active = existing.get("active_session_id")
            if isinstance(prev_active, str) and prev_active in sessions_index and not sessions_index[prev_active].get("archived"):
                resolved_active = prev_active
        if resolved_active is not None and (
            resolved_active not in sessions_index or sessions_index[resolved_active].get("archived")
        ):
            resolved_active = None

        manifest = {
            "active_session_id": resolved_active,
            "integrity_note": INTEGRITY_NOTE,
            "project_id": self.project_id,
            "schema_version": SCHEMA_VERSION,
            "sessions": dict(sorted(sessions_index.items())),
            "updated_at": utc_now_iso(),
        }
        atomic_write_json(self.repo_root, MANIFEST_REL, manifest)
        return manifest

    def _validate_record_fields(
        self,
        *,
        session_id: str,
        project_id: str,
        record_type: str,
        category: str,
        content: Any,
        task_id: str | None,
        provenance: Any,
        snapshot_id: str | None,
        verification_status: str,
        required: bool,
        sensitivity: str,
        superseded_by: str | None,
    ) -> dict[str, Any]:
        validate_safe_id(session_id, "session_id")
        validate_safe_id(project_id, "project_id")
        if record_type not in MEMORY_RECORD_TYPES:
            raise RecoveryError(f"invalid record_type {record_type!r}; expected one of {sorted(MEMORY_RECORD_TYPES)}")
        if category not in MEMORY_CATEGORIES:
            raise RecoveryError(f"invalid category {category!r}; expected one of {sorted(MEMORY_CATEGORIES)}")
        if sensitivity not in SENSITIVITY_LEVELS:
            raise RecoveryError(f"invalid sensitivity {sensitivity!r}; expected one of {sorted(SENSITIVITY_LEVELS)}")
        if not isinstance(required, bool):
            raise RecoveryError(f"required must be a bool, got {type(required).__name__}")
        if not isinstance(content, (str, dict)):
            raise RecoveryError(f"content must be a str or dict, got {type(content).__name__}")
        if task_id is not None:
            validate_safe_id(task_id, "task_id")
        if snapshot_id is not None:
            validate_safe_id(snapshot_id, "snapshot_id")
        if superseded_by is not None:
            validate_safe_id(superseded_by, "superseded_by")
        if not isinstance(verification_status, str) or not verification_status.strip():
            raise RecoveryError("verification_status must be a non-empty string")
        if provenance is not None and not isinstance(provenance, (str, dict)):
            raise RecoveryError(f"provenance must be a str, dict, or None, got {type(provenance).__name__}")

        findings = detect_memory_poisoning({"content": content, "provenance": provenance})
        if findings:
            summary = "; ".join(f"{f['kind']} at {f['location']}: {f['detail']}" for f in findings)
            raise RecoveryError(f"memory poisoning/forbidden content rejected: {summary}")

        safe_content = sanitize_memory_payload(content)
        safe_provenance = sanitize_memory_payload(provenance) if provenance is not None else "unspecified"
        return {
            "project_id": project_id,
            "session_id": session_id,
            "record_type": record_type,
            "category": category,
            "content": safe_content,
            "task_id": task_id,
            "provenance": safe_provenance,
            "snapshot_id": snapshot_id,
            "verification_status": verification_status.strip(),
            "required": required,
            "sensitivity": sensitivity,
            "superseded_by": superseded_by,
        }

    def _validate_existing_record(self, record: Any, *, expected_session_id: str) -> dict[str, Any]:
        if not isinstance(record, dict):
            raise RecoveryError("record must be a dict")
        if "checksum" in record and not verify_content_checksum(record):
            raise RecoveryError(f"record checksum mismatch for {record.get('record_id')!r}")
        for key in record:
            if str(key).casefold() in FORBIDDEN_MEMORY_KEYS:
                raise RecoveryError(f"forbidden key {key!r} rejected in record")
        if record.get("project_id") != self.project_id:
            raise RecoveryError(
                f"record project_id {record.get('project_id')!r} does not match store project_id {self.project_id!r}"
            )
        if record.get("session_id") != expected_session_id:
            raise RecoveryError(
                f"record session_id {record.get('session_id')!r} does not match target session_id {expected_session_id!r}"
            )
        normalized = self._validate_record_fields(
            session_id=expected_session_id,
            project_id=self.project_id,
            record_type=record.get("record_type", ""),
            category=record.get("category", ""),
            content=record.get("content"),
            task_id=record.get("task_id"),
            provenance=record.get("provenance"),
            snapshot_id=record.get("snapshot_id"),
            verification_status=record.get("verification_status", "unverified"),
            required=record.get("required", False),
            sensitivity=record.get("sensitivity", "internal"),
            superseded_by=record.get("superseded_by"),
        )
        rid = record.get("record_id")
        if rid is not None:
            normalized["record_id"] = validate_safe_id(rid, "record_id")
        else:
            normalized["record_id"] = _deterministic_record_id(normalized)
        now = utc_now_iso()
        normalized["created_at"] = str(record.get("created_at") or now)
        normalized["updated_at"] = str(record.get("updated_at") or normalized["created_at"])
        normalized["checksum"] = compute_content_checksum(normalized)
        return normalized

    def _write_session_doc(
        self,
        session_id: str,
        records: list[dict[str, Any]],
        *,
        created_at: str | None = None,
        metadata: dict[str, Any] | None = None,
        archived: bool = False,
        archived_at: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        doc: dict[str, Any] = {
            "archived": archived,
            "created_at": created_at or now,
            "integrity_note": INTEGRITY_NOTE,
            "metadata": sanitize_memory_payload(metadata) if isinstance(metadata, dict) else {},
            "project_id": self.project_id,
            "records": sorted(records, key=lambda r: (str(r.get("created_at", "")), str(r.get("record_id", "")))),
            "schema_version": SCHEMA_VERSION,
            "session_id": session_id,
            "updated_at": now,
        }
        if archived and archived_at:
            doc["archived_at"] = archived_at
        doc["checksum"] = compute_content_checksum(doc)
        rel = self._session_rel(session_id, archived=archived)
        atomic_write_json(self.repo_root, rel, doc)
        existing_manifest, _ = self._load_manifest_raw()
        self._build_and_save_manifest(
            active_session_id=None if archived else session_id,
            existing=existing_manifest,
        )
        return doc

    def create_record(
        self,
        session_id: str,
        record_type: str,
        category: str,
        content: Any,
        *,
        task_id: str | None = None,
        provenance: str | dict[str, Any] | None = None,
        snapshot_id: str | None = None,
        verification_status: str = "unverified",
        required: bool = False,
        sensitivity: str = "internal",
        record_id: str | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
        superseded_by: str | None = None,
    ) -> dict[str, Any]:
        """Construct, validate, sanitize, and checksum a single memory record (no disk write)."""
        normalized = self._validate_record_fields(
            session_id=session_id,
            project_id=self.project_id,
            record_type=record_type,
            category=category,
            content=content,
            task_id=task_id,
            provenance=provenance,
            snapshot_id=snapshot_id,
            verification_status=verification_status,
            required=required,
            sensitivity=sensitivity,
            superseded_by=superseded_by,
        )
        if record_id is not None:
            normalized["record_id"] = validate_safe_id(record_id, "record_id")
        else:
            normalized["record_id"] = _deterministic_record_id(normalized)
        now = utc_now_iso()
        normalized["created_at"] = created_at or now
        normalized["updated_at"] = updated_at or normalized["created_at"]
        normalized["checksum"] = compute_content_checksum(normalized)
        return normalized

    def read_session(self, session_id: str, *, archived: bool = False) -> dict[str, Any]:
        """Read and verify a session memory file including schema, identity, and checksums."""
        safe_id = validate_safe_id(session_id, "session_id")
        rel = self._session_rel(safe_id, archived=archived)
        _, path = validate_memory_path(self.repo_root, rel)
        if not path.exists() and not path.is_symlink():
            other_rel = self._session_rel(safe_id, archived=not archived)
            _, other_path = validate_memory_path(self.repo_root, other_rel)
            return {
                "status": "missing-checkpoint",
                "session_id": safe_id,
                "project_id": self.project_id,
                "archived": archived,
                "exists": False,
                "exists_in_other_tier": other_path.exists(),
                "records": [],
                "error": f"session not found: {safe_id}",
            }
        try:
            doc = read_json_bounded(path)
        except RecoveryError as exc:
            return {
                "status": "corrupted-checkpoint",
                "session_id": safe_id,
                "project_id": self.project_id,
                "archived": archived,
                "records": [],
                "checksum_valid": False,
                "error": str(exc),
            }
        if not isinstance(doc, dict):
            return {
                "status": "corrupted-checkpoint",
                "session_id": safe_id,
                "project_id": self.project_id,
                "archived": archived,
                "records": [],
                "checksum_valid": False,
                "error": "session document must be a JSON object",
            }
        if doc.get("schema_version") != SCHEMA_VERSION:
            return {
                "status": "incompatible-checkpoint",
                "session_id": safe_id,
                "project_id": self.project_id,
                "archived": archived,
                "records": [],
                "found_schema_version": doc.get("schema_version"),
                "expected_schema_version": SCHEMA_VERSION,
                "error": f"incompatible schema_version: {doc.get('schema_version')!r}",
            }
        if doc.get("project_id") != self.project_id:
            return {
                "status": "conflict",
                "session_id": safe_id,
                "project_id": self.project_id,
                "found_project_id": doc.get("project_id"),
                "archived": archived,
                "records": [],
                "error": f"project_id mismatch: expected {self.project_id!r}, got {doc.get('project_id')!r}",
            }
        if doc.get("session_id") != safe_id:
            return {
                "status": "conflict",
                "session_id": safe_id,
                "project_id": self.project_id,
                "archived": archived,
                "records": [],
                "error": f"session_id mismatch: expected {safe_id!r}, got {doc.get('session_id')!r}",
            }
        if not verify_content_checksum(doc):
            return {
                "status": "corrupted-checkpoint",
                "session_id": safe_id,
                "project_id": self.project_id,
                "archived": archived,
                "records": [],
                "checksum_valid": False,
                "error": "session checksum verification failed",
            }
        records = doc.get("records")
        if not isinstance(records, list):
            return {
                "status": "corrupted-checkpoint",
                "session_id": safe_id,
                "project_id": self.project_id,
                "archived": archived,
                "records": [],
                "checksum_valid": True,
                "error": "session records must be a list",
            }
        bad_records: list[str] = []
        for idx, rec in enumerate(records):
            if not isinstance(rec, dict) or not verify_content_checksum(rec):
                rid = rec.get("record_id", f"index-{idx}") if isinstance(rec, dict) else f"index-{idx}"
                bad_records.append(str(rid))
        if bad_records:
            return {
                "status": "corrupted-checkpoint",
                "session_id": safe_id,
                "project_id": self.project_id,
                "archived": archived,
                "records": [],
                "checksum_valid": True,
                "corrupted_records": bad_records,
                "error": f"record checksum verification failed for: {', '.join(bad_records)}",
            }
        poison_findings = detect_memory_poisoning(records)
        if poison_findings:
            return {
                "status": "blocked",
                "session_id": safe_id,
                "project_id": self.project_id,
                "archived": archived,
                "records": [],
                "checksum_valid": True,
                "findings": poison_findings,
                "error": f"session blocked due to {len(poison_findings)} memory poisoning/safety finding(s)",
            }
        return {
            "status": "ready",
            "session_id": safe_id,
            "project_id": self.project_id,
            "schema_version": SCHEMA_VERSION,
            "archived": bool(doc.get("archived", archived)),
            "session": doc,
            "records": list(records),
            "checksum_valid": True,
            "integrity_note": INTEGRITY_NOTE,
        }

    def save_record(
        self,
        session_id: str,
        record: dict[str, Any],
        *,
        approval: MemoryApprovalPolicy = DEFAULT_MEMORY_APPROVAL,
    ) -> dict[str, Any]:
        """Persist a validated memory record, deduplicating identical active records."""
        if not approval.allow_memory_writes:
            return {
                "status": "approval-required",
                "action": "save-record",
                "session_id": session_id,
                "required_approval": "allow_memory_writes",
                "written": False,
                "warnings": ["memory writes require approval.allow_memory_writes=True"],
            }
        safe_id = validate_safe_id(session_id, "session_id")
        clean_rec = self._validate_existing_record(record, expected_session_id=safe_id)

        existing = self.read_session(safe_id, archived=False)
        if existing["status"] == "missing-checkpoint":
            records: list[dict[str, Any]] = []
            created_at = utc_now_iso()
            metadata: dict[str, Any] = {}
        elif existing["status"] == "ready":
            records = list(existing["records"])
            created_at = str(existing["session"].get("created_at") or utc_now_iso())
            metadata = dict(existing["session"].get("metadata") or {})
        else:
            return {
                "status": existing["status"],
                "action": "save-record",
                "session_id": safe_id,
                "written": False,
                "error": existing.get("error", "cannot read existing session"),
            }

        incoming_fp = _record_semantic_fingerprint(clean_rec)
        for rec in records:
            if rec.get("superseded_by") is None and _record_semantic_fingerprint(rec) == incoming_fp:
                return {
                    "status": "ready",
                    "action": "deduplicated",
                    "deduplicated": True,
                    "session_id": safe_id,
                    "record_id": rec["record_id"],
                    "record": rec,
                    "written": False,
                    "integrity_note": INTEGRITY_NOTE,
                }
            if rec.get("record_id") == clean_rec["record_id"]:
                return {
                    "status": "conflict",
                    "action": "save-record",
                    "session_id": safe_id,
                    "record_id": clean_rec["record_id"],
                    "written": False,
                    "error": f"record_id {clean_rec['record_id']!r} already exists with different content",
                }

        records.append(clean_rec)
        self._write_session_doc(safe_id, records, created_at=created_at, metadata=metadata, archived=False)
        return {
            "status": "ready",
            "action": "saved",
            "deduplicated": False,
            "session_id": safe_id,
            "record_id": clean_rec["record_id"],
            "record": clean_rec,
            "written": True,
            "integrity_note": INTEGRITY_NOTE,
        }

    def update_record(
        self,
        session_id: str,
        record_id: str,
        updates: dict[str, Any],
        *,
        approval: MemoryApprovalPolicy = DEFAULT_MEMORY_APPROVAL,
    ) -> dict[str, Any]:
        """Update mutable fields of an active record while preserving identity and checksums."""
        if not approval.allow_memory_writes:
            return {
                "status": "approval-required",
                "action": "update-record",
                "session_id": session_id,
                "record_id": record_id,
                "required_approval": "allow_memory_writes",
                "written": False,
                "warnings": ["memory writes require approval.allow_memory_writes=True"],
            }
        safe_sid = validate_safe_id(session_id, "session_id")
        safe_rid = validate_safe_id(record_id, "record_id")
        if not isinstance(updates, dict) or not updates:
            raise RecoveryError("updates must be a non-empty dict")
        bad_immutable = sorted(k for k in updates if k in _IMMUTABLE_RECORD_FIELDS)
        if bad_immutable:
            raise RecoveryError(f"cannot update immutable record fields: {', '.join(bad_immutable)}")
        bad_unknown = sorted(k for k in updates if k not in _UPDATABLE_RECORD_FIELDS)
        if bad_unknown:
            raise RecoveryError(f"unknown or disallowed record update fields: {', '.join(bad_unknown)}")

        loaded = self.read_session(safe_sid, archived=False)
        if loaded["status"] != "ready":
            return {
                "status": loaded["status"],
                "action": "update-record",
                "session_id": safe_sid,
                "record_id": safe_rid,
                "written": False,
                "error": loaded.get("error", "session unavailable"),
            }

        records = list(loaded["records"])
        target_idx: int | None = None
        for idx, rec in enumerate(records):
            if rec.get("record_id") == safe_rid:
                target_idx = idx
                break
        if target_idx is None:
            return {
                "status": "error",
                "action": "update-record",
                "session_id": safe_sid,
                "record_id": safe_rid,
                "written": False,
                "error": f"record not found: {safe_rid}",
            }

        old_rec = records[target_idx]
        if old_rec.get("superseded_by") is not None:
            return {
                "status": "conflict",
                "action": "update-record",
                "session_id": safe_sid,
                "record_id": safe_rid,
                "written": False,
                "error": f"record {safe_rid!r} is already superseded by {old_rec['superseded_by']!r}",
            }

        merged = dict(old_rec)
        merged.update(updates)
        normalized = self._validate_record_fields(
            session_id=safe_sid,
            project_id=self.project_id,
            record_type=merged.get("record_type", ""),
            category=merged.get("category", ""),
            content=merged.get("content"),
            task_id=merged.get("task_id"),
            provenance=merged.get("provenance"),
            snapshot_id=merged.get("snapshot_id"),
            verification_status=merged.get("verification_status", "unverified"),
            required=merged.get("required", False),
            sensitivity=merged.get("sensitivity", "internal"),
            superseded_by=merged.get("superseded_by"),
        )
        normalized["record_id"] = old_rec["record_id"]
        normalized["created_at"] = old_rec["created_at"]
        normalized["updated_at"] = utc_now_iso()
        normalized["checksum"] = compute_content_checksum(normalized)

        records[target_idx] = normalized
        self._write_session_doc(
            safe_sid,
            records,
            created_at=str(loaded["session"].get("created_at") or utc_now_iso()),
            metadata=dict(loaded["session"].get("metadata") or {}),
            archived=False,
        )
        return {
            "status": "ready",
            "action": "updated",
            "session_id": safe_sid,
            "record_id": safe_rid,
            "record": normalized,
            "written": True,
            "integrity_note": INTEGRITY_NOTE,
        }

    def supersede_record(
        self,
        session_id: str,
        old_record_id: str,
        new_record: dict[str, Any],
        *,
        approval: MemoryApprovalPolicy = DEFAULT_MEMORY_APPROVAL,
    ) -> dict[str, Any]:
        """Link old_record_id -> new_record via superseded_by without ever deleting the old record."""
        if not approval.allow_memory_writes:
            return {
                "status": "approval-required",
                "action": "supersede-record",
                "session_id": session_id,
                "old_record_id": old_record_id,
                "required_approval": "allow_memory_writes",
                "written": False,
                "warnings": ["memory writes require approval.allow_memory_writes=True"],
            }
        safe_sid = validate_safe_id(session_id, "session_id")
        safe_old_id = validate_safe_id(old_record_id, "old_record_id")
        clean_new = self._validate_existing_record(new_record, expected_session_id=safe_sid)
        if clean_new["record_id"] == safe_old_id:
            return {
                "status": "conflict",
                "action": "supersede-record",
                "session_id": safe_sid,
                "old_record_id": safe_old_id,
                "written": False,
                "error": "new_record must have a different record_id than old_record_id",
            }

        loaded = self.read_session(safe_sid, archived=False)
        if loaded["status"] != "ready":
            return {
                "status": loaded["status"],
                "action": "supersede-record",
                "session_id": safe_sid,
                "old_record_id": safe_old_id,
                "written": False,
                "error": loaded.get("error", "session unavailable"),
            }

        records = list(loaded["records"])
        old_idx: int | None = None
        for idx, rec in enumerate(records):
            rid = rec.get("record_id")
            if rid == safe_old_id:
                old_idx = idx
            if rid == clean_new["record_id"]:
                return {
                    "status": "conflict",
                    "action": "supersede-record",
                    "session_id": safe_sid,
                    "old_record_id": safe_old_id,
                    "new_record_id": clean_new["record_id"],
                    "written": False,
                    "error": f"new record_id {clean_new['record_id']!r} already exists in session",
                }
        if old_idx is None:
            return {
                "status": "error",
                "action": "supersede-record",
                "session_id": safe_sid,
                "old_record_id": safe_old_id,
                "written": False,
                "error": f"old record not found: {safe_old_id}",
            }

        old_rec = dict(records[old_idx])
        if old_rec.get("superseded_by") is not None:
            return {
                "status": "conflict",
                "action": "supersede-record",
                "session_id": safe_sid,
                "old_record_id": safe_old_id,
                "written": False,
                "error": f"record {safe_old_id!r} already superseded by {old_rec['superseded_by']!r}",
            }

        old_rec["superseded_by"] = clean_new["record_id"]
        old_rec["updated_at"] = utc_now_iso()
        old_rec["checksum"] = compute_content_checksum(old_rec)
        records[old_idx] = old_rec
        records.append(clean_new)

        self._write_session_doc(
            safe_sid,
            records,
            created_at=str(loaded["session"].get("created_at") or utc_now_iso()),
            metadata=dict(loaded["session"].get("metadata") or {}),
            archived=False,
        )
        return {
            "status": "ready",
            "action": "superseded",
            "session_id": safe_sid,
            "old_record": old_rec,
            "new_record": clean_new,
            "written": True,
            "integrity_note": INTEGRITY_NOTE,
        }

    def list_sessions(self, *, include_archived: bool = False) -> list[dict[str, Any]]:
        """List session summaries deterministically sorted by (archived, session_id)."""
        summaries: list[dict[str, Any]] = []
        tiers = (False, True) if include_archived else (False,)
        for archived in tiers:
            dir_rel = ARCHIVE_DIR_REL if archived else SESSIONS_DIR_REL
            dir_path = self.repo_root / dir_rel
            if not dir_path.exists() or dir_path.is_symlink() or not dir_path.is_dir():
                continue
            for entry in sorted(dir_path.iterdir(), key=lambda p: p.name):
                if entry.suffix != ".json" or entry.name.startswith("."):
                    continue
                sid = entry.stem
                try:
                    validate_safe_id(sid, "session_id")
                except RecoveryError:
                    summaries.append({
                        "session_id": sid,
                        "project_id": self.project_id,
                        "archived": archived,
                        "status": "corrupted-checkpoint",
                        "record_count": 0,
                        "active_record_count": 0,
                        "required_unresolved_count": 0,
                        "checksum_valid": False,
                        "created_at": "",
                        "updated_at": "",
                    })
                    continue
                loaded = self.read_session(sid, archived=archived)
                if loaded["status"] == "ready":
                    recs = loaded["records"]
                    active_count = sum(1 for r in recs if r.get("superseded_by") is None)
                    unresolved_req = sum(1 for r in recs if _is_unresolved_required(r))
                    summaries.append({
                        "session_id": sid,
                        "project_id": self.project_id,
                        "archived": archived,
                        "status": "ready",
                        "record_count": len(recs),
                        "active_record_count": active_count,
                        "required_unresolved_count": unresolved_req,
                        "checksum_valid": True,
                        "created_at": str(loaded["session"].get("created_at", "")),
                        "updated_at": str(loaded["session"].get("updated_at", "")),
                    })
                else:
                    summaries.append({
                        "session_id": sid,
                        "project_id": self.project_id,
                        "archived": archived,
                        "status": loaded["status"],
                        "record_count": 0,
                        "active_record_count": 0,
                        "required_unresolved_count": 0,
                        "checksum_valid": False,
                        "created_at": "",
                        "updated_at": "",
                        "error": loaded.get("error", ""),
                    })
        return sorted(summaries, key=lambda s: (s["archived"], s["session_id"]))

    def status(self) -> dict[str, Any]:
        """Return overall memory store health and counts without modifying disk."""
        manifest, manifest_err = self._load_manifest_raw()
        active_sessions = self.list_sessions(include_archived=False)
        all_sessions = self.list_sessions(include_archived=True)
        archived_count = sum(1 for s in all_sessions if s["archived"])
        total_records = sum(s["record_count"] for s in active_sessions)
        warnings: list[str] = []
        if manifest_err:
            warnings.append(f"manifest error: {manifest_err}")
        bad_sessions = [s["session_id"] for s in all_sessions if s["status"] != "ready"]
        if bad_sessions:
            warnings.append(f"unhealthy sessions: {', '.join(bad_sessions)}")

        overall = "ready"
        if manifest_err or bad_sessions:
            overall = "partial" if any(s["status"] == "ready" for s in active_sessions) else "corrupted-checkpoint"

        return {
            "status": overall,
            "project_id": self.project_id,
            "memory_root": MEMORY_ROOT_REL,
            "schema_version": SCHEMA_VERSION,
            "manifest_present": manifest is not None,
            "active_session_id": manifest.get("active_session_id") if isinstance(manifest, dict) else None,
            "session_count": len(active_sessions),
            "archived_count": archived_count,
            "total_records": total_records,
            "warnings": warnings,
            "integrity_note": INTEGRITY_NOTE,
        }

    def validate_memory(self) -> dict[str, Any]:
        """Validate manifest, session checksums, duplicate IDs, dangling supersessions, and poisoning."""
        issues: list[dict[str, str]] = []
        warnings: list[str] = []
        manifest, manifest_err = self._load_manifest_raw()
        manifest_valid = False
        if manifest is None and manifest_err is None:
            warnings.append("manifest.json not yet created")
        elif manifest_err:
            issues.append({"kind": "manifest-corrupted", "location": MANIFEST_REL, "detail": manifest_err})
        elif manifest is not None:
            if manifest.get("schema_version") != SCHEMA_VERSION:
                issues.append({
                    "kind": "manifest-incompatible-schema",
                    "location": MANIFEST_REL,
                    "detail": f"expected {SCHEMA_VERSION}, got {manifest.get('schema_version')!r}",
                })
            elif manifest.get("project_id") != self.project_id:
                issues.append({
                    "kind": "manifest-project-mismatch",
                    "location": MANIFEST_REL,
                    "detail": f"expected {self.project_id!r}, got {manifest.get('project_id')!r}",
                })
            else:
                manifest_valid = True

        sessions_checked = 0
        archived_checked = 0
        global_record_ids: dict[str, str] = {}

        for archived in (False, True):
            dir_rel = ARCHIVE_DIR_REL if archived else SESSIONS_DIR_REL
            dir_path = self.repo_root / dir_rel
            if not dir_path.exists():
                continue
            if dir_path.is_symlink() or not dir_path.is_dir():
                issues.append({"kind": "invalid-directory", "location": dir_rel, "detail": "expected regular directory"})
                continue
            for entry in sorted(dir_path.iterdir(), key=lambda p: p.name):
                if entry.suffix != ".json" or entry.name.startswith("."):
                    continue
                if archived:
                    archived_checked += 1
                else:
                    sessions_checked += 1
                rel = f"{dir_rel}/{entry.name}"
                sid = entry.stem
                try:
                    validate_safe_id(sid, "session_id")
                    _, checked_path = validate_memory_path(self.repo_root, rel)
                    doc = read_json_bounded(checked_path)
                except RecoveryError as exc:
                    issues.append({"kind": "session-read-error", "location": rel, "detail": str(exc)})
                    continue
                if not isinstance(doc, dict):
                    issues.append({"kind": "session-invalid", "location": rel, "detail": "must be JSON object"})
                    continue
                if doc.get("schema_version") != SCHEMA_VERSION:
                    issues.append({
                        "kind": "incompatible-schema",
                        "location": rel,
                        "detail": f"expected {SCHEMA_VERSION}, got {doc.get('schema_version')!r}",
                    })
                if doc.get("project_id") != self.project_id:
                    issues.append({
                        "kind": "project-mismatch",
                        "location": rel,
                        "detail": f"expected {self.project_id!r}, got {doc.get('project_id')!r}",
                    })
                if doc.get("session_id") != sid:
                    issues.append({
                        "kind": "session-id-mismatch",
                        "location": rel,
                        "detail": f"filename {sid!r} != payload {doc.get('session_id')!r}",
                    })
                if not verify_content_checksum(doc):
                    issues.append({"kind": "session-checksum-mismatch", "location": rel, "detail": "SHA-256 mismatch"})

                records = doc.get("records")
                if not isinstance(records, list):
                    issues.append({"kind": "records-invalid", "location": rel, "detail": "records must be a list"})
                    continue

                local_ids: set[str] = set()
                superseded_map: dict[str, str] = {}
                for idx, rec in enumerate(records):
                    rloc = f"{rel}#records[{idx}]"
                    if not isinstance(rec, dict):
                        issues.append({"kind": "record-invalid", "location": rloc, "detail": "record must be a dict"})
                        continue
                    rid = rec.get("record_id")
                    if not isinstance(rid, str) or not rid:
                        issues.append({"kind": "record-id-missing", "location": rloc, "detail": "missing record_id"})
                    else:
                        if rid in local_ids:
                            issues.append({"kind": "duplicate-record-id", "location": rloc, "detail": f"duplicate {rid!r}"})
                        else:
                            local_ids.add(rid)
                        if rid in global_record_ids and global_record_ids[rid] != rel:
                            issues.append({
                                "kind": "duplicate-record-id-cross-session",
                                "location": rloc,
                                "detail": f"{rid!r} also exists in {global_record_ids[rid]}",
                            })
                        else:
                            global_record_ids[rid] = rel
                    if not verify_content_checksum(rec):
                        issues.append({"kind": "record-checksum-mismatch", "location": rloc, "detail": f"bad checksum for {rid!r}"})
                    if rec.get("record_type") not in MEMORY_RECORD_TYPES:
                        issues.append({"kind": "invalid-record-type", "location": rloc, "detail": repr(rec.get("record_type"))})
                    if rec.get("category") not in MEMORY_CATEGORIES:
                        issues.append({"kind": "invalid-category", "location": rloc, "detail": repr(rec.get("category"))})
                    if rec.get("sensitivity") not in SENSITIVITY_LEVELS:
                        issues.append({"kind": "invalid-sensitivity", "location": rloc, "detail": repr(rec.get("sensitivity"))})
                    sup = rec.get("superseded_by")
                    if sup is not None:
                        if not isinstance(sup, str):
                            issues.append({"kind": "invalid-superseded-by", "location": rloc, "detail": repr(sup)})
                        elif isinstance(rid, str):
                            superseded_map[rid] = sup
                    poison = detect_memory_poisoning(rec)
                    for finding in poison:
                        issues.append({
                            "kind": f"poisoning-{finding['kind']}",
                            "location": f"{rloc}:{finding['location']}",
                            "detail": finding["detail"],
                        })

                for src_id, dst_id in sorted(superseded_map.items()):
                    if dst_id not in local_ids:
                        issues.append({
                            "kind": "dangling-superseded-by",
                            "location": f"{rel}#{src_id}",
                            "detail": f"superseded_by references missing record {dst_id!r}",
                        })
                    elif dst_id == src_id:
                        issues.append({
                            "kind": "self-supersession",
                            "location": f"{rel}#{src_id}",
                            "detail": "record supersedes itself",
                        })
                    else:
                        visited = {src_id}
                        cur: str | None = dst_id
                        while cur is not None:
                            if cur in visited:
                                issues.append({
                                    "kind": "supersession-cycle",
                                    "location": f"{rel}#{src_id}",
                                    "detail": f"cycle detected at {cur!r}",
                                })
                                break
                            visited.add(cur)
                            cur = superseded_map.get(cur)

        valid = len(issues) == 0
        if valid:
            status = "ready"
        elif any(i["kind"] in {"incompatible-schema", "manifest-incompatible-schema"} for i in issues):
            status = "incompatible-checkpoint"
        elif any("mismatch" in i["kind"] or "corrupted" in i["kind"] or "read-error" in i["kind"] for i in issues):
            status = "corrupted-checkpoint"
        else:
            status = "conflict"

        return {
            "status": status,
            "valid": valid,
            "project_id": self.project_id,
            "manifest_valid": manifest_valid,
            "sessions_checked": sessions_checked,
            "archived_checked": archived_checked,
            "issues": issues,
            "warnings": warnings,
            "integrity_note": INTEGRITY_NOTE,
        }

    def archive_session(
        self,
        session_id: str,
        *,
        approval: MemoryApprovalPolicy = DEFAULT_MEMORY_APPROVAL,
        allow_unresolved: bool = False,
    ) -> dict[str, Any]:
        """Archive a session, refusing to discard unresolved required records unless allow_unresolved=True."""
        if not approval.allow_memory_writes:
            return {
                "status": "approval-required",
                "action": "archive-session",
                "session_id": session_id,
                "required_approval": "allow_memory_writes",
                "written": False,
                "warnings": ["archiving a session requires approval.allow_memory_writes=True"],
            }
        safe_id = validate_safe_id(session_id, "session_id")
        loaded = self.read_session(safe_id, archived=False)
        if loaded["status"] != "ready":
            return {
                "status": loaded["status"],
                "action": "archive-session",
                "session_id": safe_id,
                "written": False,
                "error": loaded.get("error", "session unavailable"),
            }
        unresolved = [r for r in loaded["records"] if _is_unresolved_required(r)]
        if unresolved and not allow_unresolved:
            return {
                "status": "blocked",
                "action": "archive-session",
                "session_id": safe_id,
                "written": False,
                "unresolved_required": [r["record_id"] for r in unresolved],
                "error": "unresolved required records present; pass allow_unresolved=True to archive",
            }
        self._write_session_doc(
            safe_id,
            loaded["records"],
            created_at=str(loaded["session"].get("created_at") or utc_now_iso()),
            metadata=dict(loaded["session"].get("metadata") or {}),
            archived=True,
            archived_at=utc_now_iso(),
        )
        src_rel = self._session_rel(safe_id, archived=False)
        _, src_path = validate_memory_path(self.repo_root, src_rel)
        if src_path.exists():
            os.unlink(src_path)
        existing_manifest, _ = self._load_manifest_raw()
        self._build_and_save_manifest(existing=existing_manifest)
        return {
            "status": "ready",
            "action": "archived",
            "session_id": safe_id,
            "archive_path": self._session_rel(safe_id, archived=True),
            "unresolved_required": [r["record_id"] for r in unresolved],
            "written": True,
            "integrity_note": INTEGRITY_NOTE,
        }

    def delete_session(
        self,
        session_id: str,
        *,
        approval: MemoryApprovalPolicy = DEFAULT_MEMORY_APPROVAL,
        archived: bool = False,
    ) -> dict[str, Any]:
        """Permanently delete a session file; requires explicit approval.allow_memory_delete=True."""
        if not approval.allow_memory_delete:
            return {
                "status": "approval-required",
                "action": "delete-session",
                "session_id": session_id,
                "required_approval": "allow_memory_delete",
                "deleted": False,
                "written": False,
                "warnings": ["deleting a session requires approval.allow_memory_delete=True"],
            }
        safe_id = validate_safe_id(session_id, "session_id")
        rel = self._session_rel(safe_id, archived=archived)
        _, path = validate_memory_path(self.repo_root, rel)
        if not path.exists() and not path.is_symlink():
            return {
                "status": "missing-checkpoint",
                "action": "delete-session",
                "session_id": safe_id,
                "archived": archived,
                "deleted": False,
                "written": False,
                "error": f"session not found: {safe_id}",
            }
        os.unlink(path)
        existing_manifest, _ = self._load_manifest_raw()
        self._build_and_save_manifest(existing=existing_manifest)
        return {
            "status": "ready",
            "action": "deleted",
            "session_id": safe_id,
            "archived": archived,
            "deleted": True,
            "written": True,
        }


__all__ = ["ARCHIVE_DIR_REL", "MANIFEST_REL", "SESSIONS_DIR_REL", "MemoryStore"]
