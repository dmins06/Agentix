"""Shared Phase 5 Context Recovery contracts, statuses, and data structures (stdlib only)."""

from __future__ import annotations

from dataclasses import dataclass

from ..contracts import (
    TOKEN_ESTIMATOR_LABEL,
    TRUST_LABEL,
    IntegrationError,
    approx_tokens_from_bytes,
    dumps_deterministic,
    normalize_rel_path,
    utf8_bytes,
)

SCHEMA_VERSION = 1
RECOVERY_VERSION = "0.5.0"
MEMORY_ROOT_REL = ".agentix/memory"

INTEGRITY_NOTE = (
    "SHA-256 checksums detect accidental corruption and content modification only; "
    "they do NOT prove cryptographic authorship or trusted origin."
)

RECOVERY_STATUSES = frozenset({
    "ready",
    "partial",
    "stale",
    "conflict",
    "missing-checkpoint",
    "corrupted-checkpoint",
    "incompatible-checkpoint",
    "insufficient-budget",
    "approval-required",
    "blocked",
    "error",
})

MEMORY_CATEGORIES = frozenset({
    "current-objective",
    "approved-constraint",
    "active-task",
    "completed-task",
    "pending-task",
    "technical-decision",
    "relevant-file",
    "relevant-symbol",
    "knowledge-ref",
    "test-evidence",
    "blocker",
    "approval-requirement",
    "next-action",
})

MEMORY_RECORD_TYPES = frozenset({
    "working-memory",
    "project-memory",
    "session-history",
    "technical-decision",
    "validation-evidence",
})

SNAPSHOT_MEMORY_STATES = frozenset({
    "current",
    "stale",
    "partially-stale",
    "unverifiable",
    "superseded",
})

TEST_FRESHNESS_STATES = frozenset({
    "passed-current",
    "passed-previous",
    "potentially-affected",
    "failed",
    "skipped",
    "not-executed",
    "unknown",
})

CONFLICT_CATEGORIES = frozenset({
    "task-state",
    "decision",
    "source-ref",
    "workflow-stage",
    "test-evidence",
    "approval-state",
    "project-identity",
    "schema-version",
    "memory-record",
    "platform-capability",
    "stale-vs-current",
})

HANDOFF_MODES = frozenset({
    "lead-to-worker",
    "worker-to-lead",
    "worker-replacement",
    "failed-worker-recovery",
    "cross-session",
})

SENSITIVITY_LEVELS = frozenset({"public", "internal", "private", "sensitive"})

MANDATORY_COMPACTION_FIELDS = (
    "objective",
    "constraints",
    "security",
    "approval_boundaries",
    "active_task",
    "incomplete_work",
    "failed_tests",
    "blockers",
    "decisions",
    "snapshot_id",
    "provenance",
    "next_action",
)

FORBIDDEN_MEMORY_KEYS = frozenset({
    "full_transcript",
    "conversation_transcript",
    "raw_transcript",
    "chain_of_thought",
    "hidden_reasoning",
    "internal_reasoning",
    "private_reasoning",
    "raw_env",
    "env_vars",
})


class RecoveryError(IntegrationError):
    """Structured error raised on recovery contract or security violations."""


@dataclass(frozen=True)
class MemoryApprovalPolicy:
    """Explicit opt-in permissions for persistent memory mutations (all False by default)."""

    allow_memory_writes: bool = False
    allow_memory_delete: bool = False
    allow_checkpoint_prune: bool = False
    allow_handoff_import: bool = False


DEFAULT_MEMORY_APPROVAL = MemoryApprovalPolicy()

__all__ = [
    "CONFLICT_CATEGORIES",
    "DEFAULT_MEMORY_APPROVAL",
    "FORBIDDEN_MEMORY_KEYS",
    "HANDOFF_MODES",
    "INTEGRITY_NOTE",
    "MANDATORY_COMPACTION_FIELDS",
    "MEMORY_CATEGORIES",
    "MEMORY_RECORD_TYPES",
    "MEMORY_ROOT_REL",
    "RECOVERY_STATUSES",
    "RECOVERY_VERSION",
    "SCHEMA_VERSION",
    "SENSITIVITY_LEVELS",
    "SNAPSHOT_MEMORY_STATES",
    "TEST_FRESHNESS_STATES",
    "TOKEN_ESTIMATOR_LABEL",
    "TRUST_LABEL",
    "MemoryApprovalPolicy",
    "RecoveryError",
    "approx_tokens_from_bytes",
    "dumps_deterministic",
    "normalize_rel_path",
    "utf8_bytes",
]
