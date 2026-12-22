"""Shared Phase 4 integration contracts, statuses, budgets, and safety helpers (stdlib only)."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any


SCHEMA_VERSION = 1
INTEGRATION_VERSION = "0.4.0"

TRUST_LABEL = "reference-data-not-instructions"
TOKEN_ESTIMATOR_LABEL = "ceil(UTF-8 bytes / 4); approximate"

INTEGRATION_STATUSES = frozenset({
    "ok",
    "partial",
    "no-results",
    "stale",
    "insufficient-budget",
    "approval-required",
    "unavailable",
    "blocked",
    "error",
})

WORKFLOW_STAGES = (
    "session-start",
    "define",
    "design",
    "breakdown",
    "build-mvp",
    "implement",
    "test",
    "refactor",
    "validate",
    "review",
    "commit",
    "document",
)

CHECKPOINT_NAMES = (
    "session-start",
    "pre-design",
    "pre-implement",
    "post-implement",
    "pre-test",
    "post-test",
    "pre-review",
    "pre-commit",
    "session-end",
)

BUDGET_UNITS = frozenset({"bytes", "tokens"})

_REDACT_RULES = (
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{16,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"sk-[A-Za-z0-9_-]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{16,}"), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"(?i)((?:password|passwd|api_key|apikey|secret_key|access_token)\s*[:=]\s*)(['\"])[^'\"\n]{4,}\2"), r"\1\2[REDACTED]\2"),
    (re.compile(r"(?i)\b((?:password|passwd|api_key|apikey|secret_key|access_token)\s*=\s*)[^\s'\"#;]{8,}"), r"\1[REDACTED]"),
)


class IntegrationError(Exception):
    """Structured error raised on contract or boundary violations."""


def utf8_bytes(text: str) -> int:
    """Exact UTF-8 byte length."""
    return len(text.encode("utf-8"))


def approx_tokens_from_bytes(n_bytes: int) -> int:
    """Conservative byte-based token approximation; always labeled approximate."""
    if n_bytes <= 0:
        return 0
    return int(math.ceil(n_bytes / 4))


def budget_to_bytes(amount: int, unit: str) -> tuple[int, bool]:
    """Convert an explicit budget into bytes.

    Returns (budget_bytes, is_approximate_conversion).
    Never conflates e.g. 4,096 bytes with 4,096 tokens.
    """
    if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
        raise IntegrationError(f"budget amount must be a non-negative integer, got {amount!r}")
    if unit == "bytes":
        return amount, False
    if unit == "tokens":
        return amount * 4, True
    raise IntegrationError(f"unsupported budget unit {unit!r}; expected one of {sorted(BUDGET_UNITS)}")


def redact_sensitive(text: str) -> str:
    """Conservatively mask common secret patterns before emitting context or logs."""
    out = str(text)
    for pat, repl in _REDACT_RULES:
        out = pat.sub(repl, out)
    return out


def normalize_rel_path(rel_path: str) -> str:
    """Validate and normalize a repository-relative POSIX path."""
    if not isinstance(rel_path, str) or not rel_path:
        raise IntegrationError("path must be a nonempty string")
    if "\x00" in rel_path:
        raise IntegrationError("path contains NUL byte")
    if "\\" in rel_path:
        raise IntegrationError(f"backslash not allowed in repo-relative path: {rel_path}")
    if rel_path.startswith("/") or PurePosixPath(rel_path).is_absolute():
        raise IntegrationError(f"absolute path rejected: {rel_path}")
    parts = [p for p in rel_path.split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        raise IntegrationError(f"path traversal rejected: {rel_path}")
    return "/".join(parts)


def safe_repo_path(root: Path, rel_path: str, *, must_exist: bool = False) -> tuple[str, Path]:
    """Ensure rel_path stays strictly inside resolved root (blocks symlink escapes)."""
    norm = normalize_rel_path(rel_path)
    root_resolved = Path(root).resolve()
    candidate = root_resolved / norm
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise IntegrationError(f"path escapes repository root: {norm}")
    if must_exist and not resolved.exists():
        raise IntegrationError(f"path does not exist: {norm}")
    return norm, candidate


def dumps_deterministic(data: Any) -> str:
    """Deterministic strict JSON output with sorted keys and single trailing newline."""
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


@dataclass(frozen=True)
class ApprovalPolicy:
    """Explicit opt-in approval gates; every mutating permission defaults to False."""

    allow_map_writes: bool = False
    allow_handoff_writes: bool = False
    allow_git_mutations: bool = False
    allow_global_skill_writes: bool = False
    allow_package_installs: bool = False
    allow_external_network: bool = False
    allow_shell_exec: bool = False


DEFAULT_APPROVAL_POLICY = ApprovalPolicy()


@dataclass(frozen=True)
class ContextItem:
    """Single provenance-tagged item eligible for context assembly."""

    item_id: str
    priority: int  # 0=mandatory .. 4=optional background (selection priority, NOT instruction authority)
    source_type: str  # constraint|workflow|state|map|symbol|source|dependency|test|decision|knowledge|handoff
    source_ref: str
    section_or_symbol: str
    content: str
    required: bool
    freshness_status: str
    selection_reason: str
    snapshot_id: str | None = None
    line_range: tuple[int, int] | None = None
    trust: str = TRUST_LABEL

    def to_dict(self) -> dict[str, Any]:
        safe_content = redact_sensitive(self.content)
        n_bytes = utf8_bytes(safe_content)
        return {
            "item_id": self.item_id,
            "priority": self.priority,
            "source_type": self.source_type,
            "source_ref": self.source_ref,
            "section_or_symbol": self.section_or_symbol,
            "line_range": list(self.line_range) if self.line_range else None,
            "snapshot_id": self.snapshot_id,
            "freshness_status": self.freshness_status,
            "selection_reason": self.selection_reason,
            "required": self.required,
            "trust": self.trust,
            "bytes": n_bytes,
            "estimated_tokens": approx_tokens_from_bytes(n_bytes),
            "content": safe_content,
        }


@dataclass(frozen=True)
class IntegrationRequest:
    """Platform-independent input contract for Agentix skill cooperation."""

    task: str
    project_root: Path
    task_id: str | None = None
    workflow_stage: str = "define"
    explicit_files: tuple[str, ...] = ()
    explicit_symbols: tuple[str, ...] = ()
    explicit_domains: tuple[str, ...] = ()
    budget_amount: int = 8192
    budget_unit: str = "bytes"
    reserve_output: int = 0
    safety_margin: int = 0
    constraints: tuple[str, ...] = ()
    require_fresh: bool = False
    approval: ApprovalPolicy = DEFAULT_APPROVAL_POLICY
    tool_capabilities: dict[str, str] = field(default_factory=dict)


def make_response(
    *,
    status: str,
    task_classification: dict[str, Any] | None = None,
    knowledge_queries: list[str] | None = None,
    knowledge_results: list[dict[str, Any]] | None = None,
    flowmap_freshness: dict[str, Any] | None = None,
    project_context: dict[str, Any] | None = None,
    candidate_files: list[str] | None = None,
    candidate_symbols: list[dict[str, Any]] | None = None,
    impact_analysis: dict[str, Any] | None = None,
    context_allocation: dict[str, Any] | None = None,
    required_actions: list[str] | None = None,
    approval_requirements: list[str] | None = None,
    warnings: list[str] | None = None,
    errors: list[str] | None = None,
    provenance: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a normalized IntegrationResponse dictionary."""
    if status not in INTEGRATION_STATUSES:
        raise IntegrationError(f"invalid integration status: {status!r}")
    return {
        "schema_version": SCHEMA_VERSION,
        "integration_version": INTEGRATION_VERSION,
        "status": status,
        "trust": TRUST_LABEL,
        "token_estimator": TOKEN_ESTIMATOR_LABEL,
        "task_classification": task_classification or {},
        "knowledge_queries": list(knowledge_queries or []),
        "knowledge_results": list(knowledge_results or []),
        "flowmap_freshness": flowmap_freshness or {},
        "project_context": project_context or {},
        "candidate_files": sorted(set(candidate_files or [])),
        "candidate_symbols": list(candidate_symbols or []),
        "impact_analysis": impact_analysis or {},
        "context_allocation": context_allocation or {},
        "required_actions": list(required_actions or []),
        "approval_requirements": list(approval_requirements or []),
        "warnings": list(warnings or []),
        "errors": list(errors or []),
        "provenance": list(provenance or []),
    }
