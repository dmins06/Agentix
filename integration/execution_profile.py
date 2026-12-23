"""Deterministic adaptive workflow execution profiles (pure stdlib, zero LLM calls).

Maps tasks onto four execution profiles — ``FAST``, ``STANDARD``, ``DEEP``, and
``RECOVERY`` — while preserving every mandatory ``diminn-workflow`` v1.2 gate
(focused testing, validation, review, user constraints, approval boundaries, and
no automatic commits or pushes).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

VALID_PROFILES = ("FAST", "STANDARD", "DEEP", "RECOVERY")
PROFILE_RANK = {"FAST": 0, "STANDARD": 1, "DEEP": 2, "RECOVERY": 3}

_SECURITY_RE = re.compile(
    r"\b(auth|token|hmac|oauth|jwt|crypto|encrypt|decrypt|secret|password|passwd|"
    r"permission|rbac|acl|injection|xss|csrf|ssrf|cve|vulnerab|security|sandbox|isolation)\b",
    re.IGNORECASE,
)
_DEEP_ARCH_RE = re.compile(
    r"\b(architect|schema\s+migration|schema\s+evolution|v1\s+to\s+v2|distributed|"
    r"refactor\s+across|transitive|cross[- ]module|multi[- ]module|breaking\s+change|"
    r"backward\s+compatib|concurrency|deadlock|race\s+condition|benchmark|optimization)\b",
    re.IGNORECASE,
)
_RECOVERY_RE = re.compile(
    r"\b(resume|recover|recovery|interrupted|continue\s+from|handoff|checkpoint|"
    r"previous\s+session|stale\s+context|incomplete\s+work|unfinished|pick\s+up\s+where)\b",
    re.IGNORECASE,
)
_FAST_HINT_RE = re.compile(
    r"\b(typo|docstring|comment|rename|single[- ]file|small\s+bug|minor\s+fix|formatting|"
    r"whitespace|readme\s+fix|quick\s+fix|log\s+message)\b",
    re.IGNORECASE,
)

# Exact mapping to original diminn-workflow v1.2 stages. Mandatory gates are never skipped.
WORKFLOW_STAGE_POLICY: dict[str, dict[str, Any]] = {
    "FAST": {
        "diminn_stages": ["define", "implement", "test", "review", "document"],
        "combined_stages": ["define+design+breakdown (inline)", "build-mvp+implement (direct)", "test+validate (focused)"],
        "mandatory_gates": ["focused-test", "validation", "review", "user-constraints", "approval-boundaries", "no-auto-commit"],
        "skip_optional": ["full-flowmap-init", "architecture-exploration", "unnecessary-knowledge-lookup", "recovery-scan"],
        "recommended_max_turns": 6,
    },
    "STANDARD": {
        "diminn_stages": ["define", "design", "breakdown", "implement", "test", "validate", "review", "document"],
        "combined_stages": ["design+breakdown (concise)"],
        "mandatory_gates": ["relevant-tests", "validation", "review", "user-constraints", "approval-boundaries", "no-auto-commit"],
        "skip_optional": ["full-repo-scan", "unnecessary-recovery-scan"],
        "recommended_max_turns": 9,
    },
    "DEEP": {
        "diminn_stages": [
            "define", "design", "breakdown", "build-mvp", "implement",
            "test", "refactor", "validate", "review", "commit-proposal", "document",
        ],
        "combined_stages": [],
        "mandatory_gates": [
            "impact-analysis", "regression-tests", "validation", "independent-review",
            "user-constraints", "approval-boundaries", "no-auto-commit",
        ],
        "skip_optional": [],
        "recommended_max_turns": 14,
    },
    "RECOVERY": {
        "diminn_stages": ["session-start", "define", "implement", "test", "validate", "review", "document"],
        "combined_stages": ["recovery-check+conflict-scan (preflight)"],
        "mandatory_gates": [
            "checkpoint-validation", "freshness-check", "conflict-check", "completed-work-preservation",
            "relevant-tests", "validation", "review", "user-constraints", "approval-boundaries", "no-auto-commit",
        ],
        "skip_optional": ["repeat-completed-work", "full-repo-scan"],
        "recommended_max_turns": 11,
    },
}

_ESCALATION_TRIGGERS: dict[str, list[str]] = {
    "FAST": [
        "More than 2 files require modification -> escalate to STANDARD",
        "Dependency fan-out >= 3 or public API contract changes -> escalate to DEEP",
        "Security-sensitive code discovered -> escalate to DEEP",
        "Prior checkpoint or interrupted work discovered -> escalate to RECOVERY",
        "Repeated test failures (>= 2) -> escalate to STANDARD",
    ],
    "STANDARD": [
        "More than 5 files or dependency fan-out >= 4 -> escalate to DEEP",
        "Security-sensitive code discovered -> escalate to DEEP",
        "Prior checkpoint or interrupted work discovered -> escalate to RECOVERY",
    ],
    "DEEP": [
        "Prior checkpoint or interrupted work discovered -> escalate to RECOVERY",
    ],
    "RECOVERY": [
        "Conflicts unresolved -> pause and request user approval",
    ],
}


def select_execution_profile(
    repo_root: Path,
    task: str,
    *,
    files: list[str] | tuple[str, ...] = (),
    symbols: list[str] | tuple[str, ...] = (),
    explicit_profile: str | None = None,
    budget_bytes: int = 8192,
    constraints: list[str] | tuple[str, ...] = (),
    source_file_count: int | None = None,
    has_checkpoint: bool = False,
    has_legacy_checkpoint: bool = False,
    specialized_hits: list[str] | tuple[str, ...] = (),
    has_flowmap: bool = False,
) -> dict[str, Any]:
    """Deterministically select a workflow execution profile without an LLM call."""
    _ = Path(repo_root)  # Retained for consistent signature across advisors.
    task_text = str(task or "")
    combined_text = " ".join([task_text, *constraints, *files, *symbols])

    if explicit_profile is not None and str(explicit_profile).strip().lower() != "auto":
        norm_override = str(explicit_profile).strip().upper()
        if norm_override not in VALID_PROFILES:
            raise ValueError(f"unsupported execution profile {explicit_profile!r}; expected auto or one of {VALID_PROFILES}")
        return {
            "profile": norm_override,
            "selection_mode": "explicit-override",
            "reason": f"Explicit user override selected {norm_override}.",
            "signals": {
                "explicit_override": norm_override,
                "budget_bytes": int(budget_bytes),
                "has_checkpoint": bool(has_checkpoint),
                "has_legacy_checkpoint": bool(has_legacy_checkpoint),
                "source_file_count": source_file_count,
                "specialized_hits": list(specialized_hits),
            },
            "workflow_stage_policy": dict(WORKFLOW_STAGE_POLICY[norm_override]),
            "escalation_triggers": list(_ESCALATION_TRIGGERS[norm_override]),
            "mandatory_preserved": True,
        }

    security_hit = bool(_SECURITY_RE.search(combined_text))
    deep_arch_hit = bool(_DEEP_ARCH_RE.search(combined_text))
    recovery_hit = bool(has_checkpoint or has_legacy_checkpoint or _RECOVERY_RE.search(task_text))
    fast_hint_hit = bool(_FAST_HINT_RE.search(task_text))
    file_count = source_file_count if source_file_count is not None else 0
    explicit_file_count = len([f for f in files if f])
    spec_count = len(specialized_hits)

    signals = {
        "security_hit": security_hit,
        "deep_arch_hit": deep_arch_hit,
        "recovery_hit": recovery_hit,
        "fast_hint_hit": fast_hint_hit,
        "has_checkpoint": bool(has_checkpoint),
        "has_legacy_checkpoint": bool(has_legacy_checkpoint),
        "has_flowmap": bool(has_flowmap),
        "source_file_count": file_count,
        "explicit_file_count": explicit_file_count,
        "specialized_hits": list(specialized_hits),
        "budget_bytes": int(budget_bytes),
    }

    if recovery_hit:
        profile = "RECOVERY"
        if has_checkpoint:
            reason = "Existing CheckpointStore state detected; use RECOVERY to preserve completed work and detect conflicts."
        elif has_legacy_checkpoint:
            reason = "Legacy checkpoint.json detected; use RECOVERY to inspect prior state before editing."
        else:
            reason = "Task indicates resumption/interrupted work; use RECOVERY profile."
    elif security_hit or deep_arch_hit or file_count >= 20 or explicit_file_count >= 5:
        profile = "DEEP"
        parts: list[str] = []
        if security_hit:
            parts.append("security-sensitive signal")
        if deep_arch_hit:
            parts.append("architecture/cross-module signal")
        if file_count >= 20:
            parts.append(f"large repo ({file_count} source files)")
        if explicit_file_count >= 5:
            parts.append(f"{explicit_file_count} explicit target files")
        reason = "DEEP profile selected due to " + ", ".join(parts) + "."
    elif (
        not spec_count
        and not has_flowmap
        and file_count <= 5
        and explicit_file_count <= 1
        and (fast_hint_hit or file_count <= 3)
    ):
        profile = "FAST"
        reason = (
            f"Small scope ({file_count} source files, no specialized domain or prior checkpoint); "
            "use FAST with focused test and review."
        )
    else:
        profile = "STANDARD"
        parts = []
        if spec_count:
            parts.append(f"specialized domain(s): {', '.join(specialized_hits)}")
        if file_count > 5:
            parts.append(f"{file_count} source files")
        if explicit_file_count > 1:
            parts.append(f"{explicit_file_count} explicit target files")
        if not parts:
            parts.append("moderate task scope")
        reason = "STANDARD profile selected due to " + ", ".join(parts) + "."

    return {
        "profile": profile,
        "selection_mode": "deterministic-auto",
        "reason": reason,
        "signals": signals,
        "workflow_stage_policy": dict(WORKFLOW_STAGE_POLICY[profile]),
        "escalation_triggers": list(_ESCALATION_TRIGGERS[profile]),
        "mandatory_preserved": True,
    }


def evaluate_escalation(
    current_profile: str,
    *,
    files_touched: list[str] | tuple[str, ...] = (),
    dependency_fanout: int = 0,
    security_signal: bool = False,
    has_checkpoint: bool = False,
    test_failures: int = 0,
) -> dict[str, Any]:
    """Evaluate whether runtime findings justify escalating to a stronger profile."""
    curr = str(current_profile).strip().upper()
    if curr not in VALID_PROFILES:
        raise ValueError(f"invalid current_profile {current_profile!r}; expected one of {VALID_PROFILES}")

    n_files = len(set(f for f in files_touched if f))
    reasons: list[str] = []
    target = curr

    if has_checkpoint and curr != "RECOVERY":
        target = "RECOVERY"
        reasons.append("Existing checkpoint discovered during execution.")
    elif curr == "FAST":
        if security_signal:
            target = "DEEP"
            reasons.append("Security-sensitive change detected.")
        elif dependency_fanout >= 3:
            target = "DEEP"
            reasons.append(f"High dependency fan-out ({dependency_fanout} >= 3).")
        elif n_files > 2:
            target = "STANDARD"
            reasons.append(f"Scope expanded to {n_files} files (> 2).")
        elif test_failures >= 2:
            target = "STANDARD"
            reasons.append(f"Repeated test failures ({test_failures} >= 2).")
    elif curr == "STANDARD":
        if security_signal:
            target = "DEEP"
            reasons.append("Security-sensitive change detected.")
        elif dependency_fanout >= 4:
            target = "DEEP"
            reasons.append(f"High dependency fan-out ({dependency_fanout} >= 4).")
        elif n_files > 5:
            target = "DEEP"
            reasons.append(f"Scope expanded to {n_files} files (> 5).")

    escalated = target != curr
    return {
        "from_profile": curr,
        "to_profile": target,
        "escalated": escalated,
        "reasons": reasons,
        "workflow_stage_policy": dict(WORKFLOW_STAGE_POLICY[target]),
    }


__all__ = [
    "PROFILE_RANK",
    "VALID_PROFILES",
    "WORKFLOW_STAGE_POLICY",
    "evaluate_escalation",
    "select_execution_profile",
]
