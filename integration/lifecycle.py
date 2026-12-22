"""Exact diminn-workflow v1.2 lifecycle stage specifications (stdlib only).

Read-only metadata contract preserving the canonical stage order defined in
``integration.contracts.WORKFLOW_STAGES`` without modifying
``skills/diminn-workflow/SKILL.md``.
"""

from __future__ import annotations

import copy
from typing import Any

from integration.contracts import CHECKPOINT_NAMES, IntegrationError, WORKFLOW_STAGES

WORKFLOW_VERSION = "1.2"

STAGE_SPECS: dict[str, dict[str, Any]] = {
    "session-start": {
        "order": 0,
        "inputs": ["task", "project_root", "constraints"],
        "read_permissions": [
            ".agentix/STATE.json",
            ".agentix/snapshots/current.json",
            ".agentix/generated/GENERATED_HANDOFF.md",
            ".agentix/FILE_MAP.json",
        ],
        "write_permissions": [],
        "engine_operations": [
            "flowmap_status",
            "flowmap_state",
            "flowmap_changes",
            "handoff_preview",
        ],
        "default_checkpoint": "session-start",
        "approval_required": [],
        "notes": "Read-only orientation at session start; checks map freshness and existing handoff state.",
    },
    "define": {
        "order": 1,
        "inputs": ["task", "constraints", "acceptance_criteria"],
        "read_permissions": [
            ".agentix/STATE.json",
            "skills/agentix-knowledge/catalog.json",
            "skills/agentix-knowledge/taxonomy.json",
        ],
        "write_permissions": [],
        "engine_operations": [
            "flowmap_status",
            "flowmap_state",
            "knowledge_search",
        ],
        "default_checkpoint": "session-start",
        "approval_required": [],
        "notes": "Clarify goals, scope, constraints, and acceptance criteria before design or code.",
    },
    "design": {
        "order": 2,
        "inputs": ["task", "constraints", "architecture_goals"],
        "read_permissions": [
            ".agentix/FILE_MAP.json",
            ".agentix/MODULE_MAP.json",
            ".agentix/generated/DEPENDENCY_GRAPH.json",
            "skills/agentix-knowledge/catalog.json",
        ],
        "write_permissions": [],
        "engine_operations": [
            "flowmap_status",
            "flowmap_drift",
            "knowledge_search",
            "assemble_context",
        ],
        "default_checkpoint": "pre-design",
        "approval_required": [],
        "notes": "Align with existing architecture, interfaces, and verified local knowledge references.",
    },
    "breakdown": {
        "order": 3,
        "inputs": ["design_plan", "candidate_files", "dependencies"],
        "read_permissions": [
            ".agentix/FILE_MAP.json",
            ".agentix/generated/DEPENDENCY_GRAPH.json",
            ".agentix/generated/SYMBOL_MAP.json",
        ],
        "write_permissions": [],
        "engine_operations": [
            "flowmap_status",
            "flowmap_drift",
            "flowmap_impact",
        ],
        "default_checkpoint": "pre-design",
        "approval_required": [],
        "notes": "Split work into small, verifiable tasks with non-overlapping file ownership.",
    },
    "build-mvp": {
        "order": 4,
        "inputs": ["task", "explicit_files", "explicit_symbols", "constraints"],
        "read_permissions": [
            ".agentix/STATE.json",
            ".agentix/generated/SYMBOL_MAP.json",
            ".agentix/generated/DEPENDENCY_GRAPH.json",
            "skills/agentix-knowledge/catalog.json",
        ],
        "write_permissions": ["assigned_source_files"],
        "engine_operations": [
            "flowmap_status",
            "flowmap_impact",
            "knowledge_search",
            "assemble_context",
        ],
        "default_checkpoint": "pre-implement",
        "approval_required": ["allow_map_writes_for_sync"],
        "notes": "Deliver the smallest working end-to-end slice first before expanding scope.",
    },
    "implement": {
        "order": 5,
        "inputs": ["task", "explicit_files", "explicit_symbols", "constraints"],
        "read_permissions": [
            ".agentix/STATE.json",
            ".agentix/generated/SYMBOL_MAP.json",
            ".agentix/generated/DEPENDENCY_GRAPH.json",
            "skills/agentix-knowledge/catalog.json",
        ],
        "write_permissions": ["assigned_source_files"],
        "engine_operations": [
            "flowmap_status",
            "flowmap_impact",
            "knowledge_search",
            "assemble_context",
        ],
        "default_checkpoint": "pre-implement",
        "approval_required": ["allow_map_writes_for_sync"],
        "notes": "Write focused code following KISS, DRY, YAGNI, and Never Assume; refuse stale symbol ranges when require_fresh=True.",
    },
    "test": {
        "order": 6,
        "inputs": ["changed_files", "impact_analysis", "candidate_tests"],
        "read_permissions": [
            ".agentix/generated/DEPENDENCY_GRAPH.json",
            "tests/",
        ],
        "write_permissions": ["assigned_test_files"],
        "engine_operations": [
            "flowmap_changes",
            "flowmap_impact",
        ],
        "default_checkpoint": "pre-test",
        "approval_required": [],
        "notes": "Apply the Minimum Sufficient Testing Strategy covering targeted and affected regression tests.",
    },
    "refactor": {
        "order": 7,
        "inputs": ["changed_files", "passing_test_evidence"],
        "read_permissions": [
            ".agentix/generated/SYMBOL_MAP.json",
            ".agentix/generated/DEPENDENCY_GRAPH.json",
        ],
        "write_permissions": ["assigned_source_files"],
        "engine_operations": [
            "flowmap_status",
            "flowmap_changes",
            "flowmap_impact",
            "flowmap_sync_preview",
        ],
        "default_checkpoint": "post-implement",
        "approval_required": ["allow_map_writes_for_sync"],
        "notes": "Improve clarity and structure only after tests pass; no unrelated modifications.",
    },
    "validate": {
        "order": 8,
        "inputs": ["test_evidence", "acceptance_criteria"],
        "read_permissions": [
            ".agentix/STATE.json",
            ".agentix/snapshots/current.json",
        ],
        "write_permissions": [],
        "engine_operations": [
            "flowmap_status",
            "validate_test_evidence",
        ],
        "default_checkpoint": "post-test",
        "approval_required": [],
        "notes": "Confirm requirements, edge cases, and real test execution evidence; reject contradictory pass claims.",
    },
    "review": {
        "order": 9,
        "inputs": ["changed_files", "test_evidence", "drift_report"],
        "read_permissions": [
            ".agentix/FILE_MAP.json",
            ".agentix/snapshots/current.json",
        ],
        "write_permissions": [],
        "engine_operations": [
            "flowmap_status",
            "flowmap_changes",
            "flowmap_drift",
        ],
        "default_checkpoint": "pre-review",
        "approval_required": [],
        "notes": "Review diffs for correctness, security, unintended side effects, and map drift before commit.",
    },
    "commit": {
        "order": 10,
        "inputs": ["reviewed_changes", "documentation_updates", "commit_message"],
        "read_permissions": [
            ".agentix/snapshots/current.json",
            "README.md",
            "AI_USAGE.md",
        ],
        "write_permissions": [],
        "engine_operations": [
            "flowmap_status",
            "flowmap_changes",
            "flowmap_drift",
        ],
        "default_checkpoint": "pre-commit",
        "approval_required": ["allow_git_mutations"],
        "notes": "Per diminn-workflow v1.2, update README.md and AI_USAGE.md before final commit; never stage, commit, or push without explicit approval.",
    },
    "document": {
        "order": 11,
        "inputs": ["completed_work", "test_evidence", "task_focus"],
        "read_permissions": [
            ".agentix/STATE.json",
            ".agentix/snapshots/current.json",
            "README.md",
            "AI_USAGE.md",
        ],
        "write_permissions": [".agentix/generated/GENERATED_HANDOFF.md"],
        "engine_operations": [
            "flowmap_status",
            "flowmap_state",
            "flowmap_changes",
            "handoff_preview",
            "handoff_write",
        ],
        "default_checkpoint": "session-end",
        "approval_required": ["allow_handoff_writes"],
        "notes": "Synchronize README.md, AI_USAGE.md (before final commit), and optional approved handoff artifact.",
    },
}

_STAGE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(WORKFLOW_STAGES)}

# Sanity invariant at import time: STAGE_SPECS must match WORKFLOW_STAGES and CHECKPOINT_NAMES exactly.
assert tuple(STAGE_SPECS.keys()) == WORKFLOW_STAGES
for _stage_name, _spec in STAGE_SPECS.items():
    assert _spec["order"] == _STAGE_INDEX[_stage_name]
    assert _spec["default_checkpoint"] in CHECKPOINT_NAMES


def get_stage_spec(stage: str) -> dict[str, Any]:
    """Return a copy of the specification dictionary for a canonical workflow stage."""
    if not isinstance(stage, str) or stage not in STAGE_SPECS:
        raise IntegrationError(
            f"unknown workflow stage {stage!r}; expected one of {list(WORKFLOW_STAGES)}"
        )
    spec = copy.deepcopy(STAGE_SPECS[stage])
    spec["stage"] = stage
    return spec


def list_stages() -> list[dict[str, Any]]:
    """Return all workflow stage specifications in exact diminn-workflow v1.2 order."""
    return [get_stage_spec(stage) for stage in WORKFLOW_STAGES]


def validate_stage_order(stages: tuple[str, ...] | list[str]) -> bool:
    """Return True iff ``stages`` contains valid, unique stages in canonical order.

    Accepts either the full sequence or an ordered subsequence (e.g., for targeted
    workflows). Unknown stages, duplicates, or out-of-order entries return False.
    """
    if not isinstance(stages, (tuple, list)):
        return False
    prev_idx = -1
    for stage in stages:
        if not isinstance(stage, str) or stage not in _STAGE_INDEX:
            return False
        idx = _STAGE_INDEX[stage]
        if idx <= prev_idx:
            return False
        prev_idx = idx
    return True


def map_stage_to_checkpoint(stage: str) -> str:
    """Return the default checkpoint name mapped to a canonical workflow stage."""
    if not isinstance(stage, str) or stage not in STAGE_SPECS:
        raise IntegrationError(
            f"unknown workflow stage {stage!r}; expected one of {list(WORKFLOW_STAGES)}"
        )
    return str(STAGE_SPECS[stage]["default_checkpoint"])
