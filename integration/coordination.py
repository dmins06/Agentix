"""Lightweight multi-agent task coordination contracts (stdlib only).

Provides deterministic validation, compact worker context packages, worker
handoff validation, and targeted failure recovery. No background workers and
no autonomous swarm execution.
"""

from __future__ import annotations

import json
from collections import deque
from typing import Any

from integration.contracts import (
    TRUST_LABEL,
    IntegrationError,
    approx_tokens_from_bytes,
    normalize_rel_path,
    redact_sensitive,
    utf8_bytes,
)

TASK_STATUSES: tuple[str, ...] = (
    "planned",
    "ready",
    "in-progress",
    "blocked",
    "review",
    "validated",
    "completed",
)

_TASK_STATUS_SET = frozenset(TASK_STATUSES)

ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "planned": frozenset({"ready", "blocked"}),
    "ready": frozenset({"in-progress", "blocked", "planned"}),
    "in-progress": frozenset({"review", "blocked", "ready"}),
    "blocked": frozenset({"planned", "ready", "in-progress"}),
    "review": frozenset({"validated", "in-progress", "blocked"}),
    "validated": frozenset({"completed", "review", "in-progress", "blocked"}),
    "completed": frozenset(),
}

HANDOFF_REQUIRED_KEYS: tuple[str, ...] = (
    "task_id",
    "completed_work",
    "changed_files",
    "test_evidence",
    "blockers",
    "recommended_next_action",
)

DEFAULT_MAX_WORKERS = 8
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_CONTEXT_BYTES = 8192

HARD_MAX_WORKERS = 32
HARD_MAX_RETRIES = 5
HARD_MAX_CONTEXT_BYTES = 65536


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _paths_overlap(path_a: str, path_b: str) -> bool:
    """Return True if normalized POSIX paths are identical or one is a directory prefix."""
    return (
        path_a == path_b
        or path_a.startswith(path_b + "/")
        or path_b.startswith(path_a + "/")
    )


def _safe_normalize_owned(raw_path: str) -> tuple[str | None, str | None]:
    try:
        return normalize_rel_path(raw_path), None
    except IntegrationError as exc:
        return None, str(exc)


def is_valid_transition(current_status: str, next_status: str) -> bool:
    """Return True iff transitioning ``current_status -> next_status`` is permitted."""
    if current_status not in _TASK_STATUS_SET or next_status not in _TASK_STATUS_SET:
        return False
    return next_status in ALLOWED_TRANSITIONS[current_status]


def validate_status_transition(current_status: str, next_status: str) -> dict[str, Any]:
    """Validate a single task status transition with an explicit reason on rejection."""
    if current_status not in _TASK_STATUS_SET:
        return {
            "valid": False,
            "current_status": current_status,
            "next_status": next_status,
            "reason": f"invalid current status {current_status!r}; expected one of {list(TASK_STATUSES)}",
        }
    if next_status not in _TASK_STATUS_SET:
        return {
            "valid": False,
            "current_status": current_status,
            "next_status": next_status,
            "reason": f"invalid next status {next_status!r}; expected one of {list(TASK_STATUSES)}",
        }
    if next_status not in ALLOWED_TRANSITIONS[current_status]:
        allowed = sorted(ALLOWED_TRANSITIONS[current_status])
        return {
            "valid": False,
            "current_status": current_status,
            "next_status": next_status,
            "reason": (
                f"disallowed transition {current_status!r} -> {next_status!r}; "
                f"allowed targets: {allowed}"
            ),
        }
    return {
        "valid": True,
        "current_status": current_status,
        "next_status": next_status,
        "reason": "ok",
    }


def _detect_cycles_and_order(
    task_ids: list[str],
    deps_map: dict[str, list[str]],
) -> tuple[list[str], list[str]]:
    """Bounded 3-color DFS detecting dependency cycles and returning topological order."""
    # 0=unvisited, 1=visiting, 2=visited
    state: dict[str, int] = {tid: 0 for tid in task_ids}
    cycles: list[str] = []
    topo: list[str] = []
    max_steps = max(len(task_ids) * 4 + 16, 16)
    steps = 0

    for start in sorted(task_ids):
        if state[start] != 0:
            continue
        # Explicit stack: (node, dep_index)
        stack: list[tuple[str, int]] = [(start, 0)]
        path: list[str] = [start]
        state[start] = 1
        while stack:
            steps += 1
            if steps > max_steps:
                cycles.append("dependency cycle check exceeded bounded traversal limit")
                return sorted(set(cycles)), []
            node, idx = stack[-1]
            deps = deps_map.get(node, [])
            if idx < len(deps):
                stack[-1] = (node, idx + 1)
                dep = deps[idx]
                if dep not in state:
                    continue
                if state[dep] == 1:
                    cycle_start = path.index(dep) if dep in path else 0
                    cycle_chain = " -> ".join(path[cycle_start:] + [dep])
                    cycles.append(f"dependency cycle detected: {cycle_chain}")
                elif state[dep] == 0:
                    state[dep] = 1
                    path.append(dep)
                    stack.append((dep, 0))
            else:
                state[node] = 2
                topo.append(node)
                path.pop()
                stack.pop()

    return sorted(set(cycles)), topo


def validate_task_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate a multi-agent task manifest deterministically.

    Checks duplicate IDs, invalid statuses, missing dependencies, dependency
    cycles, overlapping file ownership across active/non-completed tasks
    (including directory prefix overlap), and bounded coordination limits.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(manifest, dict):
        return {
            "valid": False,
            "status": "error",
            "errors": [f"manifest must be a dict, got {type(manifest).__name__}"],
            "warnings": [],
            "summary": {},
        }

    # Bounded limits validation.
    limits = manifest.get("limits") if isinstance(manifest.get("limits"), dict) else {}
    max_workers = manifest.get("max_workers", limits.get("max_workers", DEFAULT_MAX_WORKERS))
    max_retries = manifest.get("max_retries", limits.get("max_retries", DEFAULT_MAX_RETRIES))
    max_context_bytes = manifest.get(
        "max_context_bytes", limits.get("max_context_bytes", DEFAULT_MAX_CONTEXT_BYTES)
    )

    if not _is_int(max_workers) or max_workers < 1 or max_workers > HARD_MAX_WORKERS:
        errors.append(
            f"max_workers must be an integer in [1, {HARD_MAX_WORKERS}], got {max_workers!r}"
        )
    if not _is_int(max_retries) or max_retries < 0 or max_retries > HARD_MAX_RETRIES:
        errors.append(
            f"max_retries must be an integer in [0, {HARD_MAX_RETRIES}], got {max_retries!r}"
        )
    if (
        not _is_int(max_context_bytes)
        or max_context_bytes < 256
        or max_context_bytes > HARD_MAX_CONTEXT_BYTES
    ):
        errors.append(
            f"max_context_bytes must be an integer in [256, {HARD_MAX_CONTEXT_BYTES}], "
            f"got {max_context_bytes!r}"
        )

    tasks = manifest.get("tasks")
    if not isinstance(tasks, list):
        errors.append("manifest['tasks'] must be a list")
        return {
            "valid": False,
            "status": "error",
            "errors": sorted(set(errors)),
            "warnings": sorted(set(warnings)),
            "summary": {},
        }

    seen_ids: set[str] = set()
    task_map: dict[str, dict[str, Any]] = {}
    deps_map: dict[str, list[str]] = {}
    owned_map: dict[str, list[str]] = {}
    active_count = 0
    completed_count = 0

    for idx, entry in enumerate(tasks):
        if not isinstance(entry, dict):
            errors.append(f"task at index {idx} must be a dict")
            continue
        tid = entry.get("task_id")
        if not isinstance(tid, str) or not tid.strip():
            errors.append(f"task at index {idx} missing valid string task_id")
            continue
        tid = tid.strip()
        if tid in seen_ids:
            errors.append(f"duplicate task_id: {tid}")
            continue
        seen_ids.add(tid)
        task_map[tid] = entry

        status = entry.get("status", "planned")
        if not isinstance(status, str) or status not in _TASK_STATUS_SET:
            errors.append(
                f"task {tid!r} has invalid status {status!r}; expected one of {list(TASK_STATUSES)}"
            )
        elif status == "completed":
            completed_count += 1
        elif status == "in-progress":
            active_count += 1

        raw_deps = entry.get("depends_on", [])
        if raw_deps is None:
            raw_deps = []
        if not isinstance(raw_deps, list):
            errors.append(f"task {tid!r} depends_on must be a list")
            deps_map[tid] = []
        else:
            norm_deps: list[str] = []
            for dep in raw_deps:
                if not isinstance(dep, str) or not dep.strip():
                    errors.append(f"task {tid!r} contains invalid dependency {dep!r}")
                else:
                    norm_deps.append(dep.strip())
            deps_map[tid] = sorted(set(norm_deps))

        raw_owned = entry.get("owned_files", [])
        if raw_owned is None:
            raw_owned = []
        if not isinstance(raw_owned, list):
            errors.append(f"task {tid!r} owned_files must be a list")
            owned_map[tid] = []
        else:
            norm_owned: list[str] = []
            for raw_path in raw_owned:
                norm_path, err = _safe_normalize_owned(raw_path)
                if err is not None or norm_path is None:
                    errors.append(f"task {tid!r} invalid owned_files path {raw_path!r}: {err}")
                else:
                    norm_owned.append(norm_path)
            owned_map[tid] = sorted(set(norm_owned))

    if _is_int(max_workers) and active_count > max_workers:
        errors.append(
            f"active in-progress tasks ({active_count}) exceed max_workers ({max_workers})"
        )

    # Check missing dependencies and self-dependencies.
    all_ids = sorted(task_map.keys())
    for tid in all_ids:
        for dep in deps_map.get(tid, []):
            if dep == tid:
                errors.append(f"task {tid!r} cannot depend on itself")
            elif dep not in task_map:
                errors.append(f"task {tid!r} depends on missing task {dep!r}")

    # Check dependency cycles via bounded DFS.
    cycle_errors, topo_order = _detect_cycles_and_order(all_ids, deps_map)
    errors.extend(cycle_errors)

    # Check overlapping file ownership across active/non-completed tasks.
    non_completed_ids = [
        tid for tid in all_ids if task_map[tid].get("status", "planned") != "completed"
    ]
    for i, tid_a in enumerate(non_completed_ids):
        files_a = owned_map.get(tid_a, [])
        for tid_b in non_completed_ids[i + 1 :]:
            files_b = owned_map.get(tid_b, [])
            for pa in files_a:
                for pb in files_b:
                    if _paths_overlap(pa, pb):
                        errors.append(
                            f"overlapping file ownership between {tid_a!r} ({pa}) "
                            f"and {tid_b!r} ({pb})"
                        )

    sorted_errors = sorted(set(redact_sensitive(e) for e in errors))
    sorted_warnings = sorted(set(redact_sensitive(w) for w in warnings))
    is_valid = len(sorted_errors) == 0
    return {
        "valid": is_valid,
        "status": "ok" if is_valid else "error",
        "errors": sorted_errors,
        "warnings": sorted_warnings,
        "summary": {
            "task_count": len(task_map),
            "completed_count": completed_count,
            "in_progress_count": active_count,
            "non_completed_count": len(non_completed_ids),
            "max_workers": max_workers,
            "max_retries": max_retries,
            "max_context_bytes": max_context_bytes,
            "topological_order": topo_order if not cycle_errors else [],
        },
    }


def build_worker_context(
    task_entry: dict[str, Any],
    *,
    shared_constraints: list[str] | tuple[str, ...] = (),
    max_bytes: int = 4096,
) -> dict[str, Any]:
    """Build a compact, bounded task-specific worker package.

    Contains ONLY the assigned task, constraints, owned files, dependencies,
    and acceptance criteria. Never broadcasts the full repository or unrelated tasks.
    """
    if not isinstance(task_entry, dict):
        raise IntegrationError(f"task_entry must be a dict, got {type(task_entry).__name__}")
    if not _is_int(max_bytes) or max_bytes < 1:
        raise IntegrationError(f"max_bytes must be a positive integer, got {max_bytes!r}")

    task_id = str(task_entry.get("task_id") or "").strip()
    if not task_id:
        raise IntegrationError("task_entry must contain a nonempty task_id")

    norm_owned: list[str] = []
    for raw_path in task_entry.get("owned_files") or []:
        norm_owned.append(normalize_rel_path(str(raw_path)))
    norm_owned = sorted(set(norm_owned))

    deps = sorted(
        {str(d).strip() for d in (task_entry.get("depends_on") or []) if str(d).strip()}
    )

    constraints: list[str] = []
    for c in shared_constraints:
        text = redact_sensitive(str(c).strip())
        if text and text not in constraints:
            constraints.append(text)
    for c in task_entry.get("constraints") or []:
        text = redact_sensitive(str(c).strip())
        if text and text not in constraints:
            constraints.append(text)

    acceptance = [
        redact_sensitive(str(item).strip())
        for item in (task_entry.get("acceptance_criteria") or [])
        if str(item).strip()
    ]

    package: dict[str, Any] = {
        "task_id": task_id,
        "title": redact_sensitive(str(task_entry.get("title") or "")),
        "description": redact_sensitive(str(task_entry.get("description") or "")),
        "status": str(task_entry.get("status") or "planned"),
        "role": redact_sensitive(str(task_entry.get("role") or "")),
        "constraints": constraints,
        "owned_files": norm_owned,
        "dependencies": deps,
        "acceptance_criteria": acceptance,
        "trust": TRUST_LABEL,
        "budget_bytes": max_bytes,
    }

    serialized = json.dumps(package, ensure_ascii=False, sort_keys=True, allow_nan=False)
    used_bytes = utf8_bytes(serialized)
    if used_bytes > max_bytes:
        return {
            "status": "insufficient-budget",
            "task_id": task_id,
            "trust": TRUST_LABEL,
            "budget_bytes": max_bytes,
            "required_bytes": used_bytes,
            "used_bytes": 0,
            "estimated_tokens": approx_tokens_from_bytes(used_bytes),
            "warnings": [
                f"worker context for {task_id!r} requires {used_bytes} bytes > max_bytes {max_bytes}"
            ],
        }

    package["status_code"] = "ok"
    package["used_bytes"] = used_bytes
    package["estimated_tokens"] = approx_tokens_from_bytes(used_bytes)
    return package


def validate_worker_handoff(handoff: dict[str, Any]) -> dict[str, Any]:
    """Validate required fields and integrity of a worker completion handoff."""
    if not isinstance(handoff, dict):
        return {
            "valid": False,
            "status": "error",
            "task_id": None,
            "missing_keys": list(HANDOFF_REQUIRED_KEYS),
            "errors": [f"handoff must be a dict, got {type(handoff).__name__}"],
            "warnings": [],
        }

    missing_keys = [key for key in HANDOFF_REQUIRED_KEYS if key not in handoff]
    errors: list[str] = []
    warnings: list[str] = []

    if missing_keys:
        errors.append(f"missing required handoff keys: {sorted(missing_keys)}")

    task_id = handoff.get("task_id")
    if "task_id" in handoff and (not isinstance(task_id, str) or not task_id.strip()):
        errors.append("handoff['task_id'] must be a nonempty string")

    if "completed_work" in handoff:
        cw = handoff["completed_work"]
        if isinstance(cw, str):
            if not cw.strip():
                errors.append("handoff['completed_work'] must not be empty")
        elif isinstance(cw, list):
            if not cw:
                errors.append("handoff['completed_work'] list must not be empty")
        else:
            errors.append("handoff['completed_work'] must be a string or list")

    if "changed_files" in handoff:
        cf = handoff["changed_files"]
        if not isinstance(cf, list):
            errors.append("handoff['changed_files'] must be a list")
        else:
            for raw_path in cf:
                _, err = _safe_normalize_owned(raw_path)
                if err is not None:
                    errors.append(f"invalid changed_files path {raw_path!r}: {err}")

    if "test_evidence" in handoff:
        te = handoff["test_evidence"]
        if not isinstance(te, dict):
            errors.append("handoff['test_evidence'] must be a dict")
        else:
            te_status = str(te.get("status", "")).strip().lower()
            failed = te.get("failed")
            passed = te.get("passed")
            if te_status == "passed":
                if _is_int(failed) and failed > 0:
                    errors.append(
                        f"contradictory test_evidence: status='passed' with failed={failed}"
                    )
                elif _is_int(passed) and passed == 0:
                    errors.append("contradictory test_evidence: status='passed' with passed=0")

    if "blockers" in handoff and not isinstance(handoff["blockers"], list):
        errors.append("handoff['blockers'] must be a list")

    if "recommended_next_action" in handoff:
        rna = handoff["recommended_next_action"]
        if not isinstance(rna, str) or not rna.strip():
            errors.append("handoff['recommended_next_action'] must be a nonempty string")

    sorted_errors = sorted(set(redact_sensitive(e) for e in errors))
    sorted_warnings = sorted(set(redact_sensitive(w) for w in warnings))
    is_valid = len(sorted_errors) == 0
    return {
        "valid": is_valid,
        "status": "ok" if is_valid else "error",
        "task_id": task_id.strip() if isinstance(task_id, str) and task_id.strip() else None,
        "missing_keys": sorted(missing_keys),
        "errors": sorted_errors,
        "warnings": sorted_warnings,
    }


def plan_failure_recovery(
    manifest: dict[str, Any],
    failed_task_id: str,
    *,
    retries_used: dict[str, int] | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict[str, Any]:
    """Plan targeted recovery for a failed worker without restarting the workflow.

    Preserves all ``completed`` task outputs, retries ONLY ``failed_task_id``
    when under ``max_retries``, and lists downstream blocked dependents.
    """
    if not isinstance(manifest, dict) or not isinstance(manifest.get("tasks"), list):
        raise IntegrationError("manifest must be a dict containing a 'tasks' list")
    if not isinstance(failed_task_id, str) or not failed_task_id.strip():
        raise IntegrationError("failed_task_id must be a nonempty string")
    if not _is_int(max_retries) or max_retries < 0 or max_retries > HARD_MAX_RETRIES:
        raise IntegrationError(
            f"max_retries must be an integer in [0, {HARD_MAX_RETRIES}], got {max_retries!r}"
        )

    failed_task_id = failed_task_id.strip()
    task_map: dict[str, dict[str, Any]] = {}
    reverse_deps: dict[str, list[str]] = {}
    for entry in manifest["tasks"]:
        if not isinstance(entry, dict):
            continue
        tid = entry.get("task_id")
        if not isinstance(tid, str) or not tid.strip():
            continue
        tid = tid.strip()
        task_map[tid] = entry
        reverse_deps.setdefault(tid, [])

    if failed_task_id not in task_map:
        raise IntegrationError(f"failed_task_id {failed_task_id!r} not found in manifest")

    for tid, entry in task_map.items():
        for dep in entry.get("depends_on") or []:
            if isinstance(dep, str) and dep.strip() in task_map:
                reverse_deps.setdefault(dep.strip(), []).append(tid)
    for tid in reverse_deps:
        reverse_deps[tid] = sorted(set(reverse_deps[tid]))

    # Transitive BFS for downstream dependents (bounded / cycle-safe).
    downstream: set[str] = set()
    queue: deque[str] = deque([failed_task_id])
    visited: set[str] = {failed_task_id}
    while queue:
        current = queue.popleft()
        for child in reverse_deps.get(current, []):
            if child not in visited:
                visited.add(child)
                downstream.add(child)
                queue.append(child)

    preserved_completed: list[str] = []
    blocked_dependents: list[str] = []
    warnings: list[str] = []

    for tid in sorted(task_map):
        if task_map[tid].get("status") == "completed":
            preserved_completed.append(tid)
            if tid in downstream:
                warnings.append(
                    f"downstream task {tid!r} is already completed; output preserved for manual verification"
                )

    for tid in sorted(downstream):
        if tid not in preserved_completed:
            blocked_dependents.append(tid)

    unaffected_tasks = sorted(
        tid
        for tid in task_map
        if tid != failed_task_id
        and tid not in downstream
        and tid not in preserved_completed
    )

    used_raw = (retries_used or {}).get(failed_task_id, 0)
    if not _is_int(used_raw) or used_raw < 0:
        raise IntegrationError(
            f"retries_used[{failed_task_id!r}] must be a non-negative integer, got {used_raw!r}"
        )

    can_retry = used_raw < max_retries
    if can_retry:
        action = "retry-task"
        retry_tasks = [failed_task_id]
        next_attempt = used_raw + 1
        escalate = False
    else:
        action = "escalate-manual-review"
        retry_tasks = []
        next_attempt = None
        escalate = True

    return {
        "status": "ok" if can_retry else "blocked",
        "failed_task_id": failed_task_id,
        "action": action,
        "escalate": escalate,
        "retry_tasks": retry_tasks,
        "retries_used": used_raw,
        "max_retries": max_retries,
        "retries_remaining": max(0, max_retries - used_raw),
        "next_attempt": next_attempt,
        "preserved_completed_tasks": preserved_completed,
        "blocked_dependents": blocked_dependents,
        "unaffected_tasks": unaffected_tasks,
        "restart_whole_workflow": False,
        "warnings": sorted(set(warnings)),
    }
