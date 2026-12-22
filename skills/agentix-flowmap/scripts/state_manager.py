"""Read-only project state recovery and honest test-evidence tracking for FlowMap."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

try:
    from . import flowmap_common as common
    from . import check_freshness as freshness_mod
except ImportError:
    _SCRIPT_DIR = str(Path(__file__).resolve().parent)
    if _SCRIPT_DIR not in sys.path:
        sys.path.insert(0, _SCRIPT_DIR)
    import flowmap_common as common
    import check_freshness as freshness_mod


_STATE_REL_PATH = ".agentix/STATE.json"
_DECISIONS_REL_PATH = ".agentix/DECISIONS.md"
_HANDOFF_REL_PATH = ".agentix/HANDOFF.md"
_TASKS_DIR_REL_PATH = ".agentix/tasks"

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")

_ACTIVE_STATUSES = frozenset({"active", "in-progress", "in_progress", "review", "running"})
_COMPLETED_STATUSES = frozenset({"complete", "completed", "done", "validated"})
_BLOCKED_STATUSES = frozenset({"blocked", "failed"})
_PENDING_STATUSES = frozenset({"not-started", "not_started", "pending", "planned", "todo"})
_VALID_TEST_STATUSES = frozenset({"error", "failed", "partial", "passed", "skipped", "unknown"})


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _clean_text(value: Any, *, max_len: int = 500) -> str:
    text = common.redact_secrets(str(value)).strip()
    text = re.sub(r"\s+", " ", text)
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def _has_validation_evidence(raw: Any) -> bool:
    if raw is None:
        return False
    if isinstance(raw, str):
        return bool(raw.strip())
    if isinstance(raw, (list, dict, tuple, set)):
        return len(raw) > 0
    return bool(raw)


def _normalize_str_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: set[str] = set()
    for item in raw:
        if isinstance(item, str) and item.strip():
            out.add(_clean_text(item))
    return sorted(out)


def record_test_evidence(
    command: str,
    status: str,
    *,
    passed: int,
    failed: int,
    skipped: int,
    snapshot_id: str | None,
    timestamp: str | None = None,
    environment: str = "",
) -> dict[str, Any]:
    """Build a validated, honest test-evidence record bound to a snapshot ID.

    Refuses negative/boolean counts and contradictory pass claims. Marks
    ``stale=False`` only when a nonempty ``snapshot_id`` is provided so that
    evidence can be tied to the exact snapshot under test.
    """
    if not isinstance(command, str) or not command.strip():
        raise common.FlowMapError("command must be a nonempty string")
    if not isinstance(status, str) or status.lower() not in _VALID_TEST_STATUSES:
        raise common.FlowMapError(
            f"invalid test status {status!r}; expected one of {sorted(_VALID_TEST_STATUSES)}"
        )
    norm_status = status.lower()

    for label, count in (("passed", passed), ("failed", failed), ("skipped", skipped)):
        if not _is_nonneg_int(count):
            raise common.FlowMapError(f"{label} count must be a non-negative integer, got {count!r}")

    if norm_status == "passed":
        if failed > 0:
            raise common.FlowMapError("status cannot be 'passed' when failed > 0")
        if passed == 0:
            raise common.FlowMapError("status cannot be 'passed' when passed == 0")

    if snapshot_id is not None and (not isinstance(snapshot_id, str) or not snapshot_id.strip()):
        raise common.FlowMapError("snapshot_id must be a nonempty string or None")

    norm_snap = snapshot_id.strip() if isinstance(snapshot_id, str) else None
    ts = timestamp.strip() if isinstance(timestamp, str) and timestamp.strip() else common.utc_now_iso()
    redacted_cmd = _clean_text(command, max_len=1000)
    redacted_env = _clean_text(environment, max_len=500) if isinstance(environment, str) and environment.strip() else ""

    if norm_snap is None:
        stale = True
        freshness_reason = "no snapshot_id recorded; test evidence cannot be verified against a snapshot"
    else:
        stale = False
        freshness_reason = "recorded against specified snapshot_id"

    return {
        "command": redacted_cmd,
        "commands": [redacted_cmd],
        "environment": redacted_env,
        "failed": failed,
        "freshness_reason": freshness_reason,
        "passed": passed,
        "skipped": skipped,
        "snapshot_id": norm_snap,
        "stale": stale,
        "status": norm_status,
        "timestamp": ts,
        "total": passed + failed + skipped,
    }


def evaluate_test_freshness(evidence: dict[str, Any], current_snapshot_id: str | None) -> dict[str, Any]:
    """Compare recorded test evidence snapshot ID against ``current_snapshot_id``.

    Flags evidence as stale whenever snapshot IDs differ or cannot be verified.
    """
    if not isinstance(evidence, dict):
        return {
            "current_snapshot_id": current_snapshot_id,
            "evidence_status": "missing",
            "reason": "no structured test evidence object available",
            "recorded_snapshot_id": None,
            "stale": True,
            "status": "unverified",
        }

    raw_rec = evidence.get("snapshot_id")
    if raw_rec is None:
        raw_rec = evidence.get("recorded_snapshot_id")
    rec_snap = raw_rec.strip() if isinstance(raw_rec, str) and raw_rec.strip() else None
    cur_snap = (
        current_snapshot_id.strip()
        if isinstance(current_snapshot_id, str) and current_snapshot_id.strip()
        else None
    )
    ev_status = str(evidence.get("status", "unknown")).lower()

    if rec_snap is None:
        return {
            "current_snapshot_id": cur_snap,
            "evidence_status": ev_status,
            "reason": "test evidence has no recorded snapshot_id; freshness cannot be verified",
            "recorded_snapshot_id": None,
            "stale": True,
            "status": "unverified",
        }

    if cur_snap is None:
        return {
            "current_snapshot_id": None,
            "evidence_status": ev_status,
            "reason": "current snapshot_id is unavailable; recorded test evidence cannot be confirmed fresh",
            "recorded_snapshot_id": rec_snap,
            "stale": True,
            "status": "unverified",
        }

    if rec_snap != cur_snap:
        return {
            "current_snapshot_id": cur_snap,
            "evidence_status": ev_status,
            "reason": f"snapshot mismatch: tests ran on {rec_snap[:12]} but current snapshot is {cur_snap[:12]}",
            "recorded_snapshot_id": rec_snap,
            "stale": True,
            "status": "stale",
        }

    return {
        "current_snapshot_id": cur_snap,
        "evidence_status": ev_status,
        "reason": "recorded test snapshot_id matches current snapshot_id",
        "recorded_snapshot_id": rec_snap,
        "stale": False,
        "status": "fresh",
    }


def _extract_decisions_summary(root: Path, limitations: list[str]) -> list[str]:
    try:
        _norm, dec_path = common.safe_rel_path(root, _DECISIONS_REL_PATH)
    except common.FlowMapError as exc:
        limitations.append(f"decisions-path-rejected: {exc}")
        return []
    if not dec_path.exists() or not dec_path.is_file():
        return []
    try:
        text = dec_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        limitations.append(f"decisions-read-error: {type(exc).__name__}")
        return []

    headings: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if not match:
            continue
        title = _clean_text(match.group(2), max_len=200)
        if title and title not in seen:
            seen.add(title)
            headings.append(title)
    return headings


def _load_tasks(
    root: Path,
    limitations: list[str],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[str],
    list[str],
]:
    """Load and classify tasks from ``.agentix/tasks/*.json`` strictly read-only."""
    active: list[dict[str, Any]] = []
    completed: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    blockers: set[str] = set()
    constraints: set[str] = set()

    try:
        _norm, tasks_dir = common.safe_rel_path(root, _TASKS_DIR_REL_PATH)
    except common.FlowMapError as exc:
        limitations.append(f"tasks-dir-rejected: {exc}")
        return active, completed, pending, blocked, warnings, [], []

    if not tasks_dir.exists() or not tasks_dir.is_dir():
        return active, completed, pending, blocked, warnings, [], []

    json_files = sorted(
        (p.name for p in tasks_dir.iterdir() if p.name.endswith(".json")),
    )
    for filename in json_files:
        rel_path = f"{_TASKS_DIR_REL_PATH}/{filename}"
        try:
            norm, target = common.safe_rel_path(root, rel_path)
        except common.FlowMapError as exc:
            limitations.append(f"task-file-rejected ({filename}): {exc}")
            continue
        if not target.is_file():
            continue
        try:
            payload = common.read_json_strict(target)
        except common.FlowMapError as exc:
            limitations.append(f"invalid-task-manifest ({norm}): {exc}")
            continue

        raw_tasks: list[Any]
        if isinstance(payload, dict) and isinstance(payload.get("tasks"), list):
            raw_tasks = payload["tasks"]
        elif isinstance(payload, list):
            raw_tasks = payload
        elif isinstance(payload, dict) and "id" in payload and "status" in payload:
            raw_tasks = [payload]
        else:
            limitations.append(f"unrecognized-task-manifest-shape ({norm})")
            continue

        for item in raw_tasks:
            if not isinstance(item, dict):
                continue
            task_id = _clean_text(item.get("id", "unknown"), max_len=120)
            raw_status = str(item.get("status", "planned")).strip().lower()
            scope = _clean_text(item.get("scope", item.get("title", "")), max_len=300)
            owned_paths = sorted(
                common.normalize_rel_path(p)
                for p in item.get("owned_paths", [])
                if isinstance(p, str) and p.strip()
                and not p.startswith("/")
                and ".." not in p.split("/")
                and "\\" not in p
            ) if isinstance(item.get("owned_paths"), list) else []
            task_blockers = _normalize_str_list(item.get("blockers"))
            blockers.update(task_blockers)
            constraints.update(_normalize_str_list(item.get("constraints")))

            raw_evidence = item.get("validation_evidence")
            has_evidence = _has_validation_evidence(raw_evidence)
            evidence_text = _clean_text(raw_evidence, max_len=400) if has_evidence else ""

            entry = {
                "blockers": task_blockers,
                "evidence_present": has_evidence,
                "id": task_id,
                "owned_paths": owned_paths,
                "role": _clean_text(item.get("role", ""), max_len=120),
                "scope": scope,
                "source": norm,
                "status": raw_status,
                "validation_evidence": evidence_text,
            }

            if raw_status in _COMPLETED_STATUSES:
                completed.append(entry)
                if not has_evidence:
                    warnings.append({
                        "reason": (
                            f"task '{task_id}' is marked '{raw_status}' without validation_evidence; "
                            "completion must not be inferred from file existence or edits alone"
                        ),
                        "source": norm,
                        "status": raw_status,
                        "task_id": task_id,
                    })
            elif raw_status in _ACTIVE_STATUSES:
                active.append(entry)
            elif raw_status in _BLOCKED_STATUSES or task_blockers:
                blocked.append(entry)
            elif raw_status in _PENDING_STATUSES:
                pending.append(entry)
            else:
                limitations.append(f"unknown-task-status ({task_id}): {raw_status}")
                pending.append(entry)

    key_fn = lambda t: (t["id"], t["source"])
    return (
        sorted(active, key=key_fn),
        sorted(completed, key=key_fn),
        sorted(pending, key=key_fn),
        sorted(blocked, key=key_fn),
        sorted(warnings, key=lambda w: (w["task_id"], w["source"])),
        sorted(blockers),
        sorted(constraints),
    )


def _extract_changed_files(freshness: dict[str, Any] | None) -> list[str]:
    if not isinstance(freshness, dict):
        return []
    summary = freshness.get("changed_summary")
    if not isinstance(summary, dict):
        return []
    paths: set[str] = set()
    for bucket in ("added", "modified", "deleted", "config_changes"):
        items = summary.get(bucket)
        if isinstance(items, list):
            for p in items:
                if isinstance(p, str) and p.strip():
                    paths.add(p)
    renamed = summary.get("renamed")
    if isinstance(renamed, list):
        for entry in renamed:
            if isinstance(entry, dict):
                for key in ("from", "to", "old_path", "new_path", "path"):
                    val = entry.get(key)
                    if isinstance(val, str) and val.strip():
                        paths.add(val)
            elif isinstance(entry, str) and entry.strip():
                paths.add(entry)
    return sorted(paths)


def _derive_affected_modules(changed_files: list[str]) -> list[str]:
    modules: set[str] = set()
    for rel in changed_files:
        parts = rel.split("/")
        if len(parts) <= 1:
            modules.add(parts[0])
        elif len(parts) == 2:
            modules.add(parts[0])
        else:
            modules.add("/".join(parts[:2]))
    return sorted(modules)


def _build_test_evidence(
    state_json: dict[str, Any] | None,
    current_snapshot_id: str | None,
) -> dict[str, Any]:
    raw_ev: dict[str, Any] | None = None
    if isinstance(state_json, dict):
        if isinstance(state_json.get("test_evidence"), dict):
            raw_ev = state_json["test_evidence"]
        elif isinstance(state_json.get("validation"), dict):
            raw_ev = state_json["validation"]

    if raw_ev is None:
        fresh_eval = evaluate_test_freshness({}, current_snapshot_id)
        return {
            "commands": [],
            "environment": "",
            "evidence_ref": "",
            "failed": None,
            "freshness_reason": "no test evidence recorded in .agentix/STATE.json",
            "freshness_status": fresh_eval["status"],
            "passed": None,
            "recorded_snapshot_id": None,
            "skipped": None,
            "snapshot_id": None,
            "stale": True,
            "status": "unknown",
            "timestamp": None,
        }

    commands: list[str] = []
    raw_cmds = raw_ev.get("commands")
    if isinstance(raw_cmds, list):
        commands = [_clean_text(c, max_len=500) for c in raw_cmds if isinstance(c, str) and c.strip()]
    elif isinstance(raw_ev.get("command"), str) and raw_ev["command"].strip():
        commands = [_clean_text(raw_ev["command"], max_len=500)]

    fresh_eval = evaluate_test_freshness(raw_ev, current_snapshot_id)
    ev_status = str(raw_ev.get("status", "unknown")).strip().lower()
    raw_rec = raw_ev.get("snapshot_id") or raw_ev.get("recorded_snapshot_id")
    rec_snap = raw_rec.strip() if isinstance(raw_rec, str) and raw_rec.strip() else None

    return {
        "commands": commands,
        "environment": _clean_text(raw_ev.get("environment", ""), max_len=300) if raw_ev.get("environment") else "",
        "evidence_ref": _clean_text(raw_ev.get("evidence", ""), max_len=300) if raw_ev.get("evidence") else "",
        "failed": raw_ev.get("failed") if _is_nonneg_int(raw_ev.get("failed")) else None,
        "freshness_reason": fresh_eval["reason"],
        "freshness_status": fresh_eval["status"],
        "passed": raw_ev.get("passed") if _is_nonneg_int(raw_ev.get("passed")) else None,
        "recorded_snapshot_id": rec_snap,
        "skipped": raw_ev.get("skipped") if _is_nonneg_int(raw_ev.get("skipped")) else None,
        "snapshot_id": rec_snap,
        "stale": fresh_eval["stale"],
        "status": ev_status,
        "timestamp": _clean_text(raw_ev["timestamp"], max_len=64) if isinstance(raw_ev.get("timestamp"), str) and raw_ev["timestamp"].strip() else None,
    }


def load_project_state(
    root: Path,
    *,
    snapshot: dict[str, Any] | None = None,
    freshness: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load structured recovery state strictly read-only from ``root``."""
    root_resolved = Path(root).resolve()
    limitations: list[str] = []
    blockers: set[str] = set()
    constraints: set[str] = set()

    # Load .agentix/STATE.json (optional, read-only)
    state_json: dict[str, Any] | None = None
    try:
        _norm, state_path = common.safe_rel_path(root_resolved, _STATE_REL_PATH)
        if not state_path.exists():
            limitations.append("state-file-missing")
        elif not state_path.is_file():
            limitations.append("state-file-not-regular")
        else:
            parsed = common.read_json_strict(state_path)
            if isinstance(parsed, dict):
                state_json = parsed
            else:
                limitations.append("state-file-invalid-root")
    except common.FlowMapError as exc:
        limitations.append(f"state-file-error: {exc}")

    # Load snapshot (optional, read-only)
    snap_obj = snapshot
    if snap_obj is None:
        try:
            _norm, snap_path = common.safe_rel_path(root_resolved, common.SNAPSHOT_REL_PATH)
            if snap_path.exists() and snap_path.is_file():
                parsed_snap = common.read_json_strict(snap_path)
                if isinstance(parsed_snap, dict):
                    snap_obj = parsed_snap
        except common.FlowMapError as exc:
            limitations.append(f"snapshot-read-error: {exc}")

    # Detect interrupted sync recovery marker
    sync_interrupted = False
    try:
        _norm, marker_path = common.safe_rel_path(root_resolved, common.RECOVERY_MARKER_REL_PATH)
        if marker_path.exists():
            sync_interrupted = True
            blockers.add("interrupted FlowMap sync detected (.agentix/snapshots/.sync-in-progress.json present)")
            limitations.append("interrupted-sync-marker-present")
    except common.FlowMapError as exc:
        limitations.append(f"recovery-marker-check-error: {exc}")

    # Freshness report
    fresh_obj = freshness
    if fresh_obj is None:
        try:
            fresh_obj = freshness_mod.check_freshness(root_resolved)
        except Exception as exc:  # pragma: no cover - defensive boundary
            limitations.append(f"freshness-check-error: {type(exc).__name__}")
            fresh_obj = {
                "current_head": None,
                "current_snapshot_id": None,
                "freshness_status": "unknown",
                "recommended_next_action": "resolve freshness check error before relying on maps",
                "limitations": [],
                "changed_summary": {},
            }

    if isinstance(fresh_obj.get("limitations"), list):
        limitations.extend(str(item) for item in fresh_obj["limitations"] if isinstance(item, str))

    # Read-only check for manual HANDOFF.md presence
    try:
        _norm, handoff_path = common.safe_rel_path(root_resolved, _HANDOFF_REL_PATH)
        manual_handoff_exists = handoff_path.exists() and handoff_path.is_file()
    except common.FlowMapError:
        manual_handoff_exists = False

    # Tasks from .agentix/tasks/*.json
    (
        active_tasks,
        completed_tasks,
        pending_tasks,
        blocked_tasks,
        task_evidence_warnings,
        task_blockers,
        task_constraints,
    ) = _load_tasks(root_resolved, limitations)
    blockers.update(task_blockers)
    constraints.update(task_constraints)

    # State-level fields
    project = common.repository_id(root_resolved)
    phase = "unknown"
    git_baseline: str | None = None
    if isinstance(state_json, dict):
        if isinstance(state_json.get("project"), str) and state_json["project"].strip():
            project = _clean_text(state_json["project"], max_len=120)
        if isinstance(state_json.get("phase"), str) and state_json["phase"].strip():
            phase = _clean_text(state_json["phase"], max_len=200)
        if isinstance(state_json.get("git_baseline"), str) and state_json["git_baseline"].strip():
            git_baseline = _clean_text(state_json["git_baseline"], max_len=80)
        constraints.update(_normalize_str_list(state_json.get("constraints")))
        blockers.update(_normalize_str_list(state_json.get("blockers")))
        raw_val = state_json.get("validation")
        if isinstance(raw_val, dict):
            limitations.extend(_normalize_str_list(raw_val.get("limitations")))

    current_snapshot_id = fresh_obj.get("current_snapshot_id")
    if not isinstance(current_snapshot_id, str) or not current_snapshot_id:
        current_snapshot_id = snap_obj.get("source_snapshot_id") if isinstance(snap_obj, dict) else None
    if not isinstance(current_snapshot_id, str):
        current_snapshot_id = None

    freshness_status = str(fresh_obj.get("freshness_status", "unknown"))
    changed_files = _extract_changed_files(fresh_obj)
    affected_modules = _derive_affected_modules(changed_files)
    test_evidence = _build_test_evidence(state_json, current_snapshot_id)
    decisions_summary = _extract_decisions_summary(root_resolved, limitations)

    last_successful_sync: str | None = None
    if isinstance(snap_obj, dict):
        gen_status = snap_obj.get("generation_status")
        gen_at = snap_obj.get("generated_at")
        if gen_status in {"complete", "partial"} and isinstance(gen_at, str) and gen_at.strip():
            last_successful_sync = gen_at.strip()

    if sync_interrupted:
        recommended_next_action = (
            "recover from interrupted FlowMap sync (.sync-in-progress.json present) and re-run full sync"
        )
    elif task_evidence_warnings:
        recommended_next_action = (
            "verify missing validation_evidence for completed tasks before continuing; "
            f"{fresh_obj.get('recommended_next_action', 'check freshness')}"
        )
    elif test_evidence["status"] in {"failed", "error"}:
        recommended_next_action = "investigate and fix failing tests before advancing tasks"
    else:
        recommended_next_action = str(
            fresh_obj.get("recommended_next_action") or "continue next planned task"
        )

    return {
        "active_tasks": active_tasks,
        "affected_modules": affected_modules,
        "blocked_tasks": blocked_tasks,
        "blockers": sorted(blockers),
        "changed_files": changed_files,
        "completed_tasks": completed_tasks,
        "constraints": sorted(constraints),
        "current_snapshot_id": current_snapshot_id,
        "decisions_summary": decisions_summary,
        "freshness_status": freshness_status,
        "git_baseline": git_baseline,
        "last_successful_sync": last_successful_sync,
        "limitations": sorted(set(limitations)),
        "manual_handoff_exists": manual_handoff_exists,
        "pending_tasks": pending_tasks,
        "phase": phase,
        "project": project,
        "recommended_next_action": _clean_text(recommended_next_action, max_len=400),
        "sync_interrupted": sync_interrupted,
        "task_evidence_warnings": task_evidence_warnings,
        "test_evidence": test_evidence,
    }


def _format_text(state: dict[str, Any]) -> str:
    ev = state["test_evidence"]
    lines = [
        f"Project: {state['project']}",
        f"Phase: {state['phase']}",
        f"Freshness: {state['freshness_status']}",
        f"Snapshot: {state['current_snapshot_id'] or 'none'}",
        f"Git baseline: {state['git_baseline'] or 'none'}",
        (
            f"Tasks: active={len(state['active_tasks'])} "
            f"completed={len(state['completed_tasks'])} "
            f"pending={len(state['pending_tasks'])} "
            f"blocked={len(state['blocked_tasks'])}"
        ),
        f"Test evidence: status={ev['status']} stale={ev['stale']}",
        f"Task evidence warnings: {len(state['task_evidence_warnings'])}",
        f"Next action: {state['recommended_next_action']}",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only FlowMap project state loader.",
    )
    parser.add_argument("--root", default=".", help="Target repository root directory.")
    parser.add_argument("--format", choices=("json", "text"), default="json", dest="output_format")
    args = parser.parse_args(argv)
    try:
        state = load_project_state(Path(args.root))
    except Exception as exc:  # pragma: no cover - defensive CLI boundary
        sys.stderr.write(f"state_manager error: {exc}\n")
        return 2
    if args.output_format == "json":
        sys.stdout.write(common.dumps_deterministic(state))
    else:
        sys.stdout.write(_format_text(state))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
