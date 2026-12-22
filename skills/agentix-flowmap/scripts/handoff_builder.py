"""Deterministic Markdown handoff generator for .agentix/generated/GENERATED_HANDOFF.md."""

from __future__ import annotations

import argparse
import difflib
import posixpath
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

try:
    from . import flowmap_common as common
    from . import check_freshness as freshness_mod
    from . import state_manager as state_mod
except ImportError:
    _SCRIPT_DIR = str(Path(__file__).resolve().parent)
    if _SCRIPT_DIR not in sys.path:
        sys.path.insert(0, _SCRIPT_DIR)
    import flowmap_common as common
    import check_freshness as freshness_mod
    import state_manager as state_mod


_HANDOFF_DIR = ".agentix/generated"
_MAX_FILES_LISTED = 40
_MAX_SYMBOLS_LISTED = 40
_MAX_DECISIONS_LISTED = 20
_FILE_URI_RE = re.compile(r"file:///[^\s)>\]]+", re.IGNORECASE)


def _sanitize_text(text: str) -> str:
    cleaned = common.redact_secrets(text)
    cleaned = _FILE_URI_RE.sub("[local-path-omitted]", cleaned)
    return cleaned


def _format_relative_link(root: Path, rel_path: str, label: str | None = None) -> str:
    """Format a relative Markdown link from ``.agentix/generated/`` if target exists inside root."""
    try:
        norm, target = common.safe_rel_path(root, rel_path)
    except common.FlowMapError:
        return f"`{_sanitize_text(rel_path)}` (invalid path omitted)"

    display = _sanitize_text(label if label is not None else norm)
    if not target.exists():
        return f"`{display}` (missing or deleted)"

    rel_href = posixpath.relpath(norm, start=_HANDOFF_DIR)
    encoded_href = quote(rel_href, safe="/-_.~")
    return f"[{display}]({encoded_href})"


def _normalize_markdown(content: str) -> str:
    sanitized = _sanitize_text(content)
    lines = [line.rstrip() for line in sanitized.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines) + "\n"


def _extract_relevant_files(state: dict[str, Any], impact: dict[str, Any] | None) -> list[str]:
    files: set[str] = set()
    for p in state.get("changed_files", []):
        if isinstance(p, str) and p.strip():
            files.add(p)
    for task in state.get("active_tasks", []):
        if isinstance(task, dict):
            for p in task.get("owned_paths", []):
                if isinstance(p, str) and p.strip():
                    files.add(p)
    if isinstance(impact, dict):
        for key in ("impacted_files", "changed_files", "affected_files", "direct_dependents", "candidate_tests"):
            vals = impact.get(key)
            if isinstance(vals, list):
                for item in vals:
                    if isinstance(item, str) and item.strip():
                        files.add(item)
                    elif isinstance(item, dict):
                        p = item.get("path") or item.get("file")
                        if isinstance(p, str) and p.strip():
                            files.add(p)
    return sorted(files)


def _extract_relevant_symbols(impact: dict[str, Any] | None) -> list[str]:
    if not isinstance(impact, dict):
        return []
    symbols: set[str] = set()
    for key in ("impacted_symbols", "changed_symbols", "affected_symbols", "symbols"):
        vals = impact.get(key)
        if not isinstance(vals, list):
            continue
        for item in vals:
            if isinstance(item, str) and item.strip():
                symbols.add(item.strip())
            elif isinstance(item, dict):
                qname = item.get("qualified_name") or item.get("name") or item.get("symbol_id")
                path = item.get("path")
                if isinstance(qname, str) and qname.strip():
                    label = f"{path}:{qname}" if isinstance(path, str) and path.strip() else qname
                    symbols.add(label)
    return sorted(symbols)


def _format_task_line(task: dict[str, Any], *, flag_missing_evidence: bool = False) -> str:
    tid = task.get("id", "unknown")
    status = task.get("status", "unknown")
    scope = task.get("scope", "")
    line = f"- `{tid}` ({status})"
    if scope:
        line += f": {scope}"
    if flag_missing_evidence and not task.get("evidence_present", False):
        line += " — **WARNING: missing validation_evidence**"
    elif task.get("validation_evidence"):
        line += f" — evidence: {task['validation_evidence']}"
    if task.get("blockers"):
        line += f" — blockers: {'; '.join(task['blockers'])}"
    return line


def build_handoff(
    root: Path,
    *,
    state: dict[str, Any] | None = None,
    freshness: dict[str, Any] | None = None,
    impact: dict[str, Any] | None = None,
    task_focus: str | None = None,
) -> str:
    """Build deterministic, secret-redacted Markdown for ``GENERATED_HANDOFF.md``."""
    root_resolved = Path(root).resolve()
    fresh_obj = freshness if freshness is not None else freshness_mod.check_freshness(root_resolved)
    state_obj = state if state is not None else state_mod.load_project_state(root_resolved, freshness=fresh_obj)

    lines: list[str] = [
        "# Generated FlowMap Handoff",
        "",
        "This file is automatically generated at `.agentix/generated/GENERATED_HANDOFF.md`.",
        "Human-curated notes live separately and are never overwritten.",
        "",
        "## Current objective",
    ]
    if isinstance(task_focus, str) and task_focus.strip():
        lines.append(task_focus.strip())
    else:
        lines.append(f"Project `{state_obj.get('project', 'repository')}` — {state_obj.get('phase', 'unknown')}.")

    # Freshness summary
    snap_id = state_obj.get("current_snapshot_id") or fresh_obj.get("current_snapshot_id") or "none"
    rec_snap = fresh_obj.get("recorded_snapshot_id") or "none"
    last_sync = state_obj.get("last_successful_sync") or "none"
    lines.extend([
        "",
        "## Freshness and recovery status",
        f"- Freshness status: `{state_obj.get('freshness_status', 'unknown')}`",
        f"- Recorded snapshot: `{rec_snap}`",
        f"- Current snapshot: `{snap_id}`",
        f"- Git baseline: `{state_obj.get('git_baseline') or 'none'}`",
        f"- Last successful sync: `{last_sync}`",
    ])
    if state_obj.get("sync_interrupted"):
        lines.append("- **WARNING**: Interrupted FlowMap sync detected (`.sync-in-progress.json` present).")

    # Completed work
    completed = state_obj.get("completed_tasks", [])
    lines.extend(["", "## Completed work"])
    if completed:
        for task in completed:
            lines.append(_format_task_line(task, flag_missing_evidence=True))
    else:
        lines.append("- None recorded in `.agentix/tasks/*.json`.")

    # Active tasks
    active = state_obj.get("active_tasks", [])
    lines.extend(["", "## Active tasks"])
    if active:
        for task in active:
            lines.append(_format_task_line(task))
    else:
        lines.append("- None active.")

    # Remaining work
    pending = state_obj.get("pending_tasks", [])
    blocked = state_obj.get("blocked_tasks", [])
    lines.extend(["", "## Remaining work"])
    if pending or blocked:
        for task in blocked:
            lines.append(_format_task_line(task))
        for task in pending:
            lines.append(_format_task_line(task))
    else:
        lines.append("- None pending or blocked.")

    # Relevant files (relative links only!)
    rel_files = _extract_relevant_files(state_obj, impact)
    lines.extend(["", "## Relevant files"])
    if rel_files:
        for rel in rel_files[:_MAX_FILES_LISTED]:
            lines.append(f"- {_format_relative_link(root_resolved, rel)}")
        if len(rel_files) > _MAX_FILES_LISTED:
            lines.append(f"- ... (+{len(rel_files) - _MAX_FILES_LISTED} more)")
    else:
        lines.append("- None identified.")

    # Relevant symbols
    rel_symbols = _extract_relevant_symbols(impact)
    lines.extend(["", "## Relevant symbols"])
    if rel_symbols:
        for sym in rel_symbols[:_MAX_SYMBOLS_LISTED]:
            lines.append(f"- `{sym}`")
        if len(rel_symbols) > _MAX_SYMBOLS_LISTED:
            lines.append(f"- ... (+{len(rel_symbols) - _MAX_SYMBOLS_LISTED} more)")
    else:
        lines.append("- None identified.")

    # Validation results
    ev = state_obj.get("test_evidence", {})
    lines.extend(["", "## Validation results"])
    ev_status = ev.get("status", "unknown")
    ev_stale = bool(ev.get("stale", True))
    status_line = f"- Status: `{ev_status}`"
    if ev_stale:
        status_line += " — **STALE EVIDENCE** (re-run validation for current snapshot)"
    lines.append(status_line)
    if ev.get("freshness_reason"):
        lines.append(f"- Freshness check: {ev['freshness_reason']}")
    counts: list[str] = []
    for k in ("passed", "failed", "skipped"):
        if ev.get(k) is not None:
            counts.append(f"{k}={ev[k]}")
    if counts:
        lines.append(f"- Counts: {', '.join(counts)}")
    if ev.get("recorded_snapshot_id"):
        lines.append(f"- Test snapshot ID: `{ev['recorded_snapshot_id']}`")
    if ev.get("timestamp"):
        lines.append(f"- Recorded at: `{ev['timestamp']}`")
    cmds = ev.get("commands", [])
    if cmds:
        lines.append("- Commands:")
        for cmd in cmds[:15]:
            lines.append(f"  - `{cmd}`")
        if len(cmds) > 15:
            lines.append(f"  - ... (+{len(cmds) - 15} more)")
    if ev.get("evidence_ref"):
        lines.append(f"- Evidence reference: {_format_relative_link(root_resolved, ev['evidence_ref'])}")

    # Known blockers
    blockers = list(state_obj.get("blockers", []))
    warnings = state_obj.get("task_evidence_warnings", [])
    lines.extend(["", "## Known blockers"])
    if blockers or warnings:
        for b in blockers:
            lines.append(f"- {b}")
        for w in warnings:
            lines.append(f"- Evidence warning (`{w.get('task_id', 'unknown')}`): {w.get('reason', '')}")
    else:
        lines.append("- None recorded.")

    # Important constraints
    constraints = state_obj.get("constraints", [])
    lines.extend(["", "## Important constraints"])
    if constraints:
        for c in constraints:
            lines.append(f"- {c}")
    else:
        lines.append("- Preserve repository boundaries, determinism, and human-curated `.agentix/` files.")

    # Decisions summary
    decisions = state_obj.get("decisions_summary", [])
    lines.extend(["", "## Decisions summary"])
    if decisions:
        for d in decisions[:_MAX_DECISIONS_LISTED]:
            lines.append(f"- {d}")
        if len(decisions) > _MAX_DECISIONS_LISTED:
            lines.append(f"- ... (+{len(decisions) - _MAX_DECISIONS_LISTED} more)")
    else:
        lines.append("- No decision headings found.")
    if (root_resolved / ".agentix/DECISIONS.md").is_file():
        lines.append(f"- Full log: {_format_relative_link(root_resolved, '.agentix/DECISIONS.md', 'Decisions log')}")

    # Manual notes preservation
    lines.extend(["", "## Manual notes"])
    if (root_resolved / ".agentix/HANDOFF.md").is_file():
        lines.append(f"- Curated human notes (preserved, never overwritten): {_format_relative_link(root_resolved, '.agentix/HANDOFF.md', 'Human handoff')}")
    else:
        lines.append("- Curated human notes (`.agentix/HANDOFF.md`) are not present; FlowMap never creates or overwrites them.")

    # Recommended next action
    lines.extend([
        "",
        "## Recommended next action",
        f"- {state_obj.get('recommended_next_action', 'continue next planned task')}",
    ])

    # Limitations
    limitations = state_obj.get("limitations", [])
    if limitations:
        lines.extend(["", "## Limitations"])
        for lim in limitations[:20]:
            lines.append(f"- {lim}")
        if len(limitations) > 20:
            lines.append(f"- ... (+{len(limitations) - 20} more)")

    return _normalize_markdown("\n".join(lines))


def write_handoff(root: Path, content: str, *, apply: bool = False) -> dict[str, Any]:
    """Dry-run by default; when ``apply=True`` writes ONLY ``GENERATED_HANDOFF.md``."""
    root_resolved = Path(root).resolve()
    normalized = _normalize_markdown(content)
    norm_target, dest = common.validate_write_target(
        root_resolved,
        common.GENERATED_HANDOFF_REL_PATH,
        allowed_prefixes=(".agentix/generated/",),
    )

    raw_bytes = normalized.encode("utf-8")
    digest = common.sha256_bytes(raw_bytes)
    existing = ""
    if dest.exists() and dest.is_file():
        try:
            existing = dest.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            existing = ""

    diff_lines = list(
        difflib.unified_diff(
            existing.splitlines(),
            normalized.splitlines(),
            fromfile=f"a/{norm_target}",
            tofile=f"b/{norm_target}",
            lineterm="",
            n=2,
        )
    )
    diff_preview = "\n".join(diff_lines[:80])

    if not apply:
        return {
            "applied": False,
            "bytes": len(raw_bytes),
            "diff_preview": diff_preview,
            "estimated_tokens": common.approx_tokens(len(raw_bytes)),
            "sha256": digest,
            "status": "dry-run",
            "target": norm_target,
        }

    written = common.atomic_write_text(
        root_resolved,
        norm_target,
        normalized,
        allowed_prefixes=(".agentix/generated/",),
    )
    return {
        "applied": True,
        "bytes": written["bytes"],
        "diff_preview": diff_preview,
        "estimated_tokens": common.approx_tokens(written["bytes"]),
        "sha256": written["sha256"],
        "status": "written",
        "target": written["path"],
    }


def _format_text(result: dict[str, Any]) -> str:
    lines = [
        f"Status: {result['status']}",
        f"Target: {result['target']}",
        f"Applied: {result['applied']}",
        f"Bytes: {result['bytes']} (estimated tokens: {result['estimated_tokens']})",
        f"SHA-256: {result['sha256']}",
    ]
    if result.get("diff_preview"):
        lines.extend(["Diff preview:", result["diff_preview"]])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build or write .agentix/generated/GENERATED_HANDOFF.md (dry-run by default).",
    )
    parser.add_argument("--root", default=".", help="Target repository root directory.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview without writing (default).")
    mode.add_argument("--apply", action="store_true", help="Write GENERATED_HANDOFF.md atomically.")
    parser.add_argument("--task-focus", default=None, help="Optional current task focus description.")
    parser.add_argument("--format", choices=("json", "text"), default="json", dest="output_format")
    args = parser.parse_args(argv)

    try:
        root = Path(args.root)
        content = build_handoff(root, task_focus=args.task_focus)
        result = write_handoff(root, content, apply=bool(args.apply))
    except Exception as exc:  # pragma: no cover - defensive CLI boundary
        sys.stderr.write(f"handoff_builder error: {exc}\n")
        return 2

    if args.output_format == "json":
        sys.stdout.write(common.dumps_deterministic(result))
    else:
        sys.stdout.write(_format_text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
