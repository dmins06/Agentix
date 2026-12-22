"""NUL-delimited Git and filesystem change detection for FlowMap."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from file_fingerprint import (
    compute_source_snapshot_id,
    diff_fingerprints,
    scan_repository,
)
from flowmap_common import (
    DEFAULT_LIMITS,
    FlowMapError,
    FlowMapLimits,
    is_config_path,
    is_generated_path,
    normalize_rel_path,
)

_FIND_COPIES_HARDER_MAX_FILES = 2_000


def _run_git(
    root: Path,
    args: list[str],
    *,
    timeout_s: float,
) -> tuple[int | None, bytes, str | None]:
    """Execute a read-only Git command safely (no shell, bounded timeout).

    Returns (returncode, stdout_bytes, error_tag).
    """
    cmd = ["git", "-c", "core.quotepath=false", *args]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            timeout=timeout_s,
            shell=False,
            check=False,
        )
    except FileNotFoundError:
        return None, b"", "git-unavailable"
    except subprocess.TimeoutExpired:
        return None, b"", "git-timeout"
    except OSError as exc:
        return None, b"", f"git-os-error:{type(exc).__name__}"
    return proc.returncode, proc.stdout, None


def _decode_git_path(raw: bytes, repo_prefix: str) -> str | None:
    """Decode a NUL-delimited Git path relative to the scanned root."""
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    try:
        norm = normalize_rel_path(decoded)
    except FlowMapError:
        return None
    if repo_prefix:
        prefix_slash = f"{repo_prefix}/"
        if not norm.startswith(prefix_slash):
            return None
        rel = norm[len(prefix_slash) :]
        try:
            return normalize_rel_path(rel)
        except FlowMapError:
            return None
    return norm


def _parse_porcelain_z(
    stdout: bytes,
    repo_prefix: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse `git status --porcelain=v1 -z --untracked-files=all` safely.

    Note: for rename/copy entries (`R`/`C`), porcelain-z emits `XY <new>\\0<old>\\0`.
    """
    entries: list[dict[str, Any]] = []
    warnings: list[str] = []
    tokens = stdout.split(b"\x00")
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        idx += 1
        if not tok:
            continue
        if len(tok) < 4 or tok[2:3] != b" ":
            warnings.append("unrecognized-git-status-entry")
            continue
        try:
            x_code = tok[0:1].decode("ascii")
            y_code = tok[1:2].decode("ascii")
        except UnicodeDecodeError:
            warnings.append("unrecognized-git-status-code")
            continue

        primary_raw = tok[3:]
        is_ren_or_copy = x_code in ("R", "C") or y_code in ("R", "C")
        old_raw: bytes | None = None
        if is_ren_or_copy:
            if idx < len(tokens):
                old_raw = tokens[idx]
                idx += 1
            else:
                warnings.append("truncated-git-rename-entry")
                continue

        new_path = _decode_git_path(primary_raw, repo_prefix)
        old_path = _decode_git_path(old_raw, repo_prefix) if old_raw is not None else None
        if old_raw is not None and old_path is None:
            continue
        if new_path is None:
            continue

        entries.append({
            "x": x_code,
            "y": y_code,
            "path": new_path,
            "old_path": old_path,
        })
    return entries, warnings


def _parse_name_status_z(
    stdout: bytes,
    repo_prefix: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse `git diff --name-status -z` output.

    Note: for rename/copy entries (`Rxxx`/`Cxxx`), name-status-z emits
    `STATUS\\0<old>\\0<new>\\0`.
    """
    entries: list[dict[str, Any]] = []
    warnings: list[str] = []
    tokens = stdout.split(b"\x00")
    idx = 0
    while idx < len(tokens):
        status_raw = tokens[idx]
        idx += 1
        if not status_raw:
            continue
        try:
            status = status_raw.decode("ascii")
        except UnicodeDecodeError:
            warnings.append("unrecognized-git-diff-status")
            continue
        code = status[0] if status else ""
        if code in ("R", "C"):
            if idx + 1 >= len(tokens):
                warnings.append("truncated-git-diff-rename")
                break
            old_raw = tokens[idx]
            new_raw = tokens[idx + 1]
            idx += 2
            old_path = _decode_git_path(old_raw, repo_prefix)
            new_path = _decode_git_path(new_raw, repo_prefix)
            if old_path is None or new_path is None:
                continue
            entries.append({
                "status": code,
                "from": old_path,
                "to": new_path,
            })
        else:
            if idx >= len(tokens):
                warnings.append("truncated-git-diff-entry")
                break
            path_raw = tokens[idx]
            idx += 1
            path = _decode_git_path(path_raw, repo_prefix)
            if path is None:
                continue
            entries.append({
                "status": code,
                "path": path,
            })
    return entries, warnings


def _resolve_repo_prefix(root_resolved: Path, toplevel_bytes: bytes) -> tuple[str | None, str]:
    """Return (portable_git_root, repo_prefix_relative_to_toplevel)."""
    try:
        toplevel = Path(toplevel_bytes.decode("utf-8").strip()).resolve()
    except (UnicodeDecodeError, OSError):
        return None, ""
    if toplevel == root_resolved:
        return ".", ""
    try:
        rel = root_resolved.relative_to(toplevel).as_posix()
        return toplevel.name or "repository", normalize_rel_path(rel)
    except (ValueError, FlowMapError):
        return toplevel.name or "repository", ""


def inspect_git(root: Path, *, limits: FlowMapLimits = DEFAULT_LIMITS) -> dict[str, Any]:
    """Inspect Git repository state safely without crashing on unborn/detached/non-Git dirs."""
    root_resolved = Path(root).resolve()
    capabilities: set[str] = {"filesystem-scan"}
    limitations: set[str] = set()
    errors: set[str] = set()

    base: dict[str, Any] = {
        "is_git_repo": False,
        "git_root": None,
        "head": None,
        "branch": None,
        "detached": False,
        "unborn": False,
        "dirty": False,
        "capabilities": sorted(capabilities),
        "limitations": [],
        "errors": [],
    }

    if not root_resolved.exists() or not root_resolved.is_dir():
        errors.add("root-not-accessible")
        limitations.add("repository-root-unavailable")
        base["limitations"] = sorted(limitations)
        base["errors"] = sorted(errors)
        return base

    rc, inside_out, err = _run_git(
        root_resolved,
        ["rev-parse", "--is-inside-work-tree"],
        timeout_s=limits.git_timeout_s,
    )
    if err is not None:
        errors.add(err)
        limitations.add("git-unavailable")
        base["limitations"] = sorted(limitations)
        base["errors"] = sorted(errors)
        return base
    if rc != 0 or inside_out.strip() != b"true":
        limitations.add("non-git-directory")
        base["limitations"] = sorted(limitations)
        base["errors"] = sorted(errors)
        return base

    rc_top, top_out, err_top = _run_git(
        root_resolved,
        ["rev-parse", "--show-toplevel"],
        timeout_s=limits.git_timeout_s,
    )
    if err_top is not None:
        errors.add(err_top)
        git_root_label: str | None = "."
        repo_prefix = ""
    elif rc_top == 0:
        git_root_label, repo_prefix = _resolve_repo_prefix(root_resolved, top_out)
        if repo_prefix:
            limitations.add("root-is-git-subdirectory")
    else:
        git_root_label = "."
        repo_prefix = ""

    capabilities.update({"git-status", "git-diff", "gitignore", "nul-delimited-git"})

    rc_head, head_out, err_head = _run_git(
        root_resolved,
        ["rev-parse", "--verify", "HEAD"],
        timeout_s=limits.git_timeout_s,
    )
    if err_head is not None:
        errors.add(err_head)
        head: str | None = None
        unborn = False
    elif rc_head == 0:
        head = head_out.decode("utf-8", errors="replace").strip() or None
        unborn = False
    else:
        head = None
        unborn = True
        limitations.add("unborn-repository")

    rc_branch, branch_out, err_branch = _run_git(
        root_resolved,
        ["symbolic-ref", "--short", "HEAD"],
        timeout_s=limits.git_timeout_s,
    )
    if err_branch is not None:
        errors.add(err_branch)
        branch: str | None = None
        detached = False
    elif rc_branch == 0:
        branch = branch_out.decode("utf-8", errors="replace").strip() or None
        detached = False
    else:
        branch = None
        detached = not unborn
        if detached:
            limitations.add("detached-head")

    rc_status, status_out, err_status = _run_git(
        root_resolved,
        ["status", "--porcelain=v1", "-z", "--untracked-files=all"],
        timeout_s=limits.git_timeout_s,
    )
    dirty = False
    if err_status is not None:
        errors.add(err_status)
        limitations.add("git-status-failed")
    elif rc_status == 0:
        parsed, parse_warnings = _parse_porcelain_z(status_out, repo_prefix)
        for warning in parse_warnings:
            limitations.add(warning)
        for entry in parsed:
            p = entry["path"]
            old_p = entry["old_path"]
            if old_p is not None and not is_generated_path(old_p):
                dirty = True
                break
            if not is_generated_path(p):
                dirty = True
                break
    else:
        errors.add("git-status-nonzero")
        limitations.add("git-status-failed")

    return {
        "is_git_repo": True,
        "git_root": git_root_label,
        "head": head,
        "branch": branch,
        "detached": detached,
        "unborn": unborn,
        "dirty": dirty,
        "capabilities": sorted(capabilities),
        "limitations": sorted(limitations),
        "errors": sorted(errors),
    }


def _infer_renames(
    prev_fps: dict[str, dict[str, Any]],
    curr_fps: dict[str, dict[str, Any]],
    deleted: list[str],
    added: list[str],
) -> list[dict[str, Any]]:
    """Infer renames where deleted and added files share identical non-null SHA-256 and size > 0."""
    added_by_sig: dict[tuple[str, int], list[str]] = {}
    for path in sorted(added):
        meta = curr_fps.get(path)
        if not isinstance(meta, dict):
            continue
        digest = meta.get("sha256")
        size = meta.get("size", 0)
        if isinstance(digest, str) and digest and isinstance(size, int) and size > 0:
            added_by_sig.setdefault((digest, size), []).append(path)

    inferred: list[dict[str, Any]] = []
    for old_path in sorted(deleted):
        meta = prev_fps.get(old_path)
        if not isinstance(meta, dict):
            continue
        digest = meta.get("sha256")
        size = meta.get("size", 0)
        if not (isinstance(digest, str) and digest and isinstance(size, int) and size > 0):
            continue
        bucket = added_by_sig.get((digest, size))
        if bucket:
            new_path = bucket.pop(0)
            inferred.append({
                "from": old_path,
                "to": new_path,
                "sha256": digest,
                "size": size,
            })
    inferred.sort(key=lambda item: (item["from"], item["to"]))
    return inferred


def detect_changes(
    root: Path,
    *,
    previous_snapshot: dict[str, Any] | None = None,
    limits: FlowMapLimits = DEFAULT_LIMITS,
) -> dict[str, Any]:
    """Detect repository changes using NUL-delimited Git output and content fingerprints."""
    root_resolved = Path(root).resolve()
    git_info = inspect_git(root_resolved, limits=limits)
    scan = scan_repository(root_resolved, limits=limits, include_generated=False)
    fingerprints = scan["fingerprints"]
    source_snapshot_id = compute_source_snapshot_id(fingerprints)

    limitations: set[str] = set(git_info["limitations"])
    if scan["truncated"]:
        limitations.add("scan-truncated-max-files")

    staged: set[str] = set()
    unstaged: set[str] = set()
    untracked: set[str] = set()
    added: set[str] = set()
    modified: set[str] = set()
    deleted: set[str] = set()
    renamed_pairs: set[tuple[str, str]] = set()
    copied_pairs: set[tuple[str, str]] = set()

    mode = "filesystem-fallback"
    if git_info["is_git_repo"]:
        mode = "git"
        repo_prefix = ""
        rc_top, top_out, err_top = _run_git(
            root_resolved,
            ["rev-parse", "--show-toplevel"],
            timeout_s=limits.git_timeout_s,
        )
        if err_top is None and rc_top == 0:
            _label, repo_prefix = _resolve_repo_prefix(root_resolved, top_out)

        rc_status, status_out, err_status = _run_git(
            root_resolved,
            ["status", "--porcelain=v1", "-z", "--untracked-files=all"],
            timeout_s=limits.git_timeout_s,
        )
        if err_status is not None or rc_status != 0:
            mode = "filesystem-fallback"
            limitations.add("git-status-failed-using-filesystem-fallback")
        else:
            status_entries, status_warnings = _parse_porcelain_z(status_out, repo_prefix)
            limitations.update(status_warnings)
            for entry in status_entries:
                x_code = entry["x"]
                y_code = entry["y"]
                path = entry["path"]
                old_path = entry["old_path"]

                if x_code == "?" and y_code == "?":
                    if not is_generated_path(path):
                        untracked.add(path)
                        added.add(path)
                    continue

                if x_code == "!" and y_code == "!":
                    continue

                if old_path is not None:
                    old_gen = is_generated_path(old_path)
                    new_gen = is_generated_path(path)
                    if old_gen and new_gen:
                        continue
                    if x_code == "R" or y_code == "R":
                        if not old_gen and not new_gen:
                            renamed_pairs.add((old_path, path))
                        elif not old_gen and new_gen:
                            deleted.add(old_path)
                        elif old_gen and not new_gen:
                            added.add(path)
                    elif x_code == "C" or y_code == "C":
                        if not old_gen and not new_gen:
                            copied_pairs.add((old_path, path))
                        elif not new_gen:
                            added.add(path)
                    if not new_gen:
                        if x_code != " ":
                            staged.add(path)
                        if y_code != " ":
                            unstaged.add(path)
                        if y_code in ("M", "T"):
                            modified.add(path)
                    continue

                if is_generated_path(path):
                    continue

                if x_code != " ":
                    staged.add(path)
                if y_code != " ":
                    unstaged.add(path)

                if x_code == "A" or y_code == "A":
                    added.add(path)
                if x_code == "D" or y_code == "D":
                    deleted.add(path)
                if x_code in ("M", "T") or y_code in ("M", "T"):
                    modified.add(path)

            diff_cached_args = ["diff", "--cached", "--name-status", "-z", "-M", "-C"]
            if scan["files_enumerated"] <= _FIND_COPIES_HARDER_MAX_FILES:
                diff_cached_args.append("--find-copies-harder")
            rc_cached, cached_out, err_cached = _run_git(
                root_resolved,
                diff_cached_args,
                timeout_s=limits.git_timeout_s,
            )
            if err_cached is None and rc_cached == 0:
                cached_entries, cached_warnings = _parse_name_status_z(cached_out, repo_prefix)
                limitations.update(cached_warnings)
                for item in cached_entries:
                    code = item["status"]
                    if code == "R":
                        old_p, new_p = item["from"], item["to"]
                        old_gen, new_gen = is_generated_path(old_p), is_generated_path(new_p)
                        if not old_gen and not new_gen:
                            renamed_pairs.add((old_p, new_p))
                            staged.add(new_p)
                            # Prefer rename classification over duplicate add/delete.
                            added.discard(new_p)
                            deleted.discard(old_p)
                    elif code == "C":
                        old_p, new_p = item["from"], item["to"]
                        old_gen, new_gen = is_generated_path(old_p), is_generated_path(new_p)
                        if not old_gen and not new_gen:
                            copied_pairs.add((old_p, new_p))
                            staged.add(new_p)
                            added.discard(new_p)
                    else:
                        p = item["path"]
                        if is_generated_path(p):
                            continue
                        staged.add(p)
                        if code == "A":
                            added.add(p)
                        elif code == "D":
                            deleted.add(p)
                        elif code in ("M", "T"):
                            modified.add(p)
            elif err_cached is not None:
                limitations.add(f"git-diff-cached-skipped:{err_cached}")

            rc_wt, wt_out, err_wt = _run_git(
                root_resolved,
                ["diff", "--name-status", "-z", "-M"],
                timeout_s=limits.git_timeout_s,
            )
            if err_wt is None and rc_wt == 0:
                wt_entries, wt_warnings = _parse_name_status_z(wt_out, repo_prefix)
                limitations.update(wt_warnings)
                for item in wt_entries:
                    code = item["status"]
                    if code == "R":
                        old_p, new_p = item["from"], item["to"]
                        if not is_generated_path(old_p) and not is_generated_path(new_p):
                            renamed_pairs.add((old_p, new_p))
                            unstaged.add(new_p)
                    else:
                        p = item["path"]
                        if is_generated_path(p):
                            continue
                        unstaged.add(p)
                        if code == "A":
                            added.add(p)
                        elif code == "D":
                            deleted.add(p)
                        elif code in ("M", "T"):
                            modified.add(p)
            elif err_wt is not None:
                limitations.add(f"git-diff-worktree-skipped:{err_wt}")

    # Remove staged/unstaged duplicate add/delete when classified as rename/copy.
    renamed_from = {old_p for old_p, _new_p in renamed_pairs}
    renamed_to = {new_p for _old_p, new_p in renamed_pairs}
    copied_to = {new_p for _old_p, new_p in copied_pairs}
    added -= copied_to
    added -= renamed_to
    deleted -= renamed_from

    since_snapshot: dict[str, Any] = {
        "added": [],
        "modified": [],
        "deleted": [],
        "renamed_inferred": [],
    }
    if previous_snapshot is not None:
        if isinstance(previous_snapshot, dict) and isinstance(previous_snapshot.get("file_fingerprints"), dict):
            prev_fps = previous_snapshot["file_fingerprints"]
            snap_diff = diff_fingerprints(prev_fps, fingerprints)
            inferred = _infer_renames(prev_fps, fingerprints, snap_diff["deleted"], snap_diff["added"])
            since_snapshot = {
                "added": snap_diff["added"],
                "modified": snap_diff["modified"],
                "deleted": snap_diff["deleted"],
                "renamed_inferred": inferred,
            }
        else:
            limitations.add("previous-snapshot-missing-fingerprints")

    renamed = [
        {"from": old_p, "to": new_p, "status": "R"}
        for old_p, new_p in sorted(renamed_pairs)
    ]
    copied = [
        {"from": old_p, "to": new_p, "status": "C"}
        for old_p, new_p in sorted(copied_pairs)
    ]

    changed_set: set[str] = set()
    changed_set.update(added)
    changed_set.update(modified)
    changed_set.update(renamed_to)
    changed_set.update(copied_to)
    changed_set.update(since_snapshot["added"])
    changed_set.update(since_snapshot["modified"])

    deleted_set: set[str] = set()
    deleted_set.update(deleted)
    deleted_set.update(renamed_from)
    deleted_set.update(since_snapshot["deleted"])

    changed_paths = sorted(p for p in changed_set if not is_generated_path(p))
    deleted_paths = sorted(p for p in deleted_set if not is_generated_path(p))

    config_changes = sorted({p for p in (*changed_paths, *deleted_paths) if is_config_path(p)})

    return {
        "git": git_info,
        "mode": mode,
        "staged": sorted(staged),
        "unstaged": sorted(unstaged),
        "untracked": sorted(untracked),
        "added": sorted(added),
        "modified": sorted(modified),
        "deleted": sorted(deleted),
        "renamed": renamed,
        "copied": copied,
        "config_changes": config_changes,
        "since_snapshot": since_snapshot,
        "changed_paths": changed_paths,
        "deleted_paths": deleted_paths,
        "fingerprints": fingerprints,
        "excluded_summary": scan["excluded_summary"],
        "source_snapshot_id": source_snapshot_id,
        "stats": {
            "files_enumerated": scan["files_enumerated"],
            "files_hashed": scan["files_hashed"],
            "bytes_read": scan["bytes_read"],
            "truncated": scan["truncated"],
        },
        "limitations": sorted(limitations),
    }
