"""Deterministic repository file fingerprinting and snapshot hashing for FlowMap."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from flowmap_common import (
    DEFAULT_EXCLUDE_DIRS,
    DEFAULT_EXCLUDE_SUFFIXES,
    DEFAULT_LIMITS,
    FlowMapError,
    FlowMapLimits,
    GENERATED_PREFIXES,
    classify_language,
    is_binary_bytes,
    is_generated_path,
    is_secret_filename,
    normalize_rel_path,
    safe_rel_path,
    sha256_bytes,
    sha256_text,
)

_READ_CHUNK_SIZE = 65_536
_GITIGNORE_BATCH_SIZE = 500
_GENERATED_DIR_PARTS = tuple(tuple(p.rstrip("/").split("/")) for p in GENERATED_PREFIXES)


def _inc(summary: dict[str, int], reason: str, amount: int = 1) -> None:
    if amount > 0:
        summary[reason] = summary.get(reason, 0) + amount


def _run_git_bytes(
    root: Path,
    args: list[str],
    *,
    timeout_s: float,
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess[bytes] | None:
    """Run a read-only Git command with argument list, no shell, and bounded timeout."""
    cmd = ["git", "-c", "core.quotepath=false", *args]
    try:
        return subprocess.run(
            cmd,
            cwd=str(root),
            input=input_bytes,
            capture_output=True,
            timeout=timeout_s,
            shell=False,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _is_git_worktree(root: Path, *, timeout_s: float) -> bool:
    """Return True if root resides inside a usable Git working tree."""
    proc = _run_git_bytes(root, ["rev-parse", "--is-inside-work-tree"], timeout_s=timeout_s)
    if proc is None or proc.returncode != 0:
        return False
    return proc.stdout.strip() == b"true"


def _load_git_index_info(root: Path, *, timeout_s: float) -> tuple[set[str], set[str], set[str]]:
    """Return (tracked_files, tracked_dirs, submodules) from `git ls-files --stage -z`."""
    tracked_files: set[str] = set()
    tracked_dirs: set[str] = set()
    submodules: set[str] = set()

    proc = _run_git_bytes(root, ["ls-files", "--stage", "-z"], timeout_s=timeout_s)
    if proc is None or proc.returncode != 0:
        return tracked_files, tracked_dirs, submodules

    for raw_entry in proc.stdout.split(b"\x00"):
        if not raw_entry:
            continue
        tab_idx = raw_entry.find(b"\t")
        if tab_idx <= 0:
            continue
        meta = raw_entry[:tab_idx].split()
        raw_path = raw_entry[tab_idx + 1 :]
        try:
            rel_path = normalize_rel_path(raw_path.decode("utf-8"))
        except (UnicodeDecodeError, FlowMapError):
            continue
        mode = meta[0] if meta else b""
        if mode == b"160000":
            submodules.add(rel_path)
            continue
        tracked_files.add(rel_path)
        parts = rel_path.split("/")
        for idx in range(1, len(parts)):
            tracked_dirs.add("/".join(parts[:idx]))
    return tracked_files, tracked_dirs, submodules


def _check_gitignored_paths(root: Path, rel_paths: list[str], *, timeout_s: float) -> set[str]:
    """Return subset of rel_paths ignored by Git rules (handles spaces/Unicode/negation)."""
    ignored: set[str] = set()
    if not rel_paths:
        return ignored

    for start in range(0, len(rel_paths), _GITIGNORE_BATCH_SIZE):
        batch = rel_paths[start : start + _GITIGNORE_BATCH_SIZE]
        payload = b"\x00".join(p.encode("utf-8") for p in batch) + b"\x00"
        proc = _run_git_bytes(
            root,
            ["check-ignore", "-z", "--stdin"],
            timeout_s=timeout_s,
            input_bytes=payload,
        )
        if proc is None:
            continue
        # Exit 0: some paths ignored; Exit 1: none ignored; >1: error.
        if proc.returncode not in (0, 1):
            continue
        for raw in proc.stdout.split(b"\x00"):
            if not raw:
                continue
            try:
                norm = normalize_rel_path(raw.decode("utf-8"))
            except (UnicodeDecodeError, FlowMapError):
                continue
            ignored.add(norm)
    return ignored


def _is_generated_dir(rel_dir: str) -> bool:
    parts = tuple(rel_dir.split("/"))
    for prefix in _GENERATED_DIR_PARTS:
        if parts == prefix or parts[: len(prefix)] == prefix:
            return True
    return False


def _is_submodule_dir(abs_dir: Path, rel_dir: str, tracked_submodules: set[str]) -> bool:
    if rel_dir in tracked_submodules:
        return True
    git_marker = abs_dir / ".git"
    try:
        os.lstat(git_marker)
        return True
    except OSError:
        return False


def _hash_regular_file(path: Path, max_bytes: int) -> tuple[str, int, str]:
    """Stream-hash a regular file without following symlinks.

    Returns (sha256_hex, bytes_read, file_type).
    """
    hasher = hashlib.sha256()
    bytes_read = 0
    first_chunk = True
    is_binary = False
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    fd = os.open(str(path), flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("not a regular file")
        with os.fdopen(fd, "rb") as fh:
            while True:
                chunk = fh.read(_READ_CHUNK_SIZE)
                if not chunk:
                    break
                bytes_read += len(chunk)
                if bytes_read > max_bytes:
                    raise _OversizedDuringRead(bytes_read)
                if first_chunk:
                    is_binary = is_binary_bytes(chunk)
                    first_chunk = False
                hasher.update(chunk)
    except _OversizedDuringRead:
        raise
    except Exception:
        raise
    return hasher.hexdigest(), bytes_read, ("binary" if is_binary else "text")


class _OversizedDuringRead(Exception):
    """Raised when a file grows past max_file_bytes while being read."""

    def __init__(self, bytes_read: int) -> None:
        super().__init__("file exceeded max_file_bytes while reading")
        self.bytes_read = bytes_read


def _fingerprint_symlink(root_resolved: Path, rel_path: str, candidate: Path, lst: os.stat_result) -> dict[str, Any]:
    """Build portable fingerprint for an internal symlink (no absolute machine paths)."""
    target_resolved = candidate.resolve()
    target_rel = os.path.relpath(str(target_resolved), str(root_resolved)).replace(os.sep, "/")
    return {
        "path": rel_path,
        "size": int(lst.st_size),
        "sha256": sha256_text(target_rel),
        "file_type": "symlink",
        "language": classify_language(rel_path),
        "mtime_ns": int(lst.st_mtime_ns),
    }


def scan_repository(
    root: Path,
    *,
    limits: FlowMapLimits = DEFAULT_LIMITS,
    include_generated: bool = False,
) -> dict[str, Any]:
    """Scan repository files deterministically with strict safety and resource bounds."""
    root_resolved = Path(root).resolve()
    if not root_resolved.exists() or not root_resolved.is_dir():
        raise FlowMapError("repository root does not exist or is not a directory")

    excluded_summary: dict[str, int] = {}
    fingerprints: dict[str, dict[str, Any]] = {}
    truncated = False
    files_enumerated = 0
    files_hashed = 0
    bytes_read = 0

    in_git = _is_git_worktree(root_resolved, timeout_s=limits.git_timeout_s)
    tracked_files: set[str] = set()
    tracked_dirs: set[str] = set()
    tracked_submodules: set[str] = set()
    if in_git:
        tracked_files, tracked_dirs, tracked_submodules = _load_git_index_info(
            root_resolved,
            timeout_s=limits.git_timeout_s,
        )

    candidates: list[tuple[str, Path, bool]] = []

    def _on_walk_error(_err: OSError) -> None:
        _inc(excluded_summary, "unreadable")

    for dirpath, dirnames, filenames in os.walk(
        str(root_resolved),
        topdown=True,
        followlinks=False,
        onerror=_on_walk_error,
    ):
        abs_dir = Path(dirpath)
        rel_dir = "" if abs_dir == root_resolved else abs_dir.relative_to(root_resolved).as_posix()

        dirnames.sort()
        filenames.sort()

        kept_dirs: list[str] = []
        for dname in dirnames:
            child_abs = abs_dir / dname
            raw_rel = f"{rel_dir}/{dname}" if rel_dir else dname
            try:
                child_rel = normalize_rel_path(raw_rel)
            except FlowMapError:
                _inc(excluded_summary, "invalid-path")
                continue

            if dname in DEFAULT_EXCLUDE_DIRS:
                _inc(excluded_summary, "excluded-dir")
                continue

            if not include_generated and _is_generated_dir(child_rel):
                _inc(excluded_summary, "generated-artifact")
                continue

            if child_abs.is_symlink():
                try:
                    safe_rel_path(root_resolved, child_rel)
                except FlowMapError:
                    _inc(excluded_summary, "symlink-escape")
                # Never descend into symlink directories to avoid traversal loops.
                continue

            if _is_submodule_dir(child_abs, child_rel, tracked_submodules):
                _inc(excluded_summary, "submodule")
                continue

            if in_git and child_rel not in tracked_dirs:
                dir_ignored = _check_gitignored_paths(
                    root_resolved,
                    [f"{child_rel}/"],
                    timeout_s=limits.git_timeout_s,
                )
                if dir_ignored:
                    # Wait: negation rules inside an ignored dir could exist only if
                    # Git itself stops matching the dir, which check-ignore respects.
                    _inc(excluded_summary, "gitignored")
                    continue

            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in filenames:
            raw_rel = f"{rel_dir}/{fname}" if rel_dir else fname
            try:
                file_rel = normalize_rel_path(raw_rel)
            except FlowMapError:
                _inc(excluded_summary, "invalid-path")
                continue

            if not include_generated and is_generated_path(file_rel):
                _inc(excluded_summary, "generated-artifact")
                continue

            if is_secret_filename(file_rel):
                _inc(excluded_summary, "secret-file")
                continue

            suffix = Path(file_rel).suffix.lower()
            if suffix in DEFAULT_EXCLUDE_SUFFIXES:
                _inc(excluded_summary, "excluded-suffix")
                continue

            file_abs = abs_dir / fname
            if file_abs.is_symlink():
                try:
                    safe_rel_path(root_resolved, file_rel)
                except FlowMapError:
                    _inc(excluded_summary, "symlink-escape")
                    continue

            if file_rel in tracked_submodules:
                _inc(excluded_summary, "submodule")
                continue

            candidates.append((file_rel, file_abs, file_rel in tracked_files))

    ignored_files: set[str] = set()
    if in_git:
        untracked_candidates = [rel for rel, _abs, is_tracked in candidates if not is_tracked]
        ignored_files = _check_gitignored_paths(
            root_resolved,
            untracked_candidates,
            timeout_s=limits.git_timeout_s,
        )

    for file_rel, file_abs, _is_tracked in candidates:
        if file_rel in ignored_files:
            _inc(excluded_summary, "gitignored")
            continue

        files_enumerated += 1
        if len(fingerprints) >= limits.max_files:
            truncated = True
            _inc(excluded_summary, "max-files-limit")
            continue

        try:
            lst = os.lstat(file_abs)
        except OSError:
            _inc(excluded_summary, "unreadable")
            fingerprints[file_rel] = {
                "path": file_rel,
                "size": 0,
                "sha256": None,
                "file_type": "unreadable",
                "language": classify_language(file_rel),
                "mtime_ns": 0,
            }
            continue

        if stat.S_ISLNK(lst.st_mode):
            try:
                safe_rel_path(root_resolved, file_rel)
            except FlowMapError:
                _inc(excluded_summary, "symlink-escape")
                continue
            try:
                fingerprints[file_rel] = _fingerprint_symlink(root_resolved, file_rel, file_abs, lst)
            except OSError:
                _inc(excluded_summary, "unreadable")
                fingerprints[file_rel] = {
                    "path": file_rel,
                    "size": int(lst.st_size),
                    "sha256": None,
                    "file_type": "unreadable",
                    "language": classify_language(file_rel),
                    "mtime_ns": int(lst.st_mtime_ns),
                }
            continue

        if not stat.S_ISREG(lst.st_mode):
            # Ignore FIFOs, sockets, devices safely without blocking on read.
            _inc(excluded_summary, "unreadable")
            continue

        if lst.st_size > limits.max_file_bytes:
            _inc(excluded_summary, "oversized")
            fingerprints[file_rel] = {
                "path": file_rel,
                "size": int(lst.st_size),
                "sha256": None,
                "file_type": "oversized",
                "language": classify_language(file_rel),
                "mtime_ns": int(lst.st_mtime_ns),
            }
            continue

        try:
            digest, n_read, file_type = _hash_regular_file(file_abs, limits.max_file_bytes)
            bytes_read += n_read
            files_hashed += 1
            fingerprints[file_rel] = {
                "path": file_rel,
                "size": int(lst.st_size),
                "sha256": digest,
                "file_type": file_type,
                "language": classify_language(file_rel),
                "mtime_ns": int(lst.st_mtime_ns),
            }
        except _OversizedDuringRead as exc:
            bytes_read += exc.bytes_read
            _inc(excluded_summary, "oversized")
            fingerprints[file_rel] = {
                "path": file_rel,
                "size": int(lst.st_size),
                "sha256": None,
                "file_type": "oversized",
                "language": classify_language(file_rel),
                "mtime_ns": int(lst.st_mtime_ns),
            }
        except OSError:
            _inc(excluded_summary, "unreadable")
            fingerprints[file_rel] = {
                "path": file_rel,
                "size": int(lst.st_size),
                "sha256": None,
                "file_type": "unreadable",
                "language": classify_language(file_rel),
                "mtime_ns": int(lst.st_mtime_ns),
            }

    sorted_fingerprints = {k: fingerprints[k] for k in sorted(fingerprints)}
    sorted_excluded = {k: excluded_summary[k] for k in sorted(excluded_summary)}
    return {
        "fingerprints": sorted_fingerprints,
        "excluded_summary": sorted_excluded,
        "truncated": truncated,
        "files_enumerated": files_enumerated,
        "files_hashed": files_hashed,
        "bytes_read": bytes_read,
    }


def compute_source_snapshot_id(fingerprints: dict[str, dict[str, Any]]) -> str:
    """Compute deterministic SHA-256 over sorted non-generated file fingerprints."""
    entries: list[list[Any]] = []
    for raw_path in sorted(fingerprints):
        if is_generated_path(raw_path):
            continue
        meta = fingerprints[raw_path]
        path = meta.get("path", raw_path)
        if is_generated_path(path):
            continue
        entries.append([
            path,
            int(meta.get("size", 0)),
            meta.get("sha256"),
            str(meta.get("file_type", "text")),
        ])
    payload = json.dumps(entries, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return sha256_bytes(payload.encode("utf-8"))


def diff_fingerprints(
    previous: dict[str, dict[str, Any]],
    current: dict[str, dict[str, Any]],
) -> dict[str, list[str]]:
    """Compare two fingerprint maps and return sorted added, modified, deleted lists."""
    prev_keys = {k for k in previous if not is_generated_path(k)}
    curr_keys = {k for k in current if not is_generated_path(k)}

    added = sorted(curr_keys - prev_keys)
    deleted = sorted(prev_keys - curr_keys)
    modified: list[str] = []

    for path in sorted(prev_keys & curr_keys):
        p = previous[path]
        c = current[path]
        if (
            p.get("size") != c.get("size")
            or p.get("sha256") != c.get("sha256")
            or p.get("file_type") != c.get("file_type")
        ):
            modified.append(path)

    return {
        "added": added,
        "modified": modified,
        "deleted": deleted,
    }
