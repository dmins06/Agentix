"""Read-only freshness verification for Agentix FlowMap snapshots and artifacts."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import stat
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from change_detector import detect_changes, inspect_git
from flowmap_common import (
    DEFAULT_LIMITS,
    FlowMapError,
    FlowMapLimits,
    SCHEMA_VERSION,
    SNAPSHOT_REL_PATH,
    dumps_deterministic,
    is_config_path,
    read_json_strict,
    repository_id,
    safe_rel_path,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAMPLE_LIMIT = 50
_READ_CHUNK_SIZE = 65_536
_STATE_REL_PATH = ".agentix/STATE.json"

_REQUIRED_SNAPSHOT_KEYS = (
    "schema_version",
    "generator_version",
    "repository_id",
    "source_snapshot_id",
    "generated_at",
    "generation_status",
    "sync_mode",
    "git",
    "file_fingerprints",
    "artifacts",
    "capabilities",
    "limitations",
)
_REQUIRED_GIT_KEYS = ("is_git_repo", "head", "branch", "detached", "unborn", "dirty")
_VALID_GEN_STATUS = frozenset({"complete", "partial", "failed"})
_VALID_SYNC_MODES = frozenset({"full", "incremental"})


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_snapshot_schema(snapshot: Any) -> list[str]:
    """Validate snapshot dict against Snapshot v1 contract; return error strings."""
    if not isinstance(snapshot, dict):
        return ["snapshot root must be a JSON object"]

    errors: list[str] = []
    version = snapshot.get("schema_version")
    if not _is_int(version) or version != SCHEMA_VERSION:
        errors.append(f"unsupported schema_version: {version!r} (expected {SCHEMA_VERSION})")

    for key in _REQUIRED_SNAPSHOT_KEYS:
        if key not in snapshot:
            errors.append(f"missing required field: {key}")

    if "generator_version" in snapshot and (
        not isinstance(snapshot["generator_version"], str) or not snapshot["generator_version"]
    ):
        errors.append("generator_version must be a nonempty string")

    if "repository_id" in snapshot and (
        not isinstance(snapshot["repository_id"], str) or not snapshot["repository_id"]
    ):
        errors.append("repository_id must be a nonempty string")

    snap_id = snapshot.get("source_snapshot_id")
    if "source_snapshot_id" in snapshot and (
        not isinstance(snap_id, str) or not _SHA256_RE.match(snap_id)
    ):
        errors.append("source_snapshot_id must be a 64-character lowercase hex SHA-256")

    if "generated_at" in snapshot and (
        not isinstance(snapshot["generated_at"], str) or not snapshot["generated_at"]
    ):
        errors.append("generated_at must be a nonempty string")

    if "generation_status" in snapshot and snapshot["generation_status"] not in _VALID_GEN_STATUS:
        errors.append("generation_status must be one of complete, partial, failed")

    if "sync_mode" in snapshot and snapshot["sync_mode"] not in _VALID_SYNC_MODES:
        errors.append("sync_mode must be one of full, incremental")

    git_meta = snapshot.get("git")
    if "git" in snapshot:
        if not isinstance(git_meta, dict):
            errors.append("git must be an object")
        else:
            for gkey in _REQUIRED_GIT_KEYS:
                if gkey not in git_meta:
                    errors.append(f"missing required git field: {gkey}")
            for bkey in ("is_git_repo", "detached", "unborn", "dirty"):
                if bkey in git_meta and not isinstance(git_meta[bkey], bool):
                    errors.append(f"git.{bkey} must be a boolean")
            for skey in ("head", "branch"):
                if skey in git_meta and git_meta[skey] is not None and not isinstance(git_meta[skey], str):
                    errors.append(f"git.{skey} must be a string or null")

    if "file_fingerprints" in snapshot and not isinstance(snapshot["file_fingerprints"], dict):
        errors.append("file_fingerprints must be an object")

    artifacts = snapshot.get("artifacts")
    if "artifacts" in snapshot:
        if not isinstance(artifacts, dict):
            errors.append("artifacts must be an object")
        else:
            for name, meta in sorted(artifacts.items()):
                if not isinstance(meta, dict):
                    errors.append(f"artifact {name!r} must be an object")
                    continue
                if not isinstance(meta.get("path"), str) or not meta["path"]:
                    errors.append(f"artifact {name!r} missing valid path")
                if not isinstance(meta.get("sha256"), str) or not _SHA256_RE.match(meta["sha256"]):
                    errors.append(f"artifact {name!r} missing valid sha256")
                if not _is_int(meta.get("bytes")) or meta["bytes"] < 0:
                    errors.append(f"artifact {name!r} missing valid bytes count")

    for lkey in ("capabilities", "limitations"):
        if lkey in snapshot:
            val = snapshot[lkey]
            if not isinstance(val, list) or not all(isinstance(item, str) for item in val):
                errors.append(f"{lkey} must be an array of strings")

    return errors


def _hash_artifact_file(path: Path) -> str:
    """Compute SHA-256 of a regular artifact file without following symlinks."""
    hasher = hashlib.sha256()
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(path), flags)
    with os.fdopen(fd, "rb") as fh:
        while True:
            chunk = fh.read(_READ_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _verify_artifacts(
    root: Path,
    artifacts: dict[str, dict[str, Any]],
) -> tuple[list[str], list[str], list[str]]:
    """Verify recorded artifact files strictly read-only.

    Returns (missing_artifacts, artifact_mismatches, diagnostic_reasons).
    """
    missing: list[str] = []
    mismatches: list[str] = []
    reasons: list[str] = []

    checked_paths: set[str] = set()
    for key in sorted(artifacts):
        meta = artifacts[key]
        rel = meta["path"]
        expected_sha = meta["sha256"]
        try:
            norm, target = safe_rel_path(root, rel)
        except FlowMapError as exc:
            if rel not in mismatches:
                mismatches.append(rel)
            reasons.append(f"artifact path rejected ({rel}): {exc}")
            continue

        if norm in checked_paths:
            continue
        checked_paths.add(norm)

        try:
            lst = os.lstat(target)
        except FileNotFoundError:
            missing.append(norm)
            reasons.append(f"missing generated artifact: {norm}")
            continue
        except OSError as exc:
            mismatches.append(norm)
            reasons.append(f"cannot stat artifact {norm}: {type(exc).__name__}")
            continue

        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
            mismatches.append(norm)
            reasons.append(f"artifact is not a regular file: {norm}")
            continue

        try:
            actual_sha = _hash_artifact_file(target)
        except OSError as exc:
            mismatches.append(norm)
            reasons.append(f"cannot read artifact {norm}: {type(exc).__name__}")
            continue

        if actual_sha != expected_sha:
            mismatches.append(norm)
            reasons.append(f"generated artifact checksum mismatch: {norm}")

    return sorted(missing), sorted(mismatches), reasons


def _check_project_state_freshness(root: Path, current_head: str | None) -> str:
    """Inspect curated .agentix/STATE.json strictly read-only."""
    try:
        _norm, state_path = safe_rel_path(root, _STATE_REL_PATH)
    except FlowMapError:
        return "unknown"
    if not state_path.exists():
        return "missing"
    try:
        state = read_json_strict(state_path)
    except FlowMapError:
        return "invalid"
    if not isinstance(state, dict):
        return "invalid"
    baseline = state.get("git_baseline")
    if baseline is None:
        return "unverified"
    if not isinstance(baseline, str):
        return "invalid"
    if current_head is None:
        return "unverified"
    return "aligned" if baseline == current_head else "drifted"


def _build_changed_summary(
    added: list[str],
    modified: list[str],
    deleted: list[str],
    renamed: list[dict[str, Any]],
    config_changes: list[str],
) -> dict[str, Any]:
    return {
        "added_count": len(added),
        "modified_count": len(modified),
        "deleted_count": len(deleted),
        "renamed_count": len(renamed),
        "config_changes_count": len(config_changes),
        "added": added[:_SAMPLE_LIMIT],
        "modified": modified[:_SAMPLE_LIMIT],
        "deleted": deleted[:_SAMPLE_LIMIT],
        "renamed": renamed[:_SAMPLE_LIMIT],
        "config_changes": config_changes[:_SAMPLE_LIMIT],
    }


def _empty_changed_summary() -> dict[str, Any]:
    return _build_changed_summary([], [], [], [], [])


def check_freshness(root: Path, *, limits: FlowMapLimits = DEFAULT_LIMITS) -> dict[str, Any]:
    """Check FlowMap snapshot and artifact freshness strictly read-only."""
    root_path = Path(root)
    try:
        root_resolved = root_path.resolve()
        repo_id = repository_id(root_resolved)
    except OSError:
        return {
            "repository_id": "repository",
            "recorded_head": None,
            "current_head": None,
            "recorded_snapshot_id": None,
            "current_snapshot_id": None,
            "freshness_status": "unknown",
            "source_freshness": "unknown",
            "generated_map_integrity": "unknown",
            "project_state_freshness": "unknown",
            "changed_summary": _empty_changed_summary(),
            "missing_artifacts": [],
            "artifact_mismatches": [],
            "reasons": ["repository root could not be resolved"],
            "recommended_next_action": "verify repository path and permissions, then re-run check_freshness",
            "git": {
                "is_git_repo": False,
                "git_root": None,
                "head": None,
                "branch": None,
                "detached": False,
                "unborn": False,
                "dirty": False,
                "capabilities": [],
                "limitations": ["repository-root-unavailable"],
                "errors": ["root-not-accessible"],
            },
            "capabilities": [],
            "limitations": ["repository-root-unavailable"],
        }

    if not root_resolved.exists() or not root_resolved.is_dir():
        git_info = inspect_git(root_resolved, limits=limits)
        return {
            "repository_id": repo_id,
            "recorded_head": None,
            "current_head": None,
            "recorded_snapshot_id": None,
            "current_snapshot_id": None,
            "freshness_status": "unknown",
            "source_freshness": "unknown",
            "generated_map_integrity": "unknown",
            "project_state_freshness": "unknown",
            "changed_summary": _empty_changed_summary(),
            "missing_artifacts": [],
            "artifact_mismatches": [],
            "reasons": ["repository root does not exist or is not a directory"],
            "recommended_next_action": "verify repository path and permissions, then re-run check_freshness",
            "git": git_info,
            "capabilities": git_info["capabilities"],
            "limitations": git_info["limitations"],
        }

    # Check snapshot path safety before reading.
    try:
        _norm, snapshot_path = safe_rel_path(root_resolved, SNAPSHOT_REL_PATH)
    except FlowMapError as exc:
        git_info = inspect_git(root_resolved, limits=limits)
        return {
            "repository_id": repo_id,
            "recorded_head": None,
            "current_head": git_info["head"],
            "recorded_snapshot_id": None,
            "current_snapshot_id": None,
            "freshness_status": "unknown",
            "source_freshness": "unknown",
            "generated_map_integrity": "unknown",
            "project_state_freshness": _check_project_state_freshness(root_resolved, git_info["head"]),
            "changed_summary": _empty_changed_summary(),
            "missing_artifacts": [],
            "artifact_mismatches": [],
            "reasons": [f"unsafe snapshot path: {exc}"],
            "recommended_next_action": "remove unsafe symlink or restore .agentix/snapshots/current.json",
            "git": git_info,
            "capabilities": git_info["capabilities"],
            "limitations": sorted({*git_info["limitations"], "unsafe-snapshot-path"}),
        }

    # Missing snapshot -> missing-map.
    if not snapshot_path.exists():
        try:
            changes = detect_changes(root_resolved, previous_snapshot=None, limits=limits)
            git_info = changes["git"]
            current_snapshot_id = changes["source_snapshot_id"]
            changed_summary = _build_changed_summary(
                changes["added"],
                changes["modified"],
                changes["deleted"],
                changes["renamed"],
                changes["config_changes"],
            )
            limitations = sorted(changes["limitations"])
        except (FlowMapError, OSError) as exc:
            git_info = inspect_git(root_resolved, limits=limits)
            current_snapshot_id = None
            changed_summary = _empty_changed_summary()
            limitations = sorted({*git_info["limitations"], f"scan-failed:{type(exc).__name__}"})

        return {
            "repository_id": repo_id,
            "recorded_head": None,
            "current_head": git_info["head"],
            "recorded_snapshot_id": None,
            "current_snapshot_id": current_snapshot_id,
            "freshness_status": "missing-map",
            "source_freshness": "missing",
            "generated_map_integrity": "missing",
            "project_state_freshness": _check_project_state_freshness(root_resolved, git_info["head"]),
            "changed_summary": changed_summary,
            "missing_artifacts": [SNAPSHOT_REL_PATH],
            "artifact_mismatches": [],
            "reasons": [f"no snapshot found at {SNAPSHOT_REL_PATH}"],
            "recommended_next_action": "run FlowMap initial sync to generate snapshot and maps",
            "git": git_info,
            "capabilities": git_info["capabilities"],
            "limitations": limitations,
        }

    # Reject symlinked or non-regular snapshot file.
    try:
        snap_lst = os.lstat(snapshot_path)
    except OSError as exc:
        git_info = inspect_git(root_resolved, limits=limits)
        return {
            "repository_id": repo_id,
            "recorded_head": None,
            "current_head": git_info["head"],
            "recorded_snapshot_id": None,
            "current_snapshot_id": None,
            "freshness_status": "unknown",
            "source_freshness": "unknown",
            "generated_map_integrity": "unknown",
            "project_state_freshness": _check_project_state_freshness(root_resolved, git_info["head"]),
            "changed_summary": _empty_changed_summary(),
            "missing_artifacts": [],
            "artifact_mismatches": [],
            "reasons": [f"cannot inspect snapshot file: {type(exc).__name__}"],
            "recommended_next_action": "verify permissions on .agentix/snapshots/current.json",
            "git": git_info,
            "capabilities": git_info["capabilities"],
            "limitations": git_info["limitations"],
        }

    if stat.S_ISLNK(snap_lst.st_mode) or not stat.S_ISREG(snap_lst.st_mode):
        git_info = inspect_git(root_resolved, limits=limits)
        return {
            "repository_id": repo_id,
            "recorded_head": None,
            "current_head": git_info["head"],
            "recorded_snapshot_id": None,
            "current_snapshot_id": None,
            "freshness_status": "incompatible-map",
            "source_freshness": "incompatible",
            "generated_map_integrity": "incompatible",
            "project_state_freshness": _check_project_state_freshness(root_resolved, git_info["head"]),
            "changed_summary": _empty_changed_summary(),
            "missing_artifacts": [],
            "artifact_mismatches": [SNAPSHOT_REL_PATH],
            "reasons": ["snapshot path is not a regular file"],
            "recommended_next_action": "remove invalid snapshot file and re-run FlowMap sync",
            "git": git_info,
            "capabilities": git_info["capabilities"],
            "limitations": git_info["limitations"],
        }

    # Parse & validate snapshot JSON strictly.
    try:
        snapshot = read_json_strict(snapshot_path)
    except FlowMapError as exc:
        git_info = inspect_git(root_resolved, limits=limits)
        return {
            "repository_id": repo_id,
            "recorded_head": None,
            "current_head": git_info["head"],
            "recorded_snapshot_id": None,
            "current_snapshot_id": None,
            "freshness_status": "incompatible-map",
            "source_freshness": "incompatible",
            "generated_map_integrity": "incompatible",
            "project_state_freshness": _check_project_state_freshness(root_resolved, git_info["head"]),
            "changed_summary": _empty_changed_summary(),
            "missing_artifacts": [],
            "artifact_mismatches": [],
            "reasons": [f"invalid snapshot JSON: {exc}"],
            "recommended_next_action": "regenerate snapshot with FlowMap full sync",
            "git": git_info,
            "capabilities": git_info["capabilities"],
            "limitations": git_info["limitations"],
        }

    schema_errors = _validate_snapshot_schema(snapshot)
    if schema_errors:
        git_info = inspect_git(root_resolved, limits=limits)
        rec_head = None
        if isinstance(snapshot, dict) and isinstance(snapshot.get("git"), dict):
            raw_head = snapshot["git"].get("head")
            rec_head = raw_head if isinstance(raw_head, str) else None
        raw_snap_id = snapshot.get("source_snapshot_id") if isinstance(snapshot, dict) else None
        rec_snap_id = raw_snap_id if isinstance(raw_snap_id, str) else None
        return {
            "repository_id": repo_id,
            "recorded_head": rec_head,
            "current_head": git_info["head"],
            "recorded_snapshot_id": rec_snap_id,
            "current_snapshot_id": None,
            "freshness_status": "incompatible-map",
            "source_freshness": "incompatible",
            "generated_map_integrity": "incompatible",
            "project_state_freshness": _check_project_state_freshness(root_resolved, git_info["head"]),
            "changed_summary": _empty_changed_summary(),
            "missing_artifacts": [],
            "artifact_mismatches": [],
            "reasons": schema_errors,
            "recommended_next_action": "regenerate snapshot with FlowMap full sync to match schema v1",
            "git": git_info,
            "capabilities": git_info["capabilities"],
            "limitations": git_info["limitations"],
        }

    recorded_head: str | None = snapshot["git"]["head"]
    recorded_snapshot_id: str = snapshot["source_snapshot_id"]

    # Detect current changes & compute live source snapshot ID.
    try:
        changes = detect_changes(root_resolved, previous_snapshot=snapshot, limits=limits)
    except (FlowMapError, OSError) as exc:
        git_info = inspect_git(root_resolved, limits=limits)
        return {
            "repository_id": repo_id,
            "recorded_head": recorded_head,
            "current_head": git_info["head"],
            "recorded_snapshot_id": recorded_snapshot_id,
            "current_snapshot_id": None,
            "freshness_status": "unknown",
            "source_freshness": "unknown",
            "generated_map_integrity": "unknown",
            "project_state_freshness": _check_project_state_freshness(root_resolved, git_info["head"]),
            "changed_summary": _empty_changed_summary(),
            "missing_artifacts": [],
            "artifact_mismatches": [],
            "reasons": [f"failed to inspect repository state: {exc}"],
            "recommended_next_action": "resolve filesystem/Git error and re-run check_freshness",
            "git": git_info,
            "capabilities": git_info["capabilities"],
            "limitations": sorted({*git_info["limitations"], "inspection-error"}),
        }

    git_info = changes["git"]
    current_head: str | None = git_info["head"]
    current_snapshot_id: str = changes["source_snapshot_id"]
    limitations: list[str] = sorted(changes["limitations"])
    capabilities: list[str] = sorted(git_info["capabilities"])

    # Verify generated artifact integrity.
    missing_artifacts, artifact_mismatches, artifact_reasons = _verify_artifacts(
        root_resolved,
        snapshot["artifacts"],
    )

    since = changes["since_snapshot"]
    snap_added = list(since["added"])
    snap_modified = list(since["modified"])
    snap_deleted = list(since["deleted"])
    snap_renamed = list(since["renamed_inferred"])
    snap_config = sorted({
        p for p in (*snap_added, *snap_modified, *snap_deleted) if is_config_path(p)
    })
    changed_summary = _build_changed_summary(
        snap_added,
        snap_modified,
        snap_deleted,
        snap_renamed,
        snap_config,
    )

    reasons: list[str] = []
    artifacts_ok = not missing_artifacts and not artifact_mismatches
    project_state_freshness = _check_project_state_freshness(root_resolved, current_head)

    if changes["stats"]["truncated"]:
        reasons.append("repository scan truncated by max_files limit; freshness cannot be verified completely")
        reasons.extend(artifact_reasons)
        freshness_status = "unknown"
        source_freshness = "unknown"
        if artifacts_ok:
            generated_map_integrity = "valid"
        elif missing_artifacts and not artifact_mismatches:
            generated_map_integrity = "missing"
        else:
            generated_map_integrity = "tampered"
        recommended = "increase max_files limit or narrow excluded paths, then re-run check_freshness"
    elif current_snapshot_id == recorded_snapshot_id:
        source_freshness = "fresh"
        if git_info["dirty"]:
            reasons.append("working tree has uncommitted changes, but source content matches recorded snapshot")
        if recorded_head != current_head:
            reasons.append(
                f"HEAD changed from {recorded_head or 'none'} to {current_head or 'none'}, "
                "but source content matches recorded snapshot"
            )
        if artifacts_ok:
            freshness_status = "fresh"
            generated_map_integrity = "valid"
            if not reasons:
                reasons.append("source snapshot ID and all generated artifacts match recorded snapshot")
            recommended = "no sync required; FlowMap artifacts are up to date"
        else:
            freshness_status = "partially-stale"
            generated_map_integrity = "missing" if (missing_artifacts and not artifact_mismatches) else "tampered"
            reasons.extend(artifact_reasons)
            recommended = "run FlowMap sync to regenerate missing or modified artifacts"
    else:
        freshness_status = "stale"
        source_freshness = "stale"
        if recorded_head == current_head:
            reasons.append("HEAD unchanged but file contents changed")
        else:
            reasons.append(
                f"HEAD changed from {recorded_head or 'none'} to {current_head or 'none'} "
                "and source contents changed"
            )
        if artifacts_ok:
            generated_map_integrity = "valid"
        else:
            generated_map_integrity = "missing" if (missing_artifacts and not artifact_mismatches) else "tampered"
            reasons.extend(artifact_reasons)
        recommended = "run FlowMap incremental sync to update snapshot and affected artifacts"

    return {
        "repository_id": repo_id,
        "recorded_head": recorded_head,
        "current_head": current_head,
        "recorded_snapshot_id": recorded_snapshot_id,
        "current_snapshot_id": current_snapshot_id,
        "freshness_status": freshness_status,
        "source_freshness": source_freshness,
        "generated_map_integrity": generated_map_integrity,
        "project_state_freshness": project_state_freshness,
        "changed_summary": changed_summary,
        "missing_artifacts": missing_artifacts,
        "artifact_mismatches": artifact_mismatches,
        "reasons": reasons,
        "recommended_next_action": recommended,
        "git": git_info,
        "capabilities": capabilities,
        "limitations": limitations,
    }


def _format_text(report: dict[str, Any]) -> str:
    summary = report["changed_summary"]
    lines = [
        f"FlowMap Freshness: {report['freshness_status']}",
        f"Repository: {report['repository_id']}",
        f"Source freshness: {report['source_freshness']}",
        f"Generated map integrity: {report['generated_map_integrity']}",
        f"Project state freshness: {report['project_state_freshness']}",
        f"HEAD: recorded={report['recorded_head'] or 'none'} current={report['current_head'] or 'none'}",
        f"Snapshot: recorded={report['recorded_snapshot_id'] or 'none'} current={report['current_snapshot_id'] or 'none'}",
        (
            "Changes: "
            f"added={summary['added_count']} "
            f"modified={summary['modified_count']} "
            f"deleted={summary['deleted_count']} "
            f"renamed={summary['renamed_count']} "
            f"config={summary['config_changes_count']}"
        ),
    ]
    if report["missing_artifacts"]:
        lines.append(f"Missing artifacts: {', '.join(report['missing_artifacts'])}")
    if report["artifact_mismatches"]:
        lines.append(f"Artifact mismatches: {', '.join(report['artifact_mismatches'])}")
    if report["reasons"]:
        lines.append("Reasons:")
        for reason in report["reasons"]:
            lines.append(f"  - {reason}")
    lines.append(f"Next action: {report['recommended_next_action']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only FlowMap snapshot and artifact freshness checker.",
    )
    parser.add_argument(
        "--root",
        default=".",
        help="Target repository root directory (default: current directory).",
    )
    parser.add_argument(
        "--format",
        choices=("json", "text"),
        default="json",
        dest="output_format",
        help="Output format (default: json).",
    )
    args = parser.parse_args(argv)

    try:
        report = check_freshness(Path(args.root))
    except Exception as exc:  # pragma: no cover - defensive CLI boundary
        sys.stderr.write(f"check_freshness error: {exc}\n")
        return 2

    if args.output_format == "json":
        sys.stdout.write(dumps_deterministic(report))
    else:
        sys.stdout.write(_format_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
