"""Read-only architectural, reference, symbol, dependency, snapshot, and state drift detector."""

from __future__ import annotations

import argparse
import os
import re
import stat
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

try:
    from . import change_detector
    from . import check_freshness
    from . import file_fingerprint
    from . import flowmap_common as common
except ImportError:
    _SCRIPT_DIR = str(Path(__file__).resolve().parent)
    if _SCRIPT_DIR not in sys.path:
        sys.path.insert(0, _SCRIPT_DIR)
    import change_detector  # type: ignore[no-redef]
    import check_freshness  # type: ignore[no-redef]
    import file_fingerprint  # type: ignore[no-redef]
    import flowmap_common as common  # type: ignore[no-redef]


DEFAULT_LIMITS = common.DEFAULT_LIMITS
FlowMapLimits = common.FlowMapLimits

_FILE_MAP_REL_PATH = ".agentix/FILE_MAP.json"
_STATE_REL_PATH = ".agentix/STATE.json"
_INDEX_REL_PATH = ".agentix/INDEX.md"
_ARCH_REL_PATH = ".agentix/ARCHITECTURE.mmd"

_CATEGORIES = ("structural", "dependency", "symbol", "reference", "snapshot", "state")
_SEVERITIES = ("error", "warning", "informational")
_SEVERITY_RANK = {"error": 0, "warning": 1, "informational": 2}

_MERMAID_NODE_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)\[[^\[\]]+\]$")
_MERMAID_EDGE_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*) -->\s*(?:\|[^|]+\|\s*)?([A-Za-z][A-Za-z0-9_]*)$")
_MD_LINK_RE = re.compile(r"!?\[[^\]\n]*\]\(([^)\n]+)\)")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")

_BASE_LIMITATIONS: tuple[str, ...] = (
    "Distinguishes designed architecture (human-authored ARCHITECTURE.mmd/FILE_MAP.json) from observed static structure "
    "(SYMBOL_MAP.json/DEPENDENCY_GRAPH.json) and runtime behavior.",
    "Static analysis cannot infer full runtime architecture, dynamic imports, reflection, or runtime configuration wiring.",
    "Human-authored artifacts are never auto-fixed and always carry auto_fix_eligible=False.",
)


def _drift_id(category: str, severity: str, artifact: str, message: str, evidence: str) -> str:
    payload = "\x00".join((category, severity, artifact, message, evidence))
    return f"DRIFT-{common.sha256_text(payload)[:12]}"


def _add_finding(
    findings: list[dict[str, Any]],
    *,
    category: str,
    severity: str,
    artifact: str,
    message: str,
    evidence: str,
    suggested_correction: str,
    auto_fix_eligible: bool,
    uncertainty: str = "confirmed",
) -> None:
    safe_artifact = artifact.replace("\\", "/")
    # Hard safety invariant: human-authored artifacts are never auto-fix eligible.
    effective_auto_fix = bool(auto_fix_eligible) and common.is_generated_path(safe_artifact)
    findings.append({
        "drift_id": _drift_id(category, severity, safe_artifact, message, evidence),
        "category": category,
        "severity": severity,
        "artifact": safe_artifact,
        "message": message,
        "evidence": evidence,
        "suggested_correction": suggested_correction,
        "auto_fix_eligible": effective_auto_fix,
        "uncertainty": uncertainty,
    })


def _load_optional_json(root: Path, rel_path: str) -> tuple[Any | None, bool, str | None]:
    """Return (data, exists, error_message) strictly read-only."""
    try:
        _norm, path = common.safe_rel_path(root, rel_path)
    except common.FlowMapError as exc:
        return None, False, str(exc)
    if not path.exists():
        return None, False, None
    try:
        lst = os.lstat(path)
    except OSError as exc:
        return None, True, f"stat failed: {type(exc).__name__}"
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        return None, True, "not a regular file"
    try:
        return common.read_json_strict(path), True, None
    except common.FlowMapError as exc:
        return None, True, str(exc)


def _outside_code(text: str) -> str:
    """Strip fenced code blocks and inline code spans (matching scripts/validate_scaffold.py)."""
    lines: list[str] = []
    fence: str | None = None
    for line in text.splitlines():
        match = _FENCE_RE.match(line)
        if match:
            marker, suffix = match.groups()
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence) and not suffix.strip():
                fence = None
            continue
        if fence is None:
            lines.append(re.sub(r"`[^`]*`", "", line))
    return "\n".join(lines)


def _heading_ids(text: str) -> set[str]:
    counts: dict[str, int] = {}
    anchors: set[str] = set()
    for heading in re.findall(r"^#{1,6}\s+(.+?)\s*#*$", _outside_code(text), re.M):
        slug = re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        count = counts.get(slug, 0)
        anchors.add(f"{slug}-{count}" if count else slug)
        counts[slug] = count + 1
    return anchors


def _diagram_errors(text: str) -> list[str]:
    """Validate Mermaid flowchart syntax matching scripts/validate_scaffold.py."""
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("%%")
    ]
    if not lines or lines[0] != "flowchart TD":
        return ["diagram must start with flowchart TD"]
    nodes: set[str] = set()
    edges: list[tuple[str, str]] = []
    errors: list[str] = []
    for line in lines[1:]:
        node = _MERMAID_NODE_RE.fullmatch(line)
        edge = _MERMAID_EDGE_RE.fullmatch(line)
        if node:
            node_id = node.group(1)
            if node_id in nodes:
                errors.append(f"duplicate diagram node: {node_id}")
            nodes.add(node_id)
        elif edge:
            edges.append((edge.group(1), edge.group(2)))
        else:
            errors.append(f"unsupported diagram statement: {line}")
    if not nodes or not edges:
        errors.append("diagram needs nodes and relationships")
    if any(src not in nodes or dst not in nodes for src, dst in edges):
        errors.append("diagram edge references an undeclared node")
    return errors


def _check_file_map(
    root: Path,
    fingerprints: dict[str, dict[str, Any]],
    findings: list[dict[str, Any]],
) -> None:
    data, exists, err = _load_optional_json(root, _FILE_MAP_REL_PATH)
    if not exists:
        return
    if err is not None:
        _add_finding(
            findings,
            category="reference",
            severity="error",
            artifact=_FILE_MAP_REL_PATH,
            message="FILE_MAP.json could not be parsed as strict JSON",
            evidence=err,
            suggested_correction="Fix JSON syntax/encoding in .agentix/FILE_MAP.json manually.",
            auto_fix_eligible=False,
        )
        return
    if not isinstance(data, dict) or data.get("schema_version") != common.SCHEMA_VERSION or isinstance(data.get("schema_version"), bool):
        _add_finding(
            findings,
            category="reference",
            severity="error",
            artifact=_FILE_MAP_REL_PATH,
            message="FILE_MAP.json has unsupported or missing schema_version",
            evidence=f"schema_version={data.get('schema_version')!r}" if isinstance(data, dict) else f"type={type(data).__name__}",
            suggested_correction="Update .agentix/FILE_MAP.json to schema_version 1.",
            auto_fix_eligible=False,
        )
        return

    mapped_paths: set[str] = set()
    modules = data.get("modules")
    if isinstance(modules, list):
        for mod in modules:
            if not isinstance(mod, dict):
                continue
            mod_id = str(mod.get("id") or "<unnamed>")
            paths = mod.get("paths")
            if not isinstance(paths, list):
                continue
            for raw_path in paths:
                if not isinstance(raw_path, str) or not raw_path:
                    continue
                try:
                    norm, target = common.safe_rel_path(root, raw_path)
                except common.FlowMapError as exc:
                    _add_finding(
                        findings,
                        category="reference",
                        severity="error",
                        artifact=_FILE_MAP_REL_PATH,
                        message=f"Module '{mod_id}' references unsafe path",
                        evidence=f"{raw_path}: {exc}",
                        suggested_correction=f"Replace or remove invalid path '{raw_path}' in .agentix/FILE_MAP.json.",
                        auto_fix_eligible=False,
                    )
                    continue
                mapped_paths.add(norm)
                if not target.is_file():
                    _add_finding(
                        findings,
                        category="reference",
                        severity="error",
                        artifact=_FILE_MAP_REL_PATH,
                        message=f"Module '{mod_id}' references missing file",
                        evidence=f"missing path: {norm}",
                        suggested_correction=f"Update module '{mod_id}' paths in .agentix/FILE_MAP.json after verifying rename/deletion.",
                        auto_fix_eligible=False,
                    )

    flows = data.get("flows")
    if isinstance(flows, list):
        for flow in flows:
            if not isinstance(flow, dict):
                continue
            flow_id = str(flow.get("id") or "<unnamed>")
            flow_path = flow.get("path")
            if not isinstance(flow_path, str) or not flow_path:
                _add_finding(
                    findings,
                    category="reference",
                    severity="error",
                    artifact=_FILE_MAP_REL_PATH,
                    message=f"Flow '{flow_id}' is missing a valid path",
                    evidence=f"path={flow_path!r}",
                    suggested_correction=f"Set a valid repo-relative .mmd path for flow '{flow_id}'.",
                    auto_fix_eligible=False,
                )
                continue
            try:
                norm, target = common.safe_rel_path(root, flow_path)
            except common.FlowMapError as exc:
                _add_finding(
                    findings,
                    category="reference",
                    severity="error",
                    artifact=_FILE_MAP_REL_PATH,
                    message=f"Flow '{flow_id}' references unsafe path",
                    evidence=f"{flow_path}: {exc}",
                    suggested_correction=f"Replace invalid path '{flow_path}' for flow '{flow_id}'.",
                    auto_fix_eligible=False,
                )
                continue
            if not norm.endswith(".mmd") or not target.is_file():
                _add_finding(
                    findings,
                    category="reference",
                    severity="error",
                    artifact=_FILE_MAP_REL_PATH,
                    message=f"Flow '{flow_id}' has invalid or missing .mmd path",
                    evidence=f"path: {norm}",
                    suggested_correction=f"Update or restore flow diagram '{norm}' referenced by flow '{flow_id}'.",
                    auto_fix_eligible=False,
                )

    # Identify unmapped top-level Python packages or modules.
    if mapped_paths:
        unmapped_units: dict[str, str] = {}
        for rel_path in sorted(fingerprints):
            if common.is_generated_path(rel_path) or rel_path.startswith(".agentix/"):
                continue
            if not rel_path.endswith((".py", ".pyi")):
                continue
            if common.is_test_path(rel_path):
                continue
            is_covered = any(
                rel_path == mp or rel_path.startswith(f"{mp.rstrip('/')}/")
                for mp in mapped_paths
            )
            if is_covered:
                continue
            parts = rel_path.split("/")
            top_unit = parts[0] if len(parts) > 1 else rel_path
            # Avoid treating `src` as a single opaque unit if it contains subpackages.
            if parts[0] == "src" and len(parts) >= 2:
                top_unit = f"{parts[0]}/{parts[1]}"
            unmapped_units.setdefault(top_unit, rel_path)

        for top_unit, sample_file in sorted(unmapped_units.items()):
            _add_finding(
                findings,
                category="structural",
                severity="informational",
                artifact=_FILE_MAP_REL_PATH,
                message=f"Top-level Python unit '{top_unit}' is not referenced in FILE_MAP.json",
                evidence=f"example file: {sample_file}",
                suggested_correction=f"Review whether '{top_unit}' should be added to a module entry in .agentix/FILE_MAP.json.",
                auto_fix_eligible=False,
                uncertainty="likely",
            )


def _check_state_json(
    root: Path,
    git_info: dict[str, Any],
    findings: list[dict[str, Any]],
) -> None:
    data, exists, err = _load_optional_json(root, _STATE_REL_PATH)
    if not exists:
        return
    if err is not None:
        _add_finding(
            findings,
            category="state",
            severity="error",
            artifact=_STATE_REL_PATH,
            message="STATE.json could not be parsed as strict JSON",
            evidence=err,
            suggested_correction="Fix JSON syntax/encoding in .agentix/STATE.json manually.",
            auto_fix_eligible=False,
        )
        return
    if not isinstance(data, dict):
        _add_finding(
            findings,
            category="state",
            severity="error",
            artifact=_STATE_REL_PATH,
            message="STATE.json root must be a JSON object",
            evidence=f"type={type(data).__name__}",
            suggested_correction="Restore valid STATE.json object structure.",
            auto_fix_eligible=False,
        )
        return

    current_head = git_info.get("head") if git_info.get("is_git_repo") else None
    baseline = data.get("git_baseline")
    if current_head is not None:
        if baseline is None:
            _add_finding(
                findings,
                category="state",
                severity="warning",
                artifact=_STATE_REL_PATH,
                message="STATE.json is missing git_baseline while repository has a Git HEAD",
                evidence=f"git_baseline=None, current_head={current_head}",
                suggested_correction="Review project state and update git_baseline in .agentix/STATE.json after verification.",
                auto_fix_eligible=False,
            )
        elif baseline != current_head:
            _add_finding(
                findings,
                category="state",
                severity="warning",
                artifact=_STATE_REL_PATH,
                message="STATE.json git_baseline differs from current Git HEAD",
                evidence=f"git_baseline={baseline}, current_head={current_head}",
                suggested_correction="Re-verify project state against current HEAD and update .agentix/STATE.json manually.",
                auto_fix_eligible=False,
            )

    validation = data.get("validation")
    if isinstance(validation, dict) and validation.get("status") == "passed":
        test_ev = data.get("test_evidence")
        has_snap_link = any(
            isinstance(src.get(k), str) and bool(src.get(k).strip())
            for src in (
                validation,
                test_ev if isinstance(test_ev, dict) else {},
                data,
            )
            for k in ("snapshot_id", "source_snapshot_id", "recorded_snapshot_id")
        )
        if not has_snap_link:
            _add_finding(
                findings,
                category="state",
                severity="informational",
                artifact=_STATE_REL_PATH,
                message="STATE.json records validation.status='passed' without a snapshot_id link",
                evidence="no snapshot_id/source_snapshot_id in validation, test_evidence, or state root",
                suggested_correction="Bind validation evidence to a source_snapshot_id so test freshness can be verified automatically.",
                auto_fix_eligible=False,
            )


def _check_index_and_arch(root: Path, findings: list[dict[str, Any]]) -> None:
    try:
        _norm, index_path = common.safe_rel_path(root, _INDEX_REL_PATH)
    except common.FlowMapError:
        index_path = None

    if index_path is not None and index_path.is_file() and not index_path.is_symlink():
        try:
            text = index_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            _add_finding(
                findings,
                category="reference",
                severity="error",
                artifact=_INDEX_REL_PATH,
                message="INDEX.md could not be read as UTF-8",
                evidence=str(exc),
                suggested_correction="Restore valid UTF-8 encoding in .agentix/INDEX.md.",
                auto_fix_eligible=False,
            )
        else:
            for raw_target in _MD_LINK_RE.findall(_outside_code(text)):
                target = raw_target.strip().strip("<>")
                parsed = urlsplit(target)
                if parsed.scheme in {"http", "https", "mailto"}:
                    continue
                if parsed.scheme or parsed.netloc:
                    _add_finding(
                        findings,
                        category="reference",
                        severity="error",
                        artifact=_INDEX_REL_PATH,
                        message="INDEX.md contains unsupported local link scheme",
                        evidence=f"link: {target}",
                        suggested_correction="Use a repository-relative Markdown link in .agentix/INDEX.md.",
                        auto_fix_eligible=False,
                    )
                    continue
                dest = (index_path.parent / unquote(parsed.path)).resolve() if parsed.path else index_path.resolve()
                if not dest.is_relative_to(root) or not dest.exists():
                    _add_finding(
                        findings,
                        category="reference",
                        severity="error",
                        artifact=_INDEX_REL_PATH,
                        message="INDEX.md contains broken or external local link",
                        evidence=f"link: {target}",
                        suggested_correction=f"Fix or remove broken link '{target}' in .agentix/INDEX.md.",
                        auto_fix_eligible=False,
                    )
                elif parsed.fragment and dest.suffix == ".md":
                    try:
                        dest_text = dest.read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError):
                        continue
                    if unquote(parsed.fragment) not in _heading_ids(dest_text):
                        _add_finding(
                            findings,
                            category="reference",
                            severity="error",
                            artifact=_INDEX_REL_PATH,
                            message="INDEX.md link references missing heading anchor",
                            evidence=f"link: {target}",
                            suggested_correction=f"Update heading anchor in link '{target}' inside .agentix/INDEX.md.",
                            auto_fix_eligible=False,
                        )

    try:
        _norm, arch_path = common.safe_rel_path(root, _ARCH_REL_PATH)
    except common.FlowMapError:
        arch_path = None

    if arch_path is not None and arch_path.is_file() and not arch_path.is_symlink():
        try:
            arch_text = arch_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            _add_finding(
                findings,
                category="structural",
                severity="warning",
                artifact=_ARCH_REL_PATH,
                message="ARCHITECTURE.mmd could not be read as UTF-8",
                evidence=str(exc),
                suggested_correction="Fix encoding of human-authored .agentix/ARCHITECTURE.mmd manually.",
                auto_fix_eligible=False,
            )
        else:
            for err in _diagram_errors(arch_text):
                _add_finding(
                    findings,
                    category="structural",
                    severity="warning",
                    artifact=_ARCH_REL_PATH,
                    message="ARCHITECTURE.mmd has Mermaid compatibility error",
                    evidence=err,
                    suggested_correction="Fix .agentix/ARCHITECTURE.mmd manually (compare against .agentix/generated/OBSERVED_ARCHITECTURE.mmd).",
                    auto_fix_eligible=False,
                )


def _check_snapshot(
    root: Path,
    curr_snapshot_id: str,
    provided_snapshot: dict[str, Any] | None,
    findings: list[dict[str, Any]],
) -> tuple[bool, dict[str, Any] | None]:
    """Check snapshot existence, schema, artifact hashes, and source freshness.

    Returns (baseline_missing, valid_snapshot_or_none).
    """
    if provided_snapshot is not None:
        snap = provided_snapshot
    else:
        data, exists, err = _load_optional_json(root, common.SNAPSHOT_REL_PATH)
        if not exists:
            _add_finding(
                findings,
                category="snapshot",
                severity="error",
                artifact=common.SNAPSHOT_REL_PATH,
                message="FlowMap baseline snapshot is missing",
                evidence=f"missing file: {common.SNAPSHOT_REL_PATH}",
                suggested_correction="Run sync_flowmap.py --apply to create an initial FlowMap snapshot.",
                auto_fix_eligible=True,
            )
            return True, None
        if err is not None:
            _add_finding(
                findings,
                category="snapshot",
                severity="error",
                artifact=common.SNAPSHOT_REL_PATH,
                message="FlowMap snapshot is corrupt or unreadable",
                evidence=err,
                suggested_correction="Run sync_flowmap.py --apply --full to rebuild the snapshot.",
                auto_fix_eligible=True,
            )
            return True, None
        snap = data

    schema_errors = check_freshness._validate_snapshot_schema(snap)
    if schema_errors:
        _add_finding(
            findings,
            category="snapshot",
            severity="error",
            artifact=common.SNAPSHOT_REL_PATH,
            message="FlowMap snapshot failed schema validation or uses incompatible schema_version",
            evidence="; ".join(schema_errors[:5]),
            suggested_correction="Run sync_flowmap.py --apply --full to regenerate a schema v1 snapshot.",
            auto_fix_eligible=True,
        )
        return False, None

    assert isinstance(snap, dict)
    rec_snap_id = snap.get("source_snapshot_id")
    if rec_snap_id != curr_snapshot_id:
        _add_finding(
            findings,
            category="snapshot",
            severity="warning",
            artifact=common.SNAPSHOT_REL_PATH,
            message="Recorded source_snapshot_id is stale relative to current repository files",
            evidence=f"recorded={rec_snap_id}, current={curr_snapshot_id}",
            suggested_correction="Run sync_flowmap.py --apply to synchronize generated artifacts.",
            auto_fix_eligible=True,
        )

    artifacts = snap.get("artifacts", {})
    if isinstance(artifacts, dict):
        missing, mismatches, _reasons = check_freshness._verify_artifacts(root, artifacts)
        for rel_path in missing:
            target_art = rel_path if common.is_generated_path(rel_path) else common.SNAPSHOT_REL_PATH
            _add_finding(
                findings,
                category="snapshot",
                severity="warning",
                artifact=target_art,
                message="Generated artifact recorded in snapshot is missing",
                evidence=f"missing artifact: {rel_path}",
                suggested_correction="Run sync_flowmap.py --apply to regenerate missing generated artifacts.",
                auto_fix_eligible=True,
            )
        for rel_path in mismatches:
            target_art = rel_path if common.is_generated_path(rel_path) else common.SNAPSHOT_REL_PATH
            _add_finding(
                findings,
                category="snapshot",
                severity="warning",
                artifact=target_art,
                message="Generated artifact SHA-256 does not match snapshot record",
                evidence=f"checksum mismatch: {rel_path}",
                suggested_correction="Run sync_flowmap.py --apply to regenerate tampered or out-of-date artifact.",
                auto_fix_eligible=True,
            )

    return False, snap


def _check_symbol_map(
    root: Path,
    provided_sym: dict[str, Any] | None,
    findings: list[dict[str, Any]],
) -> None:
    if provided_sym is not None:
        sym_map = provided_sym
    else:
        data, exists, err = _load_optional_json(root, common.SYMBOL_MAP_REL_PATH)
        if not exists:
            return
        if err is not None:
            _add_finding(
                findings,
                category="symbol",
                severity="error",
                artifact=common.SYMBOL_MAP_REL_PATH,
                message="SYMBOL_MAP.json is corrupt or unreadable",
                evidence=err,
                suggested_correction="Run sync_flowmap.py --apply --full to regenerate SYMBOL_MAP.json.",
                auto_fix_eligible=True,
            )
            return
        sym_map = data

    if not isinstance(sym_map, dict) or sym_map.get("schema_version") != common.SCHEMA_VERSION or isinstance(sym_map.get("schema_version"), bool):
        _add_finding(
            findings,
            category="symbol",
            severity="error",
            artifact=common.SYMBOL_MAP_REL_PATH,
            message="SYMBOL_MAP.json has incompatible schema_version",
            evidence=f"schema_version={sym_map.get('schema_version')!r}" if isinstance(sym_map, dict) else f"type={type(sym_map).__name__}",
            suggested_correction="Run sync_flowmap.py --apply --full to regenerate SYMBOL_MAP.json.",
            auto_fix_eligible=True,
        )
        return

    parse_errors = sym_map.get("parse_errors", [])
    if isinstance(parse_errors, list):
        for err_obj in parse_errors:
            if not isinstance(err_obj, dict):
                continue
            src_path = str(err_obj.get("path") or common.SYMBOL_MAP_REL_PATH)
            msg = str(err_obj.get("message") or "parse error")
            line = err_obj.get("line")
            evidence = f"{src_path}:{line}: {msg}" if isinstance(line, int) else f"{src_path}: {msg}"
            _add_finding(
                findings,
                category="symbol",
                severity="warning",
                artifact=src_path,
                message="Syntax or parse error recorded in symbol map",
                evidence=evidence,
                suggested_correction=f"Fix syntax or encoding error in '{src_path}' and re-run sync_flowmap.py --apply.",
                auto_fix_eligible=False,
            )

    files = sym_map.get("files", {})
    if not isinstance(files, dict):
        return

    line_count_cache: dict[str, int | None] = {}

    def _actual_line_count(rel_path: str) -> int | None:
        if rel_path in line_count_cache:
            return line_count_cache[rel_path]
        try:
            _norm, path = common.safe_rel_path(root, rel_path)
        except common.FlowMapError:
            line_count_cache[rel_path] = None
            return None
        if not path.is_file() or path.is_symlink():
            line_count_cache[rel_path] = None
            return None
        try:
            text = path.read_text(encoding="utf-8")
            count = len(text.splitlines())
            line_count_cache[rel_path] = count
            return count
        except (OSError, UnicodeDecodeError):
            line_count_cache[rel_path] = None
            return None

    for rel_path in sorted(files):
        entry = files[rel_path]
        if not isinstance(entry, dict):
            continue
        symbols = entry.get("symbols", [])
        if not isinstance(symbols, list):
            continue
        actual_lines = _actual_line_count(rel_path)
        for sym in symbols:
            if not isinstance(sym, dict):
                continue
            sym_name = str(sym.get("qualified_name") or sym.get("name") or sym.get("symbol_id") or "<symbol>")
            start_line = sym.get("start_line")
            end_line = sym.get("end_line")
            valid_ints = (
                isinstance(start_line, int) and not isinstance(start_line, bool)
                and isinstance(end_line, int) and not isinstance(end_line, bool)
            )
            if not valid_ints or start_line < 1 or end_line < 1 or start_line > end_line:
                _add_finding(
                    findings,
                    category="symbol",
                    severity="error",
                    artifact=common.SYMBOL_MAP_REL_PATH,
                    message=f"Symbol '{sym_name}' in '{rel_path}' has invalid line range",
                    evidence=f"start_line={start_line!r}, end_line={end_line!r}",
                    suggested_correction="Run sync_flowmap.py --apply --full to recompute symbol line ranges.",
                    auto_fix_eligible=True,
                )
            elif actual_lines is not None and end_line > actual_lines:
                # Empty files still get a synthetic module symbol at line 1..1 per Symbol Map v1 schema (minimum: 1).
                if actual_lines == 0 and sym.get("kind") == "module" and start_line == 1 and end_line == 1:
                    continue
                _add_finding(
                    findings,
                    category="symbol",
                    severity="error",
                    artifact=common.SYMBOL_MAP_REL_PATH,
                    message=f"Symbol '{sym_name}' in '{rel_path}' exceeds actual file length",
                    evidence=f"start_line={start_line}, end_line={end_line}, actual_lines={actual_lines}",
                    suggested_correction="Run sync_flowmap.py --apply to refresh stale symbol line ranges.",
                    auto_fix_eligible=True,
                )


def _check_dependency_graph(
    provided_graph: dict[str, Any] | None,
    root: Path,
    findings: list[dict[str, Any]],
) -> None:
    if provided_graph is not None:
        graph = provided_graph
    else:
        data, exists, err = _load_optional_json(root, common.DEPENDENCY_GRAPH_REL_PATH)
        if not exists:
            return
        if err is not None:
            _add_finding(
                findings,
                category="dependency",
                severity="error",
                artifact=common.DEPENDENCY_GRAPH_REL_PATH,
                message="DEPENDENCY_GRAPH.json is corrupt or unreadable",
                evidence=err,
                suggested_correction="Run sync_flowmap.py --apply --full to regenerate DEPENDENCY_GRAPH.json.",
                auto_fix_eligible=True,
            )
            return
        graph = data

    if not isinstance(graph, dict) or graph.get("schema_version") != common.SCHEMA_VERSION or isinstance(graph.get("schema_version"), bool):
        _add_finding(
            findings,
            category="dependency",
            severity="error",
            artifact=common.DEPENDENCY_GRAPH_REL_PATH,
            message="DEPENDENCY_GRAPH.json has incompatible schema_version",
            evidence=f"schema_version={graph.get('schema_version')!r}" if isinstance(graph, dict) else f"type={type(graph).__name__}",
            suggested_correction="Run sync_flowmap.py --apply --full to regenerate DEPENDENCY_GRAPH.json.",
            auto_fix_eligible=True,
        )
        return

    unresolved = graph.get("unresolved_dependencies", [])
    if isinstance(unresolved, list):
        for item in unresolved:
            if not isinstance(item, dict):
                continue
            src = str(item.get("source") or common.DEPENDENCY_GRAPH_REL_PATH)
            module = str(item.get("module") or item.get("raw") or "<unknown>")
            line = item.get("line")
            reason = str(item.get("reason") or "unresolved")
            loc = f"{src}:{line}" if isinstance(line, int) else src
            _add_finding(
                findings,
                category="dependency",
                severity="warning",
                artifact=src,
                message=f"Unresolved import dependency '{module}'",
                evidence=f"{loc} ({reason})",
                suggested_correction=f"Verify import '{module}' in '{src}' or mark external/optional dependencies clearly.",
                auto_fix_eligible=False,
                uncertainty="likely",
            )

    cycles = graph.get("cycles", [])
    if isinstance(cycles, list):
        for cyc in cycles:
            if not isinstance(cyc, list) or not cyc:
                continue
            chain = " -> ".join(str(n) for n in [*cyc, cyc[0]])
            _add_finding(
                findings,
                category="dependency",
                severity="informational",
                artifact=common.DEPENDENCY_GRAPH_REL_PATH,
                message="Circular import dependency detected",
                evidence=chain,
                suggested_correction="Consider breaking the import cycle if it complicates testing or module boundaries.",
                auto_fix_eligible=False,
                uncertainty="confirmed",
            )


def detect_drift(
    root: Path,
    *,
    snapshot: dict[str, Any] | None = None,
    symbol_map: dict[str, Any] | None = None,
    dependency_graph: dict[str, Any] | None = None,
    limits: FlowMapLimits = DEFAULT_LIMITS,
) -> dict[str, Any]:
    """Detect drift across human-authored maps and generated FlowMap artifacts (strictly read-only)."""
    root_resolved = Path(root).resolve()
    if not root_resolved.exists() or not root_resolved.is_dir():
        raise common.FlowMapError(f"repository root does not exist or is not a directory: {root}")

    scan = file_fingerprint.scan_repository(root_resolved, limits=limits)
    fingerprints = scan["fingerprints"]
    curr_snapshot_id = file_fingerprint.compute_source_snapshot_id(fingerprints)
    git_info = change_detector.inspect_git(root_resolved, limits=limits)

    findings: list[dict[str, Any]] = []

    # 1. Human-authored artifacts (always auto_fix_eligible=False).
    _check_file_map(root_resolved, fingerprints, findings)
    _check_state_json(root_resolved, git_info, findings)
    _check_index_and_arch(root_resolved, findings)

    # 2. Generated snapshot and artifacts.
    baseline_missing, _valid_snap = _check_snapshot(root_resolved, curr_snapshot_id, snapshot, findings)
    _check_symbol_map(root_resolved, symbol_map, findings)
    _check_dependency_graph(dependency_graph, root_resolved, findings)

    findings.sort(
        key=lambda f: (
            _SEVERITY_RANK.get(f["severity"], 99),
            f["category"],
            f["artifact"],
            f["message"],
            f["drift_id"],
        )
    )

    by_severity = {sev: 0 for sev in _SEVERITIES}
    by_category = {cat: 0 for cat in _CATEGORIES}
    for f in findings:
        if f["severity"] in by_severity:
            by_severity[f["severity"]] += 1
        if f["category"] in by_category:
            by_category[f["category"]] += 1

    if baseline_missing:
        status = "missing-baseline"
    elif findings:
        status = "drift-detected"
    else:
        status = "clean"

    return {
        "status": status,
        "summary": {
            "total": len(findings),
            "by_severity": by_severity,
            "by_category": by_category,
        },
        "findings": findings,
        "human_artifacts_preserved": True,
        "limitations": list(_BASE_LIMITATIONS),
    }


def _format_text(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        f"status: {report['status']}",
        f"findings: {summary['total']} "
        f"(error={summary['by_severity']['error']}, "
        f"warning={summary['by_severity']['warning']}, "
        f"informational={summary['by_severity']['informational']})",
        f"human_artifacts_preserved: {report['human_artifacts_preserved']}",
    ]
    for f in report["findings"]:
        fix_tag = "auto-fix" if f["auto_fix_eligible"] else "manual"
        lines.append(f"- [{f['severity']}/{f['category']}/{fix_tag}] {f['artifact']}: {f['message']}")
        lines.append(f"  evidence: {f['evidence']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detect drift across Agentix FlowMap artifacts (read-only)")
    parser.add_argument("--root", default=".", help="Repository root directory")
    parser.add_argument("--format", dest="fmt", choices=("json", "text"), default="json", help="Output format")
    args = parser.parse_args(argv)

    try:
        report = detect_drift(Path(args.root))
    except common.FlowMapError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    if args.fmt == "json":
        sys.stdout.write(common.dumps_deterministic(report))
    else:
        sys.stdout.write(_format_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
