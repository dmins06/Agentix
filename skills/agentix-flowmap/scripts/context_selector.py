"""Deterministic, budget-bounded, provenance-tracked context selector for FlowMap."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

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


VALID_LOADING_LEVELS = ("overview", "metadata", "signatures", "dependencies", "ranges", "full")
_LEVEL_RANK = {name: idx for idx, name in enumerate(VALID_LOADING_LEVELS)}
_TOKEN_ESTIMATOR_LABEL = "ceil(UTF-8 bytes / 4); approximate"
_MIN_KNOWLEDGE_BUDGET = 512
_KNOWLEDGE_TIMEOUT_S = 10
_SEARCH_SCRIPT_REL = "skills/agentix-knowledge/scripts/search.py"
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "with",
})


def _tokenize(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _WORD_RE.findall(text)
        if len(tok) >= 2 and tok.lower() not in _STOP_WORDS
    }


def _utf8_bytes(text: str) -> int:
    return len(text.encode("utf-8"))


def _make_item_id(priority: int, source_path: str, symbol_or_section: str) -> str:
    digest = common.sha256_text(f"{priority}|{source_path}|{symbol_or_section}")[:10]
    return f"p{priority}-{digest}"


def _read_safe_text(root: Path, rel_path: str, *, max_bytes: int | None = None) -> tuple[str | None, str | None]:
    """Read a repository text file safely; return (redacted_text, skip_reason)."""
    try:
        norm, target = common.safe_rel_path(root, rel_path)
    except common.FlowMapError as exc:
        return None, f"unsafe-path:{exc}"
    if common.is_secret_filename(norm):
        return None, "secret-filename-excluded"
    if not target.exists() or not target.is_file():
        return None, "file-not-found"
    limit = max_bytes if max_bytes is not None else common.DEFAULT_LIMITS.max_file_bytes
    try:
        size = target.stat().st_size
        if size > limit:
            return None, f"exceeds-max-file-bytes:{size}"
        raw = target.read_bytes()
    except OSError as exc:
        return None, f"read-error:{type(exc).__name__}"
    if common.is_binary_bytes(raw):
        return None, "binary-file-excluded"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None, "non-utf8-excluded"
    return common.redact_secrets(text), None


def _slice_lines(text: str, start_line: int, end_line: int) -> tuple[str, list[int]]:
    lines = text.splitlines()
    if not lines:
        return "", [1, 1]
    start = max(1, start_line)
    end = min(len(lines), max(start, end_line))
    numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1)]
    return "\n".join(numbered), [start, end]


def _load_optional_json(root: Path, rel_path: str) -> dict[str, Any] | None:
    try:
        _norm, target = common.safe_rel_path(root, rel_path)
        if target.exists() and target.is_file():
            data = common.read_json_strict(target)
            if isinstance(data, dict):
                return data
    except common.FlowMapError:
        return None
    return None


def _extract_neighbors(
    dependency_graph: dict[str, Any] | None,
    seed_paths: set[str],
) -> list[tuple[str, str]]:
    """Extract sorted direct dependency neighbors (neighbor_path, direction) from graph dict."""
    if not isinstance(dependency_graph, dict) or not seed_paths:
        return []

    node_to_path: dict[str, str] = {}
    nodes = dependency_graph.get("nodes")
    if isinstance(nodes, dict):
        for nid, meta in nodes.items():
            if isinstance(meta, dict) and isinstance(meta.get("path"), str):
                node_to_path[str(nid)] = meta["path"]
            elif isinstance(meta, dict) and isinstance(meta.get("file"), str):
                node_to_path[str(nid)] = meta["file"]
            else:
                node_to_path[str(nid)] = str(nid)
    elif isinstance(nodes, list):
        for meta in nodes:
            if isinstance(meta, dict):
                nid = meta.get("id")
                path = meta.get("path") or meta.get("file") or nid
                if nid is not None and isinstance(path, str):
                    node_to_path[str(nid)] = path

    def _resolve(val: Any) -> str | None:
        if not isinstance(val, str) or not val:
            return None
        mapped = node_to_path.get(val, val)
        # Ignore external/stdlib pseudo-nodes that don't resemble repo paths
        if ":" in mapped and not mapped.startswith(("file:", "mod:")):
            return None
        return mapped

    found: dict[str, set[str]] = {}
    edges = dependency_graph.get("edges")
    if isinstance(edges, list):
        for edge in edges:
            if not isinstance(edge, dict):
                continue
            src = _resolve(edge.get("from") or edge.get("source") or edge.get("src"))
            dst = _resolve(edge.get("to") or edge.get("target") or edge.get("dst"))
            if not src or not dst:
                continue
            if src in seed_paths and dst not in seed_paths:
                found.setdefault(dst, set()).add(f"dependency-of:{src}")
            if dst in seed_paths and src not in seed_paths:
                found.setdefault(src, set()).add(f"dependent-of:{dst}")

    # Fallback adjacency maps if edges list did not yield neighbors
    if not found:
        for key, label in (("direct_dependencies", "dependency-of"), ("reverse_dependencies", "dependent-of")):
            adj = dependency_graph.get(key)
            if not isinstance(adj, dict):
                continue
            for seed in sorted(seed_paths):
                neighbors = adj.get(seed)
                if isinstance(neighbors, list):
                    for n in neighbors:
                        if isinstance(n, str) and n not in seed_paths:
                            found.setdefault(n, set()).add(f"{label}:{seed}")

    return [
        (path, "; ".join(sorted(reasons)))
        for path, reasons in sorted(found.items())
    ]


def _render_file_entry(
    root: Path,
    rel_path: str,
    sym_files: dict[str, Any],
    loading_level: str,
    limitations: list[str],
) -> tuple[str | None, list[int] | None, str]:
    """Render a file according to progressive loading level.

    Returns (content, line_range, section_label).
    """
    entry = sym_files.get(rel_path) if isinstance(sym_files, dict) else None
    symbols = entry.get("symbols", []) if isinstance(entry, dict) and isinstance(entry.get("symbols"), list) else []
    imports = entry.get("imports", []) if isinstance(entry, dict) and isinstance(entry.get("imports"), list) else []

    if loading_level == "overview":
        return f"file: {rel_path} (symbols={len(symbols)})", None, "overview"

    if loading_level == "metadata":
        lang = common.classify_language(rel_path)
        names = [f"{s.get('kind', 'sym')}:{s.get('name', '?')}" for s in symbols[:30] if isinstance(s, dict)]
        body = f"file: {rel_path}\nlanguage: {lang}\nsymbols ({len(symbols)}): {', '.join(names) or 'none'}"
        return body, None, "metadata"

    if loading_level in {"signatures", "dependencies", "ranges"}:
        lines = [f"file: {rel_path}"]
        if symbols:
            lines.append("symbols:")
            for s in sorted(
                (sym for sym in symbols if isinstance(sym, dict)),
                key=lambda x: (int(x.get("start_line") or 0), str(x.get("name", ""))),
            )[:40]:
                sig = common.redact_secrets(str(s.get("signature") or s.get("name") or ""))
                start = s.get("start_line")
                end = s.get("end_line")
                span = f"L{start}-{end}" if start and end else "L?"
                lines.append(f"  - [{s.get('kind', 'symbol')}] {s.get('qualified_name') or s.get('name')} ({span}): {sig}")
        elif loading_level == "ranges":
            text, err = _read_safe_text(root, rel_path)
            if text is None:
                limitations.append(f"file-skipped ({rel_path}): {err}")
                return None, None, "ranges"
            snippet, lrange = _slice_lines(text, 1, min(len(text.splitlines()), 80))
            return f"file: {rel_path}\n{snippet}", lrange, "ranges"
        else:
            text, err = _read_safe_text(root, rel_path)
            if text is None:
                limitations.append(f"file-skipped ({rel_path}): {err}")
                return f"file: {rel_path} (unavailable: {err})", None, loading_level
            first_lines = text.splitlines()[:10]
            lines.append("preview:")
            lines.extend(f"  {ln}" for ln in first_lines)

        if loading_level == "dependencies" and imports:
            imp_names: list[str] = []
            for imp in imports[:25]:
                if isinstance(imp, str):
                    imp_names.append(imp)
                elif isinstance(imp, dict):
                    val = imp.get("module") or imp.get("target") or imp.get("name") or imp.get("path")
                    if isinstance(val, str):
                        imp_names.append(val)
            if imp_names:
                lines.append(f"imports: {', '.join(sorted(set(imp_names)))}")
        return "\n".join(lines), None, loading_level

    # loading_level == "full"
    text, err = _read_safe_text(root, rel_path)
    if text is None:
        limitations.append(f"file-skipped ({rel_path}): {err}")
        return None, None, "full"
    total_lines = len(text.splitlines()) or 1
    numbered, lrange = _slice_lines(text, 1, total_lines)
    return f"file: {rel_path}\n{numbered}", lrange, "full"


def _run_knowledge_query(
    root: Path,
    query: str,
    budget_bytes: int,
    limitations: list[str],
) -> tuple[str | None, str | None]:
    """Optionally call agentix-knowledge search.py strictly read-only."""
    try:
        _norm, search_py = common.safe_rel_path(root, _SEARCH_SCRIPT_REL)
    except common.FlowMapError as exc:
        limitations.append(f"knowledge-search-path-rejected: {exc}")
        return None, None
    if not search_py.exists() or not search_py.is_file():
        limitations.append("knowledge-search-unavailable")
        return None, None
    if budget_bytes < _MIN_KNOWLEDGE_BUDGET:
        return None, "remaining-budget-below-knowledge-minimum"

    cmd = [
        sys.executable,
        str(search_py),
        query,
        "--format",
        "json",
        "--top-k",
        "2",
        "--budget",
        str(budget_bytes),
    ]
    try:
        proc = subprocess.run(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            timeout=_KNOWLEDGE_TIMEOUT_S,
            cwd=str(root),
            check=False,
        )
    except subprocess.TimeoutExpired:
        limitations.append("knowledge-search-timeout")
        return None, "timeout"
    except OSError as exc:
        limitations.append(f"knowledge-search-exec-error: {type(exc).__name__}")
        return None, "exec-error"

    if proc.returncode != 0:
        limitations.append(f"knowledge-search-exit-{proc.returncode}")
        return None, "nonzero-exit"

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        limitations.append("knowledge-search-invalid-json")
        return None, "invalid-json"

    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list) or not results:
        return None, None

    lines = [f"knowledge_query: {common.redact_secrets(query)}"]
    for row in results[:2]:
        if not isinstance(row, dict):
            continue
        title = common.redact_secrets(str(row.get("title", row.get("id", "entry"))))
        path = str(row.get("path", ""))
        summary = common.redact_secrets(str(row.get("summary", ""))).strip()
        lines.append(f"- {title} ({path}): {summary}")
    return "\n".join(lines), None


def select_context(
    root: Path,
    *,
    task: str,
    explicit_files: list[str] | None = None,
    explicit_symbols: list[str] | None = None,
    changed_files: list[str] | None = None,
    symbol_map: dict[str, Any] | None = None,
    dependency_graph: dict[str, Any] | None = None,
    impact: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
    freshness: dict[str, Any] | None = None,
    knowledge_query: str | None = None,
    constraints: list[str] | None = None,
    budget_bytes: int = 8192,
    reserve_output_bytes: int = 0,
    require_fresh: bool = False,
    loading_level: str = "signatures",
) -> dict[str, Any]:
    """Select deterministic, deduplicated, provenance-tracked context within byte budget."""
    if not isinstance(task, str) or not task.strip():
        raise common.FlowMapError("task must be a nonempty string")
    if loading_level not in _LEVEL_RANK:
        raise common.FlowMapError(
            f"invalid loading_level {loading_level!r}; expected one of {list(VALID_LOADING_LEVELS)}"
        )
    if not isinstance(budget_bytes, int) or isinstance(budget_bytes, bool) or budget_bytes < 0:
        raise common.FlowMapError("budget_bytes must be a non-negative integer")
    if not isinstance(reserve_output_bytes, int) or isinstance(reserve_output_bytes, bool) or reserve_output_bytes < 0:
        raise common.FlowMapError("reserve_output_bytes must be a non-negative integer")

    root_resolved = Path(root).resolve()
    limitations: list[str] = []
    effective_budget = budget_bytes - reserve_output_bytes

    fresh_obj = freshness if freshness is not None else freshness_mod.check_freshness(root_resolved)
    freshness_status = str(fresh_obj.get("freshness_status", "unknown"))
    snapshot_id = fresh_obj.get("current_snapshot_id") or fresh_obj.get("recorded_snapshot_id")
    if not isinstance(snapshot_id, str) or not snapshot_id:
        snapshot_id = None

    # Refuse non-fresh context when caller enforces freshness.
    if require_fresh and freshness_status != "fresh":
        return {
            "budget_bytes": budget_bytes,
            "effective_budget_bytes": effective_budget,
            "estimated_tokens": 0,
            "freshness_status": freshness_status,
            "items": [],
            "limitations": sorted(set(limitations)),
            "loading_level": loading_level,
            "omitted_items": [],
            "omitted_sections": ["source-context"],
            "reason": (
                f"refusing stale context because require_fresh=True and freshness_status='{freshness_status}'"
            ),
            "recommended_next_action": str(
                fresh_obj.get("recommended_next_action")
                or "run FlowMap sync to refresh snapshot before requesting fresh context"
            ),
            "recorded_snapshot_id": fresh_obj.get("recorded_snapshot_id"),
            "required_retained": False,
            "reserve_output_bytes": reserve_output_bytes,
            "snapshot_id": snapshot_id,
            "status": "stale-context-rejected",
            "task": common.redact_secrets(task.strip()),
            "token_estimator": _TOKEN_ESTIMATOR_LABEL,
            "used_bytes": 0,
        }

    # Optional read-only loading of generated maps & project state.
    sym_map = symbol_map if symbol_map is not None else _load_optional_json(root_resolved, common.SYMBOL_MAP_REL_PATH)
    dep_graph = (
        dependency_graph
        if dependency_graph is not None
        else _load_optional_json(root_resolved, common.DEPENDENCY_GRAPH_REL_PATH)
    )
    state_obj = (
        state
        if state is not None
        else state_mod.load_project_state(root_resolved, freshness=fresh_obj)
    )
    sym_files = sym_map.get("files", {}) if isinstance(sym_map, dict) and isinstance(sym_map.get("files"), dict) else {}

    # Candidate collector with deterministic deduplication by (source_path, symbol_or_section).
    candidates: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    def add_candidate(
        *,
        priority: int,
        category: str,
        source_path: str,
        symbol_or_section: str,
        content: str,
        selection_reason: str,
        line_range: list[int] | None = None,
        mandatory: bool = False,
    ) -> None:
        key = (source_path, symbol_or_section)
        if key in seen_keys:
            return
        redacted = common.redact_secrets(content).strip()
        if not redacted:
            return
        seen_keys.add(key)
        raw_len = _utf8_bytes(redacted)
        candidates.append({
            "bytes": raw_len,
            "category": category,
            "content": redacted,
            "freshness_status": freshness_status,
            "id": _make_item_id(priority, source_path, symbol_or_section),
            "line_range": line_range,
            "mandatory": mandatory,
            "priority": priority,
            "selection_reason": selection_reason,
            "snapshot_id": snapshot_id,
            "source_path": source_path,
            "symbol_or_section": symbol_or_section,
        })

    # Priority 1: Mandatory task constraints (NEVER silently dropped!)
    all_constraints: list[str] = []
    for src_list in (constraints or [], state_obj.get("constraints", [])):
        for c in src_list:
            if isinstance(c, str) and c.strip():
                red_c = common.redact_secrets(c.strip())
                if red_c not in all_constraints:
                    all_constraints.append(red_c)
    for idx, constraint_text in enumerate(sorted(all_constraints), start=1):
        add_candidate(
            priority=1,
            category="mandatory-constraints",
            source_path="task:constraints",
            symbol_or_section=f"constraint-{idx}",
            content=f"CONSTRAINT: {constraint_text}",
            selection_reason="mandatory task constraint",
            mandatory=True,
        )

    # Priority 2: Current task state & freshness summary
    ev = state_obj.get("test_evidence", {}) if isinstance(state_obj.get("test_evidence"), dict) else {}
    state_lines = [
        f"task: {task.strip()}",
        f"freshness: {freshness_status}",
    ]
    if loading_level != "overview":
        state_lines.extend([
            f"project: {state_obj.get('project', 'unknown')}",
            f"phase: {state_obj.get('phase', 'unknown')}",
            f"snapshot: {snapshot_id or 'none'}",
            (
                f"tasks: active={len(state_obj.get('active_tasks', []))} "
                f"completed={len(state_obj.get('completed_tasks', []))} "
                f"pending={len(state_obj.get('pending_tasks', []))} "
                f"blocked={len(state_obj.get('blocked_tasks', []))}"
            ),
            f"test_evidence: status={ev.get('status', 'unknown')} stale={ev.get('stale', True)}",
        ])
        if state_obj.get("task_evidence_warnings"):
            state_lines.append(
                f"warnings: {len(state_obj['task_evidence_warnings'])} completed task(s) missing validation_evidence"
            )
    add_candidate(
        priority=2,
        category="task-state",
        source_path=".agentix/STATE.json",
        symbol_or_section="state-summary",
        content="\n".join(state_lines),
        selection_reason="current project state and freshness summary",
    )

    # Priority 3: Relevant project maps (compact summaries; skipped in overview to stay concise)
    if loading_level != "overview":
        for map_rel, label in (
            (".agentix/INDEX.md", "index-summary"),
            (".agentix/HANDOFF.md", "handoff-summary"),
        ):
            text, err = _read_safe_text(root_resolved, map_rel)
            if text is not None:
                snippet_lines = [ln for ln in text.splitlines() if ln.strip()][:8]
                if snippet_lines:
                    add_candidate(
                        priority=3,
                        category="project-maps",
                        source_path=map_rel,
                        symbol_or_section=label,
                        content="\n".join(snippet_lines),
                        selection_reason="curated project orientation map",
                        line_range=[1, min(len(text.splitlines()), 8)],
                    )
            elif err and err != "file-not-found":
                limitations.append(f"map-skipped ({map_rel}): {err}")

    # Normalize explicit & changed file lists
    seed_files: set[str] = set()
    norm_explicit_files: list[str] = []
    for raw in explicit_files or []:
        if not isinstance(raw, str) or not raw.strip():
            continue
        try:
            norm, _ = common.safe_rel_path(root_resolved, raw)
            if common.is_secret_filename(norm):
                limitations.append(f"explicit-file-excluded-secret ({norm})")
                continue
            if norm not in norm_explicit_files:
                norm_explicit_files.append(norm)
            seed_files.add(norm)
        except common.FlowMapError as exc:
            limitations.append(f"explicit-file-rejected ({raw}): {exc}")

    # Priority 4: Explicitly requested symbols & files
    explicit_sym_list = sorted({s.strip() for s in (explicit_symbols or []) if isinstance(s, str) and s.strip()})
    if explicit_sym_list:
        for sym_query in explicit_sym_list:
            matched_records: list[tuple[str, dict[str, Any]]] = []
            for rel_path in sorted(sym_files):
                fentry = sym_files[rel_path]
                if not isinstance(fentry, dict):
                    continue
                for sym in fentry.get("symbols", []):
                    if not isinstance(sym, dict):
                        continue
                    name = str(sym.get("name", ""))
                    qname = str(sym.get("qualified_name", ""))
                    sid = str(sym.get("symbol_id", ""))
                    if sym_query in {name, qname, sid} or qname.endswith(f".{sym_query}"):
                        matched_records.append((rel_path, sym))
            for rel_path, sym in sorted(
                matched_records,
                key=lambda pair: (pair[0], int(pair[1].get("start_line") or 0), str(pair[1].get("qualified_name", ""))),
            ):
                seed_files.add(rel_path)
                qname = str(sym.get("qualified_name") or sym.get("name") or sym_query)
                start_line = int(sym.get("start_line") or 1)
                end_line = int(sym.get("end_line") or start_line)
                if _LEVEL_RANK[loading_level] >= _LEVEL_RANK["ranges"]:
                    text, err = _read_safe_text(root_resolved, rel_path)
                    if text is not None:
                        snippet, lrange = _slice_lines(text, start_line, end_line)
                        body = f"symbol: {qname} ({rel_path}:{lrange[0]}-{lrange[1]})\n{snippet}"
                    else:
                        limitations.append(f"symbol-file-skipped ({rel_path}): {err}")
                        body = f"symbol: {qname} ({rel_path}:L{start_line}-{end_line}) signature: {sym.get('signature', '')}"
                        lrange = [start_line, end_line]
                elif loading_level == "overview":
                    body = f"symbol: {qname} ({rel_path})"
                    lrange = [start_line, end_line]
                else:
                    body = f"symbol: [{sym.get('kind', 'symbol')}] {qname} ({rel_path}:L{start_line}-{end_line}) {sym.get('signature', '')}"
                    lrange = [start_line, end_line]
                add_candidate(
                    priority=4,
                    category="explicit-symbols",
                    source_path=rel_path,
                    symbol_or_section=qname,
                    content=body,
                    selection_reason=f"explicit symbol match: {sym_query}",
                    line_range=lrange,
                )

    for rel_path in sorted(norm_explicit_files):
        content, lrange, section = _render_file_entry(root_resolved, rel_path, sym_files, loading_level, limitations)
        if content:
            add_candidate(
                priority=4,
                category="explicit-files",
                source_path=rel_path,
                symbol_or_section=section,
                content=content,
                selection_reason="explicitly requested file",
                line_range=lrange,
            )

    # Task-token matched files from symbol_map (when explicit files/symbols are sparse)
    task_tokens = _tokenize(task)
    if task_tokens and sym_files:
        scored_paths: list[tuple[int, str]] = []
        for rel_path in sorted(sym_files):
            if common.is_secret_filename(rel_path) or rel_path in seed_files:
                continue
            path_tokens = _tokenize(rel_path)
            sym_tokens: set[str] = set()
            fentry = sym_files[rel_path]
            if isinstance(fentry, dict):
                for s in fentry.get("symbols", []):
                    if isinstance(s, dict):
                        sym_tokens.update(_tokenize(str(s.get("name", ""))))
            score = 2 * len(task_tokens & path_tokens) + len(task_tokens & sym_tokens)
            if score > 0:
                scored_paths.append((-score, rel_path))
        for neg_score, rel_path in sorted(scored_paths)[:5]:
            seed_files.add(rel_path)
            content, lrange, section = _render_file_entry(root_resolved, rel_path, sym_files, loading_level, limitations)
            if content:
                add_candidate(
                    priority=4,
                    category="task-matched-files",
                    source_path=rel_path,
                    symbol_or_section=section,
                    content=content,
                    selection_reason=f"lexical match to task tokens (score={-neg_score})",
                    line_range=lrange,
                )

    # Priority 5: Directly affected changed files / impact items
    affected_paths: set[str] = set()
    for p in (changed_files or []):
        if isinstance(p, str) and p.strip():
            affected_paths.add(p)
    for p in state_obj.get("changed_files", []):
        if isinstance(p, str) and p.strip():
            affected_paths.add(p)
    if isinstance(impact, dict):
        for key in ("impacted_files", "changed_files", "affected_files"):
            vals = impact.get(key)
            if isinstance(vals, list):
                for item in vals:
                    if isinstance(item, str) and item.strip():
                        affected_paths.add(item)
                    elif isinstance(item, dict) and isinstance(item.get("path"), str):
                        affected_paths.add(item["path"])

    for raw in sorted(affected_paths):
        try:
            norm, _ = common.safe_rel_path(root_resolved, raw)
        except common.FlowMapError as exc:
            limitations.append(f"changed-file-rejected ({raw}): {exc}")
            continue
        if common.is_secret_filename(norm):
            limitations.append(f"changed-file-excluded-secret ({norm})")
            continue
        seed_files.add(norm)
        content, lrange, section = _render_file_entry(root_resolved, norm, sym_files, loading_level, limitations)
        if content:
            add_candidate(
                priority=5,
                category="changed-or-impacted",
                source_path=norm,
                symbol_or_section=section,
                content=content,
                selection_reason="changed or impacted file",
                line_range=lrange,
            )

    # Priority 6: Direct dependency neighbors (included at signatures? metadata/overview stay concise)
    if _LEVEL_RANK[loading_level] >= _LEVEL_RANK["signatures"]:
        neighbors = _extract_neighbors(dep_graph, seed_files)
        for neighbor_path, reason in neighbors[:20]:
            try:
                norm, _ = common.safe_rel_path(root_resolved, neighbor_path)
            except common.FlowMapError:
                continue
            if common.is_secret_filename(norm):
                continue
            if loading_level == "signatures":
                n_content = f"dependency neighbor: {norm} ({reason})"
                n_range = None
                n_section = "dependency-neighbor"
            else:
                n_content, n_range, n_section = _render_file_entry(
                    root_resolved, norm, sym_files, loading_level if loading_level != "full" else "signatures", limitations
                )
                if n_content:
                    n_content = f"dependency neighbor ({reason}):\n{n_content}"
            if n_content:
                add_candidate(
                    priority=6,
                    category="dependency-neighbors",
                    source_path=norm,
                    symbol_or_section=n_section,
                    content=n_content,
                    selection_reason=reason,
                    line_range=n_range,
                )

    # Priority 7: Candidate tests
    candidate_tests: set[str] = set()
    if isinstance(impact, dict) and isinstance(impact.get("candidate_tests"), list):
        for t in impact["candidate_tests"]:
            if isinstance(t, str) and t.strip():
                candidate_tests.add(t)
            elif isinstance(t, dict) and isinstance(t.get("path"), str):
                candidate_tests.add(t["path"])
    for raw in sorted(candidate_tests):
        try:
            norm, _ = common.safe_rel_path(root_resolved, raw)
        except common.FlowMapError:
            continue
        add_candidate(
            priority=7,
            category="candidate-tests",
            source_path=norm,
            symbol_or_section="candidate-test",
            content=f"candidate test: {norm}",
            selection_reason="impact candidate test",
        )

    # Priority 8: Relevant decisions
    if loading_level != "overview":
        decisions = state_obj.get("decisions_summary", [])
        if isinstance(decisions, list) and decisions:
            scored_dec: list[tuple[int, str]] = []
            for d in decisions:
                if not isinstance(d, str) or not d.strip():
                    continue
                overlap = len(task_tokens & _tokenize(d))
                scored_dec.append((-overlap, d.strip()))
            chosen = [title for _, title in sorted(scored_dec)[:5]]
            if chosen:
                add_candidate(
                    priority=8,
                    category="decisions",
                    source_path=".agentix/DECISIONS.md",
                    symbol_or_section="decisions-summary",
                    content="relevant decisions:\n" + "\n".join(f"- {t}" for t in chosen),
                    selection_reason="project architectural decisions",
                )

    # Sort deterministically by (priority, source_path, symbol_or_section)
    candidates.sort(key=lambda c: (c["priority"], c["source_path"], c["symbol_or_section"]))

    # Strict budget enforcement — NEVER silently drop mandatory items!
    mandatory_items = [c for c in candidates if c["mandatory"]]
    optional_items = [c for c in candidates if not c["mandatory"]]
    mandatory_bytes = sum(c["bytes"] for c in mandatory_items)

    if effective_budget < 0 or mandatory_bytes > effective_budget:
        required_needed = mandatory_bytes + reserve_output_bytes
        omitted_mandatory = [
            {
                "bytes": c["bytes"],
                "category": c["category"],
                "id": c["id"],
                "priority": c["priority"],
                "reason": "mandatory-constraints-exceed-budget",
                "source_path": c["source_path"],
                "symbol_or_section": c["symbol_or_section"],
            }
            for c in mandatory_items
        ]
        return {
            "budget_bytes": budget_bytes,
            "effective_budget_bytes": effective_budget,
            "estimated_tokens": 0,
            "freshness_status": freshness_status,
            "items": [],
            "limitations": sorted(set(limitations)),
            "loading_level": loading_level,
            "omitted_items": omitted_mandatory,
            "omitted_sections": sorted({c["category"] for c in mandatory_items}) or ["budget"],
            "reason": (
                f"mandatory constraints require {mandatory_bytes} bytes, "
                f"exceeding effective budget {effective_budget} bytes"
            ),
            "recommended_next_action": f"increase budget_bytes to at least {required_needed}",
            "required_retained": False,
            "reserve_output_bytes": reserve_output_bytes,
            "snapshot_id": snapshot_id,
            "status": "insufficient-budget",
            "task": common.redact_secrets(task.strip()),
            "token_estimator": _TOKEN_ESTIMATOR_LABEL,
            "used_bytes": 0,
        }

    selected: list[dict[str, Any]] = []
    omitted_items: list[dict[str, Any]] = []
    omitted_sections: set[str] = set()
    used_bytes = 0

    for item in mandatory_items:
        selected.append({k: v for k, v in item.items() if k != "mandatory"})
        used_bytes += item["bytes"]

    for item in optional_items:
        if used_bytes + item["bytes"] <= effective_budget:
            selected.append({k: v for k, v in item.items() if k != "mandatory"})
            used_bytes += item["bytes"]
        else:
            omitted_items.append({
                "bytes": item["bytes"],
                "category": item["category"],
                "id": item["id"],
                "priority": item["priority"],
                "reason": "budget-exceeded",
                "source_path": item["source_path"],
                "symbol_or_section": item["symbol_or_section"],
            })
            omitted_sections.add(item["category"])

    # Priority 9: Optional read-only agentix-knowledge retrieval (only when requested)
    if isinstance(knowledge_query, str) and knowledge_query.strip():
        remaining = effective_budget - used_bytes
        k_content, k_skip = _run_knowledge_query(
            root_resolved,
            knowledge_query.strip(),
            remaining,
            limitations,
        )
        if k_content:
            k_bytes = _utf8_bytes(k_content)
            k_id = _make_item_id(9, "agentix-knowledge", knowledge_query.strip())
            if used_bytes + k_bytes <= effective_budget:
                selected.append({
                    "bytes": k_bytes,
                    "category": "knowledge",
                    "content": k_content,
                    "freshness_status": "catalog-snapshot",
                    "id": k_id,
                    "line_range": None,
                    "priority": 9,
                    "selection_reason": "optional read-only agentix-knowledge retrieval",
                    "snapshot_id": snapshot_id,
                    "source_path": "agentix-knowledge/catalog.json",
                    "symbol_or_section": knowledge_query.strip()[:80],
                })
                used_bytes += k_bytes
            else:
                omitted_items.append({
                    "bytes": k_bytes,
                    "category": "knowledge",
                    "id": k_id,
                    "priority": 9,
                    "reason": "budget-exceeded",
                    "source_path": "agentix-knowledge/catalog.json",
                    "symbol_or_section": knowledge_query.strip()[:80],
                })
                omitted_sections.add("knowledge")
        elif k_skip:
            omitted_items.append({
                "bytes": 0,
                "category": "knowledge",
                "id": _make_item_id(9, "agentix-knowledge", knowledge_query.strip()),
                "priority": 9,
                "reason": k_skip,
                "source_path": "agentix-knowledge/catalog.json",
                "symbol_or_section": knowledge_query.strip()[:80],
            })
            omitted_sections.add("knowledge")

    return {
        "budget_bytes": budget_bytes,
        "effective_budget_bytes": effective_budget,
        "estimated_tokens": common.approx_tokens(used_bytes),
        "freshness_status": freshness_status,
        "items": selected,
        "limitations": sorted(set(limitations)),
        "loading_level": loading_level,
        "omitted_items": omitted_items,
        "omitted_sections": sorted(omitted_sections),
        "recommended_next_action": "proceed with selected context items" if not omitted_sections else "expand budget_bytes or narrow loading_level if omitted sections are needed",
        "required_retained": True,
        "reserve_output_bytes": reserve_output_bytes,
        "snapshot_id": snapshot_id,
        "status": "ok",
        "task": common.redact_secrets(task.strip()),
        "token_estimator": _TOKEN_ESTIMATOR_LABEL,
        "used_bytes": used_bytes,
    }


def _format_text(result: dict[str, Any]) -> str:
    lines = [
        f"Status: {result['status']}",
        f"Task: {result['task']}",
        f"Freshness: {result['freshness_status']}",
        f"Loading level: {result['loading_level']}",
        (
            f"Budget: {result['used_bytes']}/{result['effective_budget_bytes']} bytes "
            f"(total={result['budget_bytes']}, reserve={result['reserve_output_bytes']})"
        ),
        f"Estimated tokens: {result['estimated_tokens']} ({result['token_estimator']})",
        f"Required retained: {result['required_retained']}",
        f"Selected items: {len(result['items'])}; omitted items: {len(result['omitted_items'])}",
    ]
    if result.get("reason"):
        lines.append(f"Reason: {result['reason']}")
    for item in result["items"]:
        lines.extend([
            "",
            f"[P{item['priority']}] {item['category']} | {item['source_path']} :: {item['symbol_or_section']} ({item['bytes']} B)",
            item["content"],
        ])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic, budget-bounded FlowMap context selector.",
    )
    parser.add_argument("--root", default=".", help="Target repository root directory.")
    parser.add_argument("--task", required=True, help="Task description for context selection.")
    parser.add_argument("--file", action="append", default=[], dest="files", help="Explicit repo-relative file.")
    parser.add_argument("--symbol", action="append", default=[], dest="symbols", help="Explicit symbol name or ID.")
    parser.add_argument("--changed-file", action="append", default=[], dest="changed_files", help="Changed repo-relative file.")
    parser.add_argument("--constraint", action="append", default=[], dest="constraints", help="Mandatory task constraint.")
    parser.add_argument("--budget", type=int, default=8192, help="Total UTF-8 byte budget (default: 8192).")
    parser.add_argument("--reserve-output", type=int, default=0, help="Bytes reserved for output (default: 0).")
    parser.add_argument("--knowledge", default=None, help="Optional read-only agentix-knowledge query.")
    parser.add_argument("--level", choices=VALID_LOADING_LEVELS, default="signatures", help="Progressive loading level.")
    parser.add_argument("--require-fresh", action="store_true", help="Reject stale/incompatible map context.")
    parser.add_argument("--format", choices=("json", "text"), default="json", dest="output_format")
    args = parser.parse_args(argv)

    try:
        result = select_context(
            Path(args.root),
            task=args.task,
            explicit_files=args.files,
            explicit_symbols=args.symbols,
            changed_files=args.changed_files,
            constraints=args.constraints,
            budget_bytes=args.budget,
            reserve_output_bytes=args.reserve_output,
            knowledge_query=args.knowledge,
            loading_level=args.level,
            require_fresh=bool(args.require_fresh),
        )
    except Exception as exc:  # pragma: no cover - defensive CLI boundary
        sys.stderr.write(f"context_selector error: {exc}\n")
        return 2

    if args.output_format == "json":
        sys.stdout.write(common.dumps_deterministic(result))
    else:
        sys.stdout.write(_format_text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
