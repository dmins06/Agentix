"""Pure-Python dependency graph builder, traversal, cycle detection, and Mermaid renderer."""

from __future__ import annotations

import argparse
import posixpath
import sys
from collections import deque
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

try:
    from . import flowmap_common as common
except ImportError:
    _SCRIPTS_DIR = str(Path(__file__).resolve().parent)
    if _SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, _SCRIPTS_DIR)
    import flowmap_common as common


DEFAULT_LIMITS = common.DEFAULT_LIMITS
FlowMapLimits = common.FlowMapLimits

VALID_NODE_KINDS = frozenset({"file", "module", "symbol", "test", "config", "doc", "flowmap"})
VALID_RELATIONS = frozenset({"imports", "defines", "contains", "references", "tests", "configures", "documents"})
VALID_CONFIDENCES = frozenset({"confirmed", "likely", "possible", "unresolved"})

DEPENDENCY_RELATIONS: tuple[str, ...] = ("imports", "references", "tests", "configures", "documents")
STRUCTURAL_RELATIONS: tuple[str, ...] = ("defines", "contains")

_MAX_CONFIG_COLOCATED_EDGES = 20
_MAX_CYCLE_SEARCH_STEPS = 50_000
_MAX_CYCLE_LENGTH = 12


def _classify_file_node_kind(rel_path: str, language: str) -> str:
    if common.is_test_path(rel_path):
        return "test"
    if rel_path.endswith(".mmd"):
        return "flowmap"
    if rel_path.startswith(".agentix/") and language in {"markdown", "json", "mermaid"}:
        return "flowmap"
    if language == "markdown":
        return "doc"
    if common.is_config_path(rel_path):
        return "config"
    return "file"


def _make_node(
    node_id: str,
    kind: str,
    path: str | None,
    label: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": node_id,
        "kind": kind,
        "path": path,
        "label": label,
        "metadata": dict(metadata) if metadata else {},
    }


def _make_edge(
    source: str,
    target: str,
    relation: str,
    evidence: str,
    confidence: str,
    location: str | None = None,
) -> dict[str, Any]:
    return {
        "source": source,
        "target": target,
        "relation": relation,
        "evidence": evidence,
        "confidence": confidence,
        "location": location,
    }


def _resolve_markdown_link(source_path: str, raw_target: str) -> str | None:
    """Resolve a local Markdown relative link safely inside repo root."""
    if not raw_target or raw_target.startswith(("#", "http://", "https://", "mailto:")):
        return None
    clean = raw_target.split("#", 1)[0].split("?", 1)[0].strip()
    if not clean or "://" in clean or clean.startswith("/"):
        return None
    parent = PurePosixPath(source_path).parent.as_posix()
    joined = clean if parent in {"", "."} else f"{parent}/{clean}"
    resolved = posixpath.normpath(joined)
    if resolved in {"", "."} or resolved.startswith("../") or resolved == "..":
        return None
    try:
        return common.normalize_rel_path(resolved)
    except common.FlowMapError:
        return None


def _test_target_stem(rel_path: str) -> str | None:
    """Extract target module stem from test_<stem>.py or <stem>_test.py."""
    name = PurePosixPath(rel_path).name
    if name.startswith("test_") and name.endswith(".py") and len(name) > 8:
        return name[5:-3]
    if name.endswith("_test.py") and len(name) > 8:
        return name[:-8]
    return None


def _build_adjacency(
    edges: list[dict[str, Any]],
    *,
    reverse: bool = False,
    relations: frozenset[str] | None = None,
) -> dict[str, list[str]]:
    adj: dict[str, set[str]] = {}
    for edge in edges:
        if relations is not None and edge.get("relation") not in relations:
            continue
        src = edge["target"] if reverse else edge["source"]
        dst = edge["source"] if reverse else edge["target"]
        if src == dst:
            continue
        adj.setdefault(src, set()).add(dst)
    return {node: sorted(targets) for node, targets in sorted(adj.items())}


def find_cycles(graph: dict[str, Any], *, max_cycles: int = 50) -> list[list[str]]:
    """Find deterministic bounded simple cycles across file/module import edges."""
    if max_cycles <= 0:
        return []
    nodes = graph.get("nodes", {})
    edges = graph.get("edges", [])

    # Focus strictly on file/module/test/doc/config/flowmap `imports` edges for meaningful cycles.
    allowed_kinds = {"file", "module", "test", "config", "doc", "flowmap"}
    adj: dict[str, set[str]] = {}
    for edge in edges:
        if edge.get("relation") != "imports":
            continue
        src = edge.get("source")
        dst = edge.get("target")
        if not isinstance(src, str) or not isinstance(dst, str):
            continue
        if src not in nodes or dst not in nodes:
            continue
        if nodes[src].get("kind") not in allowed_kinds or nodes[dst].get("kind") not in allowed_kinds:
            continue
        adj.setdefault(src, set()).add(dst)

    sorted_adj: dict[str, list[str]] = {k: sorted(v) for k, v in sorted(adj.items())}
    cycles_seen: set[tuple[str, ...]] = set()
    steps = 0

    for start in sorted(sorted_adj.keys()):
        if len(cycles_seen) >= max_cycles or steps >= _MAX_CYCLE_SEARCH_STEPS:
            break
        # Explicit iterative DFS to avoid recursion limit issues on large graphs.
        # Only explore nodes >= start lexicographically so every simple cycle is found canonically.
        stack: list[tuple[str, list[str], set[str], int]] = [(start, [start], {start}, 0)]
        while stack and len(cycles_seen) < max_cycles and steps < _MAX_CYCLE_SEARCH_STEPS:
            curr, path, on_path, idx = stack[-1]
            neighbors = sorted_adj.get(curr, ())
            if idx >= len(neighbors):
                stack.pop()
                continue
            stack[-1] = (curr, path, on_path, idx + 1)
            nxt = neighbors[idx]
            steps += 1
            if nxt == start:
                cycles_seen.add(tuple(path))
                continue
            if nxt < start or nxt in on_path:
                continue
            if len(path) >= _MAX_CYCLE_LENGTH:
                continue
            stack.append((nxt, [*path, nxt], on_path | {nxt}, 0))

    sorted_cycles = sorted(cycles_seen, key=lambda cyc: (len(cyc), cyc))
    return [list(cyc) for cyc in sorted_cycles[:max_cycles]]


def build_dependency_graph(
    symbol_map: dict[str, Any],
    *,
    file_map: dict[str, Any] | None = None,
    source_snapshot_id: str | None = None,
    limits: FlowMapLimits = DEFAULT_LIMITS,
) -> dict[str, Any]:
    """Build a deterministic, schema-compliant pure-Python dependency graph."""
    files = symbol_map.get("files", {}) if isinstance(symbol_map, dict) else {}
    snap_id = source_snapshot_id if source_snapshot_id is not None else symbol_map.get("source_snapshot_id")

    nodes: dict[str, dict[str, Any]] = {}
    edge_keys: set[tuple[str, str, str, str, str, str | None]] = set()
    edges: list[dict[str, Any]] = []
    unresolved_deps: list[dict[str, Any]] = []
    nodes_truncated = False

    def add_node(
        node_id: str,
        kind: str,
        path: str | None,
        label: str,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        nonlocal nodes_truncated
        if node_id in nodes:
            return True
        if len(nodes) >= limits.max_graph_nodes:
            nodes_truncated = True
            return False
        nodes[node_id] = _make_node(node_id, kind, path, label, metadata)
        return True

    def add_edge(
        source: str,
        target: str,
        relation: str,
        evidence: str,
        confidence: str,
        location: str | None = None,
    ) -> None:
        if source not in nodes or target not in nodes:
            return
        key = (source, target, relation, evidence, confidence, location)
        if key in edge_keys:
            return
        edge_keys.add(key)
        edges.append(_make_edge(source, target, relation, evidence, confidence, location))

    # 1. File-level nodes first so they are never evicted by symbol node caps.
    norm_file_entries: dict[str, dict[str, Any]] = {}
    for raw_path in sorted(files.keys()):
        entry = files[raw_path]
        if not isinstance(entry, dict):
            continue
        try:
            norm_path = common.normalize_rel_path(raw_path)
        except common.FlowMapError:
            continue
        norm_file_entries[norm_path] = entry
        language = str(entry.get("language") or common.classify_language(norm_path))
        kind = _classify_file_node_kind(norm_path, language)
        meta: dict[str, Any] = {
            "language": language,
            "adapter": entry.get("adapter"),
            "analysis_depth": entry.get("analysis_depth"),
        }
        if entry.get("module_name"):
            meta["module_name"] = entry["module_name"]
        if entry.get("file_sha256"):
            meta["file_sha256"] = entry["file_sha256"]
        add_node(norm_path, kind, norm_path, norm_path, meta)

    # 2. Optional FlowMap module and flow nodes from FILE_MAP.json.
    module_to_paths: dict[str, list[str]] = {}
    if isinstance(file_map, dict):
        modules_list = file_map.get("modules", [])
        if isinstance(modules_list, list):
            for mod in sorted(modules_list, key=lambda m: str(m.get("id", "")) if isinstance(m, dict) else ""):
                if not isinstance(mod, dict):
                    continue
                mod_id = mod.get("id")
                if not isinstance(mod_id, str) or not mod_id:
                    continue
                mod_node_id = f"module:{mod_id}"
                add_node(
                    mod_node_id,
                    "module",
                    None,
                    mod_id,
                    {"summary": str(mod.get("summary", ""))},
                )
                raw_paths = mod.get("paths", [])
                mapped_paths: list[str] = []
                if isinstance(raw_paths, list):
                    for raw_p in sorted(str(p) for p in raw_paths if isinstance(p, str)):
                        try:
                            np = common.normalize_rel_path(raw_p)
                        except common.FlowMapError:
                            continue
                        mapped_paths.append(np)
                        if np not in nodes:
                            lang = common.classify_language(np)
                            add_node(np, _classify_file_node_kind(np, lang), np, np, {"language": lang, "source": "file_map"})
                        add_edge(mod_node_id, np, "contains", "FILE_MAP.json module paths", "likely", ".agentix/FILE_MAP.json")
                        if nodes.get(np, {}).get("kind") == "config":
                            add_edge(np, mod_node_id, "configures", "FILE_MAP.json module config", "likely", ".agentix/FILE_MAP.json")
                module_to_paths[mod_id] = mapped_paths

            # Module depends_on edges.
            for mod in sorted(modules_list, key=lambda m: str(m.get("id", "")) if isinstance(m, dict) else ""):
                if not isinstance(mod, dict):
                    continue
                mod_id = mod.get("id")
                if not isinstance(mod_id, str) or not mod_id:
                    continue
                mod_node_id = f"module:{mod_id}"
                deps = mod.get("depends_on", [])
                if isinstance(deps, list):
                    for dep_id in sorted(str(d) for d in deps if isinstance(d, str)):
                        dep_node_id = f"module:{dep_id}"
                        if dep_node_id in nodes and dep_node_id != mod_node_id:
                            add_edge(mod_node_id, dep_node_id, "references", "FILE_MAP.json depends_on", "likely", ".agentix/FILE_MAP.json")

        flows_list = file_map.get("flows", [])
        if isinstance(flows_list, list):
            for flow in sorted(flows_list, key=lambda f: str(f.get("id", "")) if isinstance(f, dict) else ""):
                if not isinstance(flow, dict):
                    continue
                raw_flow_path = flow.get("path")
                if not isinstance(raw_flow_path, str):
                    continue
                try:
                    flow_path = common.normalize_rel_path(raw_flow_path)
                except common.FlowMapError:
                    continue
                add_node(flow_path, "flowmap", flow_path, flow_path, {"flow_id": str(flow.get("id", ""))})
                refs = flow.get("modules", [])
                if isinstance(refs, list):
                    for ref_mod in sorted(str(r) for r in refs if isinstance(r, str)):
                        mod_node_id = f"module:{ref_mod}"
                        if mod_node_id in nodes:
                            add_edge(flow_path, mod_node_id, "documents", "FILE_MAP.json flow modules", "likely", ".agentix/FILE_MAP.json")

    # 3. Symbol nodes (subject to max_graph_nodes budget).
    for rel_path, entry in norm_file_entries.items():
        symbols = entry.get("symbols", [])
        if not isinstance(symbols, list):
            continue
        sym_by_qname: dict[str, str] = {}
        non_module_symbols: list[dict[str, Any]] = []
        for sym in symbols:
            if not isinstance(sym, dict):
                continue
            if sym.get("kind") == "module":
                continue
            sid = sym.get("symbol_id")
            qname = sym.get("qualified_name")
            if not isinstance(sid, str) or not sid or not isinstance(qname, str) or not qname:
                continue
            sym_by_qname[qname] = sid
            non_module_symbols.append(sym)

        for sym in sorted(non_module_symbols, key=lambda s: (s.get("start_line", 0), s.get("qualified_name", ""))):
            sid = sym["symbol_id"]
            qname = sym["qualified_name"]
            add_node(
                sid,
                "symbol",
                rel_path,
                qname,
                {
                    "symbol_kind": sym.get("kind"),
                    "visibility": sym.get("visibility"),
                    "start_line": sym.get("start_line"),
                    "end_line": sym.get("end_line"),
                },
            )

        for sym in sorted(non_module_symbols, key=lambda s: (s.get("start_line", 0), s.get("qualified_name", ""))):
            sid = sym["symbol_id"]
            parent_qname = sym.get("parent")
            line = sym.get("start_line")
            loc = f"{rel_path}:{line}" if isinstance(line, int) else rel_path
            if isinstance(parent_qname, str) and parent_qname in sym_by_qname and sym_by_qname[parent_qname] != sid:
                parent_sid = sym_by_qname[parent_qname]
                add_edge(parent_sid, sid, "contains", f"nested {sym.get('kind', 'symbol')}", "confirmed", loc)
            else:
                add_edge(rel_path, sid, "defines", f"{sym.get('kind', 'symbol')} definition", "confirmed", loc)

    # 4. Import edges, test import edges, markdown links, and unresolved dependencies.
    direct_test_targets: dict[str, set[str]] = {}
    code_by_stem: dict[str, list[str]] = {}
    code_by_dir: dict[str, list[str]] = {}
    for rel_path, node in sorted(nodes.items()):
        if node.get("kind") == "file":
            stem = PurePosixPath(rel_path).stem
            code_by_stem.setdefault(stem, []).append(rel_path)
            parent = PurePosixPath(rel_path).parent.as_posix()
            code_by_dir.setdefault(parent, []).append(rel_path)

    for rel_path, entry in norm_file_entries.items():
        imports = entry.get("imports", [])
        if isinstance(imports, list):
            for imp in imports:
                if not isinstance(imp, dict):
                    continue
                resolution = str(imp.get("resolution") or "unresolved")
                raw = str(imp.get("raw") or "")
                module = imp.get("module")
                line = imp.get("line")
                loc = f"{rel_path}:{line}" if isinstance(line, int) else rel_path
                raw_targets = imp.get("targets", [])
                targets: list[str] = []
                if isinstance(raw_targets, list):
                    for t in raw_targets:
                        if isinstance(t, str):
                            try:
                                targets.append(common.normalize_rel_path(t))
                            except common.FlowMapError:
                                continue

                if resolution == "resolved-local":
                    for target in sorted(set(targets)):
                        if target == rel_path:
                            continue
                        if target not in nodes:
                            unresolved_deps.append({
                                "source": rel_path,
                                "module": module,
                                "raw": raw,
                                "line": line if isinstance(line, int) else None,
                                "targets": [target],
                                "reason": "missing-target-node",
                                "confidence": "unresolved",
                            })
                            continue
                        evidence = raw or f"import {module or target}"
                        add_edge(rel_path, target, "imports", evidence, "confirmed", loc)
                        if nodes.get(rel_path, {}).get("kind") == "test" and nodes.get(target, {}).get("kind") == "file":
                            add_edge(rel_path, target, "tests", f"test imports {target}", "confirmed", loc)
                            direct_test_targets.setdefault(rel_path, set()).add(target)
                elif resolution == "ambiguous":
                    unresolved_deps.append({
                        "source": rel_path,
                        "module": module,
                        "raw": raw,
                        "line": line if isinstance(line, int) else None,
                        "targets": sorted(set(targets)),
                        "reason": "ambiguous-import",
                        "confidence": "unresolved",
                    })
                elif resolution == "unresolved":
                    unresolved_deps.append({
                        "source": rel_path,
                        "module": module,
                        "raw": raw,
                        "line": line if isinstance(line, int) else None,
                        "targets": sorted(set(targets)),
                        "reason": "unresolved-local-import",
                        "confidence": "unresolved",
                    })

        # Markdown local link documentation edges.
        if entry.get("language") == "markdown":
            refs = entry.get("references", [])
            if isinstance(refs, list):
                for ref in refs:
                    if not isinstance(ref, dict) or ref.get("kind") != "local-link":
                        continue
                    target = _resolve_markdown_link(rel_path, str(ref.get("target") or ""))
                    if target is None:
                        continue
                    line = ref.get("line")
                    loc = f"{rel_path}:{line}" if isinstance(line, int) else rel_path
                    if target in nodes and target != rel_path:
                        add_edge(rel_path, target, "documents", f"markdown link to {target}", "likely", loc)

    # 5. Naming-convention test mapping (possible confidence) where not directly imported.
    for rel_path, node in sorted(nodes.items()):
        if node.get("kind") != "test":
            continue
        stem = _test_target_stem(rel_path)
        if not stem:
            continue
        candidates = code_by_stem.get(stem, [])
        already = direct_test_targets.get(rel_path, set())
        for cand in sorted(candidates):
            if cand in already or cand == rel_path:
                continue
            add_edge(rel_path, cand, "tests", f"naming convention match for {stem}", "possible", None)

    # 6. Conservative co-located config edges when not already linked via FILE_MAP.json.
    configs_with_edges = {
        e["source"] for e in edges if e["relation"] == "configures"
    }
    for rel_path, node in sorted(nodes.items()):
        if node.get("kind") != "config" or rel_path in configs_with_edges:
            continue
        if rel_path.startswith(".agentix/"):
            continue
        parent = PurePosixPath(rel_path).parent.as_posix()
        colocated = sorted(code_by_dir.get(parent, []))[:_MAX_CONFIG_COLOCATED_EDGES]
        for target in colocated:
            add_edge(rel_path, target, "configures", "co-located config file", "possible", None)

    sorted_nodes = dict(sorted(nodes.items()))
    sorted_edges = sorted(
        edges,
        key=lambda e: (
            e["source"],
            e["target"],
            e["relation"],
            e["confidence"],
            e["location"] or "",
            e["evidence"],
        ),
    )
    sorted_unresolved = sorted(
        unresolved_deps,
        key=lambda u: (
            str(u.get("source", "")),
            int(u["line"]) if isinstance(u.get("line"), int) else 0,
            str(u.get("module") or ""),
            str(u.get("reason", "")),
            str(u.get("raw", "")),
        ),
    )

    graph: dict[str, Any] = {
        "schema_version": common.SCHEMA_VERSION,
        "generator_version": common.GENERATOR_VERSION,
        "source_snapshot_id": snap_id,
        "nodes": sorted_nodes,
        "edges": sorted_edges,
        "cycles": [],
        "unresolved_dependencies": sorted_unresolved,
        "stats": {},
    }
    cycles = find_cycles(graph, max_cycles=50)
    graph["cycles"] = cycles

    nodes_by_kind: dict[str, int] = {}
    for node in sorted_nodes.values():
        k = node["kind"]
        nodes_by_kind[k] = nodes_by_kind.get(k, 0) + 1

    edges_by_relation: dict[str, int] = {}
    edges_by_confidence: dict[str, int] = {}
    for edge in sorted_edges:
        r = edge["relation"]
        c = edge["confidence"]
        edges_by_relation[r] = edges_by_relation.get(r, 0) + 1
        edges_by_confidence[c] = edges_by_confidence.get(c, 0) + 1

    graph["stats"] = {
        "cycle_count": len(cycles),
        "edges_by_confidence": dict(sorted(edges_by_confidence.items())),
        "edges_by_relation": dict(sorted(edges_by_relation.items())),
        "edges_total": len(sorted_edges),
        "nodes_by_kind": dict(sorted(nodes_by_kind.items())),
        "nodes_total": len(sorted_nodes),
        "nodes_truncated": nodes_truncated,
        "unresolved_count": len(sorted_unresolved),
    }
    return graph


def _resolve_relation_filter(relations: Iterable[str] | None) -> frozenset[str]:
    if relations is None:
        return frozenset(DEPENDENCY_RELATIONS)
    return frozenset(r for r in relations if isinstance(r, str))


def direct_dependencies(
    graph: dict[str, Any],
    node_id: str,
    *,
    relations: Iterable[str] | None = None,
) -> list[str]:
    """Return sorted unique direct outgoing dependency targets for node_id."""
    rel_filter = _resolve_relation_filter(relations)
    targets: set[str] = set()
    for edge in graph.get("edges", []):
        if edge.get("source") != node_id:
            continue
        if edge.get("relation") not in rel_filter:
            continue
        dst = edge.get("target")
        if isinstance(dst, str) and dst != node_id:
            targets.add(dst)
    return sorted(targets)


def reverse_dependencies(
    graph: dict[str, Any],
    node_id: str,
    *,
    relations: Iterable[str] | None = None,
) -> list[str]:
    """Return sorted unique direct incoming dependency sources for node_id."""
    rel_filter = _resolve_relation_filter(relations)
    sources: set[str] = set()
    for edge in graph.get("edges", []):
        if edge.get("target") != node_id:
            continue
        if edge.get("relation") not in rel_filter:
            continue
        src = edge.get("source")
        if isinstance(src, str) and src != node_id:
            sources.add(src)
    return sorted(sources)


def transitive_dependencies(
    graph: dict[str, Any],
    node_id: str,
    *,
    direction: str = "forward",
    max_depth: int | None = None,
    max_nodes: int | None = None,
    relations: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Compute cycle-safe bounded transitive dependencies via BFS."""
    if direction not in {"forward", "reverse", "both"}:
        raise ValueError(f"invalid direction: {direction!r} (expected forward, reverse, or both)")

    rel_filter = _resolve_relation_filter(relations)
    edges = graph.get("edges", [])
    fwd_adj = _build_adjacency(edges, reverse=False, relations=rel_filter) if direction in {"forward", "both"} else {}
    rev_adj = _build_adjacency(edges, reverse=True, relations=rel_filter) if direction in {"reverse", "both"} else {}

    def neighbors(curr: str) -> list[str]:
        if direction == "forward":
            return fwd_adj.get(curr, [])
        if direction == "reverse":
            return rev_adj.get(curr, [])
        return sorted(set(fwd_adj.get(curr, [])) | set(rev_adj.get(curr, [])))

    visited: set[str] = {node_id}
    depths: dict[str, int] = {}
    truncated = False
    queue: deque[tuple[str, int]] = deque([(node_id, 0)])

    while queue:
        curr, depth = queue.popleft()
        nxt_list = neighbors(curr)
        if not nxt_list:
            continue
        if max_depth is not None and depth >= max_depth:
            if any(nxt not in visited for nxt in nxt_list):
                truncated = True
            continue
        for nxt in nxt_list:
            if nxt in visited:
                continue
            if max_nodes is not None and len(depths) >= max_nodes:
                truncated = True
                queue.clear()
                break
            visited.add(nxt)
            depths[nxt] = depth + 1
            queue.append((nxt, depth + 1))

    return {
        "seed": node_id,
        "direction": direction,
        "nodes": sorted(depths.keys()),
        "depths": dict(sorted(depths.items())),
        "truncated": truncated,
    }


def extract_subgraph(
    graph: dict[str, Any],
    seed_nodes: list[str],
    *,
    max_depth: int = 2,
    max_nodes: int = 40,
    include_symbols: bool = False,
) -> dict[str, Any]:
    """Extract a bounded, deterministic subgraph around seed_nodes."""
    all_nodes = graph.get("nodes", {})
    all_edges = graph.get("edges", [])

    allowed_rels = (
        frozenset(DEPENDENCY_RELATIONS) | frozenset(STRUCTURAL_RELATIONS)
        if include_symbols
        else frozenset(DEPENDENCY_RELATIONS)
    )
    fwd_adj = _build_adjacency(all_edges, reverse=False, relations=allowed_rels)
    rev_adj = _build_adjacency(all_edges, reverse=True, relations=allowed_rels)

    valid_seeds = sorted({s for s in seed_nodes if s in all_nodes})
    selected: dict[str, dict[str, Any]] = {}
    visited: set[str] = set()
    truncated = False
    queue: deque[tuple[str, int]] = deque()

    for seed in valid_seeds:
        if len(selected) >= max_nodes:
            truncated = True
            break
        if not include_symbols and all_nodes[seed].get("kind") == "symbol":
            continue
        selected[seed] = dict(all_nodes[seed])
        visited.add(seed)
        queue.append((seed, 0))

    while queue:
        curr, depth = queue.popleft()
        nxt_list = sorted(set(fwd_adj.get(curr, [])) | set(rev_adj.get(curr, [])))
        if not include_symbols:
            nxt_list = [n for n in nxt_list if n in all_nodes and all_nodes[n].get("kind") != "symbol"]
        else:
            nxt_list = [n for n in nxt_list if n in all_nodes]
        if not nxt_list:
            continue
        if depth >= max_depth:
            if any(n not in visited for n in nxt_list):
                truncated = True
            continue
        for nxt in nxt_list:
            if nxt in visited:
                continue
            if len(selected) >= max_nodes:
                truncated = True
                queue.clear()
                break
            visited.add(nxt)
            selected[nxt] = dict(all_nodes[nxt])
            queue.append((nxt, depth + 1))

    sub_edges = [
        dict(e)
        for e in all_edges
        if e.get("source") in selected
        and e.get("target") in selected
        and e.get("relation") in allowed_rels
    ]
    sub_edges.sort(
        key=lambda e: (
            e["source"],
            e["target"],
            e["relation"],
            e["confidence"],
            e["location"] or "",
            e["evidence"],
        )
    )
    sub_unresolved = [
        dict(u)
        for u in graph.get("unresolved_dependencies", [])
        if u.get("source") in selected or any(t in selected for t in (u.get("targets") or []))
    ]
    sub_graph: dict[str, Any] = {
        "schema_version": graph.get("schema_version", common.SCHEMA_VERSION),
        "generator_version": graph.get("generator_version", common.GENERATOR_VERSION),
        "source_snapshot_id": graph.get("source_snapshot_id"),
        "nodes": dict(sorted(selected.items())),
        "edges": sub_edges,
        "cycles": [],
        "unresolved_dependencies": sub_unresolved,
        "stats": {},
    }
    cycles = find_cycles(sub_graph, max_cycles=50)
    sub_graph["cycles"] = cycles
    sub_graph["stats"] = {
        "cycle_count": len(cycles),
        "edges_total": len(sub_edges),
        "nodes_total": len(selected),
        "seed_nodes": valid_seeds,
        "truncated": truncated,
        "unresolved_count": len(sub_unresolved),
    }
    return sub_graph


def render_mermaid(
    graph: dict[str, Any],
    *,
    title: str | None = None,
    max_nodes: int = 40,
    file_level_only: bool = True,
) -> str:
    """Render a deterministic Mermaid flowchart strictly matching validate_scaffold.py rules."""
    nodes = graph.get("nodes", {})
    edges = graph.get("edges", [])

    allowed_rels = frozenset(DEPENDENCY_RELATIONS) if file_level_only else (frozenset(DEPENDENCY_RELATIONS) | frozenset(STRUCTURAL_RELATIONS))
    candidate_nodes = sorted(
        nid for nid, data in nodes.items()
        if not (file_level_only and data.get("kind") == "symbol")
    )

    # Prefer nodes participating in edges so rendered diagrams stay informative within max_nodes.
    degree: dict[str, int] = {}
    candidate_set = set(candidate_nodes)
    filtered_edges: list[dict[str, Any]] = []
    for edge in edges:
        if edge.get("relation") not in allowed_rels:
            continue
        src = edge.get("source")
        dst = edge.get("target")
        if src not in candidate_set or dst not in candidate_set or src == dst:
            continue
        filtered_edges.append(edge)
        degree[src] = degree.get(src, 0) + 1
        degree[dst] = degree.get(dst, 0) + 1

    ranked_nodes = sorted(candidate_nodes, key=lambda nid: (-degree.get(nid, 0), nid))
    selected_nodes = sorted(ranked_nodes[: max(0, max_nodes)])
    selected_set = set(selected_nodes)

    render_edges: list[tuple[str, str, str]] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    for edge in filtered_edges:
        src = edge["source"]
        dst = edge["target"]
        if src not in selected_set or dst not in selected_set:
            continue
        rel = common.sanitize_mermaid_label(edge.get("relation", "links"))
        key = (src, dst, rel)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        render_edges.append(key)

    lines: list[str] = []
    if title:
        safe_title = common.sanitize_mermaid_label(title)
        lines.append(f"%% {safe_title}")
    lines.append("flowchart TD")

    if not render_edges:
        lines.append("N0[No edges detected]")
        lines.append("N1[Complete]")
        lines.append("N0 --> N1")
        return "\n".join(lines) + "\n"

    # Only declare nodes that participate in rendered edges (or all selected nodes up to cap).
    active_nodes = sorted({s for s, _d, _r in render_edges} | {d for _s, d, _r in render_edges})
    id_map: dict[str, str] = {}
    for idx, nid in enumerate(active_nodes):
        m_id = f"N{idx}"
        id_map[nid] = m_id
        raw_label = nodes.get(nid, {}).get("label") or nid
        safe_label = common.sanitize_mermaid_label(raw_label)
        lines.append(f"{m_id}[{safe_label}]")

    for src, dst, rel in sorted(render_edges):
        lines.append(f"{id_map[src]} -->|{rel}| {id_map[dst]}")

    return "\n".join(lines) + "\n"


def _format_text_summary(graph: dict[str, Any], query_result: dict[str, Any] | None = None) -> str:
    stats = graph.get("stats", {})
    lines = [
        f"nodes: {stats.get('nodes_total', len(graph.get('nodes', {})))}",
        f"edges: {stats.get('edges_total', len(graph.get('edges', [])))}",
        f"cycles: {stats.get('cycle_count', len(graph.get('cycles', [])))}",
        f"unresolved: {stats.get('unresolved_count', len(graph.get('unresolved_dependencies', [])))}",
    ]
    if query_result is not None:
        lines.append(
            f"query({query_result['direction']}): {query_result['seed']} -> "
            f"{len(query_result['nodes'])} nodes (truncated={query_result['truncated']})"
        )
        for nid in query_result["nodes"]:
            lines.append(f"  - [{query_result['depths'][nid]}] {nid}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FlowMap dependency graph builder and traversal CLI")
    parser.add_argument("--root", default=".", help="Repository root directory")
    parser.add_argument("--file", dest="rel_file", default=None, help="Seed repo-relative file path to query")
    parser.add_argument(
        "--direction",
        choices=("forward", "reverse", "both"),
        default="forward",
        help="Traversal direction when --file is specified",
    )
    parser.add_argument("--mermaid", action="store_true", help="Output Mermaid flowchart instead of JSON/text")
    parser.add_argument("--format", dest="fmt", choices=("json", "text"), default="json", help="Output format")
    args = parser.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        sys.stderr.write(f"error: root directory not found: {args.root}\n")
        return 2

    try:
        from . import symbol_mapper
    except ImportError:
        import symbol_mapper  # type: ignore[no-redef]

    fps = symbol_mapper._scan_repo_fingerprints(root)
    sym_map = symbol_mapper.map_symbols(root, fps)

    file_map_data: dict[str, Any] | None = None
    file_map_path = root / ".agentix" / "FILE_MAP.json"
    if file_map_path.is_file():
        try:
            loaded = common.read_json_strict(file_map_path)
            if isinstance(loaded, dict):
                file_map_data = loaded
        except common.FlowMapError:
            file_map_data = None

    graph = build_dependency_graph(sym_map, file_map=file_map_data)

    query_result: dict[str, Any] | None = None
    if args.rel_file is not None:
        try:
            norm_seed = common.normalize_rel_path(args.rel_file)
        except common.FlowMapError as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
        if args.mermaid:
            sub = extract_subgraph(graph, [norm_seed], max_depth=2, max_nodes=DEFAULT_LIMITS.max_mermaid_nodes)
            sys.stdout.write(render_mermaid(sub, title=f"Dependencies of {norm_seed}"))
            return 0
        query_result = transitive_dependencies(graph, norm_seed, direction=args.direction)

    if args.mermaid:
        sys.stdout.write(render_mermaid(graph, title="FlowMap Dependency Graph"))
        return 0

    if args.fmt == "json":
        payload = query_result if query_result is not None else graph
        sys.stdout.write(common.dumps_deterministic(payload))
    else:
        sys.stdout.write(_format_text_summary(graph, query_result=query_result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
