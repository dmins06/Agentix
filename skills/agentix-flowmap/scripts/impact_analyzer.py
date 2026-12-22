"""Static change impact analysis for Agentix FlowMap (stdlib-only, deterministic)."""

from __future__ import annotations

import argparse
import posixpath
import re
import sys
from collections import deque
from pathlib import Path, PurePosixPath
from typing import Any

try:
    from . import dependency_graph as dep_graph
    from . import flowmap_common as common
except ImportError:
    _SCRIPTS_DIR = str(Path(__file__).resolve().parent)
    if _SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, _SCRIPTS_DIR)
    import dependency_graph as dep_graph  # type: ignore[no-redef]
    import flowmap_common as common


DEFAULT_LIMITS = common.DEFAULT_LIMITS
FlowMapLimits = common.FlowMapLimits

_CONFIDENCE_RANK = {
    "confirmed": 4,
    "likely": 3,
    "possible": 2,
    "unresolved": 1,
    "unknown": 1,
}

_IMPACT_RELATIONS = frozenset({"imports", "references", "documents", "tests", "configures"})
_SIG_PREFIX_RE = re.compile(r"^(?:async\s+def|def|class)\s+[A-Za-z_][A-Za-z0-9_]*")

_HONEST_LIMITATIONS: tuple[str, ...] = (
    "Static signature and inheritance checks do not prove semantic or behavioral compatibility.",
    "Dynamic imports, reflection, monkey patching, and runtime registries are not modeled statically.",
    "Candidate test selection is advisory; dynamic imports and cross-cutting changes require the full regression gate.",
    "Config change impact depends on declared FILE_MAP.json links or conservative directory co-location.",
)


def _normalize_confidence(value: str | None) -> str:
    if value == "confirmed":
        return "confirmed"
    if value == "likely":
        return "likely"
    if value == "possible":
        return "possible"
    return "unknown"


def _better_confidence(a: str, b: str) -> str:
    return a if _CONFIDENCE_RANK.get(a, 0) >= _CONFIDENCE_RANK.get(b, 0) else b


def _weaker_confidence(a: str, b: str) -> str:
    return a if _CONFIDENCE_RANK.get(a, 0) <= _CONFIDENCE_RANK.get(b, 0) else b


def _normalize_sig_without_name(signature: str, kind: str) -> str:
    if kind in {"function", "async-function", "method", "async-method", "class"}:
        return _SIG_PREFIX_RE.sub(kind, signature.strip(), count=1)
    return signature.strip()


def _test_target_stem(rel_path: str) -> str | None:
    name = PurePosixPath(rel_path).name
    if name.startswith("test_") and name.endswith(".py") and len(name) > 8:
        return name[5:-3]
    if name.endswith("_test.py") and len(name) > 8:
        return name[:-8]
    return None


def _resolve_md_target(source_path: str, raw_target: str) -> str | None:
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


def _import_key(imp: dict[str, Any]) -> str:
    raw = imp.get("raw")
    if isinstance(raw, str) and raw:
        return raw
    level = int(imp.get("level") or 0)
    mod = imp.get("module") or ""
    names = ",".join(sorted(str(n) for n in (imp.get("names") or [])))
    return f"from {'.' * level}{mod} import {names}"


def _diff_file_maps(
    previous_file_map: dict[str, Any] | None,
    current_file_map: dict[str, Any] | None,
) -> set[str]:
    if not isinstance(previous_file_map, dict) or not isinstance(current_file_map, dict):
        return set()
    changed_mod_nodes: set[str] = set()
    prev_mods = {
        m["id"]: m for m in previous_file_map.get("modules", []) if isinstance(m, dict) and isinstance(m.get("id"), str)
    }
    curr_mods = {
        m["id"]: m for m in current_file_map.get("modules", []) if isinstance(m, dict) and isinstance(m.get("id"), str)
    }
    for mod_id in sorted(set(prev_mods) | set(curr_mods)):
        old_m = prev_mods.get(mod_id)
        new_m = curr_mods.get(mod_id)
        if old_m != new_m:
            changed_mod_nodes.add(f"module:{mod_id}")
    return changed_mod_nodes


def _collect_renamed_files(changes: dict[str, Any]) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for item in changes.get("renamed", []):
        if isinstance(item, dict) and isinstance(item.get("from"), str) and isinstance(item.get("to"), str):
            pair = (item["from"], item["to"])
            if pair not in seen:
                seen.add(pair)
                out.append({"from": pair[0], "to": pair[1], "status": str(item.get("status") or "R")})
    since_snap = changes.get("since_snapshot")
    if isinstance(since_snap, dict):
        for item in since_snap.get("renamed_inferred", []):
            if isinstance(item, dict) and isinstance(item.get("from"), str) and isinstance(item.get("to"), str):
                pair = (item["from"], item["to"])
                if pair not in seen:
                    seen.add(pair)
                    out.append({"from": pair[0], "to": pair[1], "status": "R-inferred"})
    out.sort(key=lambda r: (r["from"], r["to"], r["status"]))
    return out


def _index_symbols(file_entry: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not isinstance(file_entry, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for sym in file_entry.get("symbols", []):
        if not isinstance(sym, dict) or sym.get("kind") == "module":
            continue
        qname = sym.get("qualified_name")
        if isinstance(qname, str) and qname:
            out[qname] = sym
    return out


def _diff_symbols_and_imports(
    prev_files: dict[str, Any],
    curr_files: dict[str, Any],
    touched_paths: set[str],
    renamed_files: list[dict[str, str]],
) -> dict[str, list[dict[str, Any]]]:
    rename_map = {r["from"]: r["to"] for r in renamed_files}
    renamed_from_set = set(rename_map.keys())
    renamed_to_set = set(rename_map.values())

    added_raw: list[dict[str, Any]] = []
    removed_raw: list[dict[str, Any]] = []
    modified: list[dict[str, Any]] = []
    signature_changes: list[dict[str, Any]] = []
    inheritance_changes: list[dict[str, Any]] = []
    export_changes: list[dict[str, Any]] = []
    import_changes: list[dict[str, Any]] = []

    all_paths = sorted(touched_paths | renamed_from_set | renamed_to_set)
    for rel_path in all_paths:
        # For renamed targets, compare directly inside rename pairing logic below.
        old_entry = prev_files.get(rel_path)
        new_entry = curr_files.get(rel_path)

        old_syms = _index_symbols(old_entry)
        new_syms = _index_symbols(new_entry)

        for qname in sorted(set(old_syms) - set(new_syms)):
            sym = old_syms[qname]
            removed_raw.append(sym)
        for qname in sorted(set(new_syms) - set(old_syms)):
            sym = new_syms[qname]
            added_raw.append(sym)
        for qname in sorted(set(old_syms) & set(new_syms)):
            old_s = old_syms[qname]
            new_s = new_syms[qname]
            old_sig = str(old_s.get("signature", ""))
            new_sig = str(new_s.get("signature", ""))
            old_bases = list(old_s.get("bases") or [])
            new_bases = list(new_s.get("bases") or [])
            old_sha = old_s.get("source_sha256")
            new_sha = new_s.get("source_sha256")
            reasons: list[str] = []
            if old_sig != new_sig:
                reasons.append("signature-changed")
                signature_changes.append({
                    "symbol_id": str(new_s.get("symbol_id", f"{rel_path}::{qname}")),
                    "path": rel_path,
                    "qualified_name": qname,
                    "kind": str(new_s.get("kind", "")),
                    "old_signature": old_sig,
                    "new_signature": new_sig,
                    "visibility": str(new_s.get("visibility", "public")),
                })
            if old_bases != new_bases:
                reasons.append("inheritance-changed")
                inheritance_changes.append({
                    "symbol_id": str(new_s.get("symbol_id", f"{rel_path}::{qname}")),
                    "path": rel_path,
                    "qualified_name": qname,
                    "old_bases": old_bases,
                    "new_bases": new_bases,
                })
            if old_sha != new_sha and not reasons:
                reasons.append("implementation-changed")
            elif old_sha == new_sha and old_s.get("decorators", []) != new_s.get("decorators", []):
                reasons.append("decorators-changed")
            if reasons:
                modified.append({
                    "symbol_id": str(new_s.get("symbol_id", f"{rel_path}::{qname}")),
                    "path": rel_path,
                    "qualified_name": qname,
                    "name": str(new_s.get("name", qname)),
                    "kind": str(new_s.get("kind", "")),
                    "old_signature": old_sig,
                    "new_signature": new_sig,
                    "reason": ",".join(reasons),
                })

        # Exports diff
        if old_entry is not None or new_entry is not None:
            old_exp = set(old_entry.get("exports", []) if isinstance(old_entry, dict) else [])
            new_exp = set(new_entry.get("exports", []) if isinstance(new_entry, dict) else [])
            if old_exp != new_exp:
                export_changes.append({
                    "path": rel_path,
                    "added": sorted(new_exp - old_exp),
                    "removed": sorted(old_exp - new_exp),
                })

        # Imports diff
        if old_entry is not None or new_entry is not None:
            old_imp = {_import_key(i) for i in (old_entry.get("imports", []) if isinstance(old_entry, dict) else []) if isinstance(i, dict)}
            new_imp = {_import_key(i) for i in (new_entry.get("imports", []) if isinstance(new_entry, dict) else []) if isinstance(i, dict)}
            if old_imp != new_imp:
                import_changes.append({
                    "path": rel_path,
                    "added": sorted(new_imp - old_imp),
                    "removed": sorted(old_imp - new_imp),
                })

    # Detect renamed symbols across removed_raw and added_raw.
    renamed: list[dict[str, Any]] = []
    used_removed: set[int] = set()
    used_added: set[int] = set()

    def _record_rename(r_idx: int, a_idx: int, confidence: str, evidence: str) -> None:
        used_removed.add(r_idx)
        used_added.add(a_idx)
        old_s = removed_raw[r_idx]
        new_s = added_raw[a_idx]
        renamed.append({
            "from_symbol_id": str(old_s.get("symbol_id", "")),
            "to_symbol_id": str(new_s.get("symbol_id", "")),
            "from_path": str(old_s.get("path", "")),
            "to_path": str(new_s.get("path", "")),
            "from_name": str(old_s.get("name", "")),
            "to_name": str(new_s.get("name", "")),
            "kind": str(new_s.get("kind", "")),
            "confidence": confidence,
            "evidence": evidence,
        })

    # Pass 1: exact source_sha256 + kind match.
    added_by_hash: dict[tuple[str, str], list[int]] = {}
    for a_idx, new_s in enumerate(added_raw):
        sha = new_s.get("source_sha256")
        kind = str(new_s.get("kind", ""))
        if isinstance(sha, str) and sha:
            added_by_hash.setdefault((sha, kind), []).append(a_idx)
    for r_idx, old_s in enumerate(removed_raw):
        if r_idx in used_removed:
            continue
        sha = old_s.get("source_sha256")
        kind = str(old_s.get("kind", ""))
        if not (isinstance(sha, str) and sha):
            continue
        bucket = [i for i in added_by_hash.get((sha, kind), []) if i not in used_added]
        if bucket:
            _record_rename(r_idx, bucket[0], "likely", "identical source_sha256 and kind")

    # Pass 2: inside a renamed file, match same qualified_name + kind.
    for r_idx, old_s in enumerate(removed_raw):
        if r_idx in used_removed:
            continue
        old_path = str(old_s.get("path", ""))
        target_path = rename_map.get(old_path)
        if not target_path:
            continue
        qname = str(old_s.get("qualified_name", ""))
        kind = str(old_s.get("kind", ""))
        for a_idx, new_s in enumerate(added_raw):
            if a_idx in used_added:
                continue
            if new_s.get("path") == target_path and new_s.get("qualified_name") == qname and new_s.get("kind") == kind:
                _record_rename(r_idx, a_idx, "likely", "renamed file with matching qualified_name and kind")
                break

    # Pass 3: unique same file (or renamed file) + same kind + same parent + normalized signature without name.
    for r_idx, old_s in enumerate(removed_raw):
        if r_idx in used_removed:
            continue
        old_path = str(old_s.get("path", ""))
        target_path = rename_map.get(old_path, old_path)
        kind = str(old_s.get("kind", ""))
        if kind not in {"function", "async-function", "method", "async-method", "class"}:
            continue
        norm_sig = _normalize_sig_without_name(str(old_s.get("signature", "")), kind)
        parent = old_s.get("parent")
        matches = [
            a_idx for a_idx, new_s in enumerate(added_raw)
            if a_idx not in used_added
            and new_s.get("path") == target_path
            and new_s.get("kind") == kind
            and (old_path in rename_map or new_s.get("parent") == parent)
            and _normalize_sig_without_name(str(new_s.get("signature", "")), kind) == norm_sig
        ]
        if len(matches) == 1:
            _record_rename(r_idx, matches[0], "possible", "matching kind and normalized signature")

    def _compact_sym(sym: dict[str, Any]) -> dict[str, Any]:
        return {
            "symbol_id": str(sym.get("symbol_id", "")),
            "path": str(sym.get("path", "")),
            "qualified_name": str(sym.get("qualified_name", "")),
            "name": str(sym.get("name", "")),
            "kind": str(sym.get("kind", "")),
            "signature": str(sym.get("signature", "")),
        }

    added = [_compact_sym(s) for i, s in enumerate(added_raw) if i not in used_added]
    removed = [_compact_sym(s) for i, s in enumerate(removed_raw) if i not in used_removed]

    added.sort(key=lambda s: (s["path"], s["qualified_name"], s["kind"]))
    removed.sort(key=lambda s: (s["path"], s["qualified_name"], s["kind"]))
    modified.sort(key=lambda s: (s["path"], s["qualified_name"], s["kind"]))
    renamed.sort(key=lambda r: (r["from_symbol_id"], r["to_symbol_id"]))
    signature_changes.sort(key=lambda s: (s["path"], s["qualified_name"]))
    inheritance_changes.sort(key=lambda s: (s["path"], s["qualified_name"]))
    export_changes.sort(key=lambda e: e["path"])
    import_changes.sort(key=lambda i: i["path"])

    return {
        "added": added,
        "removed": removed,
        "modified": modified,
        "renamed": renamed,
        "signature_changes": signature_changes,
        "inheritance_changes": inheritance_changes,
        "export_changes": export_changes,
        "import_changes": import_changes,
    }


def _is_doc_or_flowmap(node_id: str, nodes: dict[str, Any]) -> bool:
    meta = nodes.get(node_id)
    if isinstance(meta, dict) and meta.get("kind") in {"doc", "flowmap"}:
        return True
    return node_id.endswith((".md", ".mmd")) or node_id.startswith(".agentix/")


def _is_test_node(node_id: str, nodes: dict[str, Any]) -> bool:
    meta = nodes.get(node_id)
    if isinstance(meta, dict) and meta.get("kind") == "test":
        return True
    return common.is_test_path(node_id)


def analyze_impact(
    previous_symbol_map: dict[str, Any] | None,
    current_symbol_map: dict[str, Any],
    dependency_graph: dict[str, Any],
    changes: dict[str, Any],
    *,
    previous_file_map: dict[str, Any] | None = None,
    current_file_map: dict[str, Any] | None = None,
    limits: FlowMapLimits = DEFAULT_LIMITS,
) -> dict[str, Any]:
    """Analyze direct, transitive, symbol, test, doc, and unresolved impact of repository changes."""
    changed_files = sorted({
        common.normalize_rel_path(p)
        for p in changes.get("changed_paths", [])
        if isinstance(p, str) and p
    })
    deleted_files = sorted({
        common.normalize_rel_path(p)
        for p in changes.get("deleted_paths", [])
        if isinstance(p, str) and p
    })
    renamed_files = _collect_renamed_files(changes)
    config_set: set[str] = set()
    for p in changes.get("config_changes", []):
        if isinstance(p, str) and p:
            config_set.add(common.normalize_rel_path(p))
    for p in (*changed_files, *deleted_files):
        if common.is_config_path(p):
            config_set.add(p)
    config_changes = sorted(config_set)

    prev_files = previous_symbol_map.get("files", {}) if isinstance(previous_symbol_map, dict) else {}
    curr_files = current_symbol_map.get("files", {}) if isinstance(current_symbol_map, dict) else {}

    touched_paths = set(changed_files) | set(deleted_files)
    changed_symbols = _diff_symbols_and_imports(prev_files, curr_files, touched_paths, renamed_files)

    nodes: dict[str, Any] = dependency_graph.get("nodes", {})
    edges: list[dict[str, Any]] = dependency_graph.get("edges", [])

    renamed_from_paths = {r["from"] for r in renamed_files}
    changed_mod_nodes = _diff_file_maps(previous_file_map, current_file_map)
    seed_nodes: set[str] = touched_paths | renamed_from_paths | changed_mod_nodes

    # Index graph adjacency for impact traversal.
    rev_edges: dict[str, list[dict[str, Any]]] = {}
    fwd_edges: dict[str, list[dict[str, Any]]] = {}
    for edge in edges:
        rel = edge.get("relation")
        if rel not in _IMPACT_RELATIONS:
            continue
        src = edge.get("source")
        dst = edge.get("target")
        if not isinstance(src, str) or not isinstance(dst, str) or src == dst:
            continue
        rev_edges.setdefault(dst, []).append(edge)
        fwd_edges.setdefault(src, []).append(edge)

    # 1. Direct impact.
    direct_map: dict[str, dict[str, Any]] = {}

    def _record_direct(node_id: str, confidence: str, reason: str, evidence: str) -> None:
        if node_id in seed_nodes:
            return
        norm_conf = _normalize_confidence(confidence)
        node_path = nodes.get(node_id, {}).get("path") if node_id in nodes else (node_id if not node_id.startswith("module:") else None)
        existing = direct_map.get(node_id)
        if existing is None or _CONFIDENCE_RANK[norm_conf] > _CONFIDENCE_RANK[existing["confidence"]]:
            direct_map[node_id] = {
                "node_id": node_id,
                "path": node_path,
                "confidence": norm_conf,
                "reason": reason,
                "evidence": evidence,
            }

    for seed in sorted(seed_nodes):
        for edge in rev_edges.get(seed, []):
            src = edge["source"]
            rel = edge["relation"]
            conf = _normalize_confidence(edge.get("confidence"))
            _record_direct(src, conf, f"direct {rel} dependency on {seed}", str(edge.get("evidence", "")))

    for cfg_path in config_changes:
        for edge in fwd_edges.get(cfg_path, []):
            if edge.get("relation") == "configures":
                dst = edge["target"]
                conf = _normalize_confidence(edge.get("confidence"))
                _record_direct(dst, conf, f"configured by {cfg_path}", str(edge.get("evidence", "")))

    # 2. Transitive impact (depth >= 2 from seeds, BFS with cycle protection).
    transitive_map: dict[str, dict[str, Any]] = {}
    visited: set[str] = set(seed_nodes) | set(direct_map.keys())
    queue: deque[tuple[str, int, str, str]] = deque()
    for nid, info in sorted(direct_map.items()):
        queue.append((nid, 1, info["confidence"], nid))

    while queue:
        curr, depth, path_conf, origin = queue.popleft()
        if depth >= limits.max_graph_depth:
            continue
        for edge in sorted(rev_edges.get(curr, []), key=lambda e: (e["source"], e["relation"])):
            nxt = edge["source"]
            if nxt in visited:
                continue
            if len(transitive_map) >= limits.max_graph_nodes:
                queue.clear()
                break
            visited.add(nxt)
            edge_conf = _normalize_confidence(edge.get("confidence"))
            # Indirect impact is capped at "likely" conservatively.
            combined = _weaker_confidence(_weaker_confidence(path_conf, edge_conf), "likely")
            next_depth = depth + 1
            node_path = nodes.get(nxt, {}).get("path") if nxt in nodes else (nxt if not nxt.startswith("module:") else None)
            transitive_map[nxt] = {
                "node_id": nxt,
                "path": node_path,
                "depth": next_depth,
                "confidence": combined,
                "reason": f"transitive {edge['relation']} via {curr} (depth {next_depth})",
                "evidence": str(edge.get("evidence", "")),
            }
            queue.append((nxt, next_depth, combined, origin))

    # 3. Candidate tests (confirmed / likely / possible).
    candidate_tests_map: dict[str, dict[str, Any]] = {}

    def _record_test(path: str, confidence: str, reason: str, evidence: str) -> None:
        norm_conf = _normalize_confidence(confidence)
        existing = candidate_tests_map.get(path)
        if existing is None or _CONFIDENCE_RANK[norm_conf] > _CONFIDENCE_RANK[existing["confidence"]]:
            candidate_tests_map[path] = {
                "path": path,
                "confidence": norm_conf,
                "reason": reason,
                "evidence": evidence,
            }

    for path in changed_files:
        if _is_test_node(path, nodes):
            _record_test(path, "confirmed", "changed test file", f"modified: {path}")

    for nid, info in sorted(direct_map.items()):
        if not _is_test_node(nid, nodes):
            continue
        p = info["path"] or nid
        # Check if there is a confirmed import/tests edge directly to a seed.
        if info["confidence"] == "confirmed":
            _record_test(p, "confirmed", info["reason"], info["evidence"])
        elif info["confidence"] == "possible":
            _record_test(p, "possible", info["reason"], info["evidence"])
        else:
            _record_test(p, "likely", info["reason"], info["evidence"])

    for nid, info in sorted(transitive_map.items()):
        if not _is_test_node(nid, nodes):
            continue
        p = info["path"] or nid
        conf = "likely" if info["confidence"] in {"confirmed", "likely"} else info["confidence"]
        _record_test(p, conf, info["reason"], info["evidence"])

    # Fallback naming-convention test selection across current symbol map & graph nodes.
    affected_stems = {PurePosixPath(p).stem for p in (touched_paths | renamed_from_paths) if not common.is_test_path(p)}
    all_known_paths = sorted(set(curr_files.keys()) | {nid for nid in nodes if not nid.startswith("module:") and "::" not in nid})
    for cand_path in all_known_paths:
        if not _is_test_node(cand_path, nodes):
            continue
        stem = _test_target_stem(cand_path)
        if stem and stem in affected_stems and cand_path not in candidate_tests_map:
            _record_test(
                cand_path,
                "possible",
                f"naming convention match for {stem}",
                f"test file stem matches changed module {stem}",
            )

    # 4. Candidate docs (FlowMap diagrams & Markdown docs referencing changed files).
    candidate_docs_map: dict[str, dict[str, Any]] = {}

    def _record_doc(path: str, confidence: str, reason: str, evidence: str) -> None:
        norm_conf = _normalize_confidence(confidence)
        existing = candidate_docs_map.get(path)
        if existing is None or _CONFIDENCE_RANK[norm_conf] > _CONFIDENCE_RANK[existing["confidence"]]:
            candidate_docs_map[path] = {
                "path": path,
                "confidence": norm_conf,
                "reason": reason,
                "evidence": evidence,
            }

    for nid, info in sorted(direct_map.items()):
        if _is_doc_or_flowmap(nid, nodes) and info.get("path"):
            _record_doc(info["path"], info["confidence"], info["reason"], info["evidence"])
    for nid, info in sorted(transitive_map.items()):
        if _is_doc_or_flowmap(nid, nodes) and info.get("path"):
            _record_doc(info["path"], info["confidence"], info["reason"], info["evidence"])

    # Fallback: scan Markdown local-link references in current_symbol_map directly.
    for md_path, entry in sorted(curr_files.items()):
        if not isinstance(entry, dict) or entry.get("language") != "markdown":
            continue
        for ref in entry.get("references", []):
            if not isinstance(ref, dict) or ref.get("kind") != "local-link":
                continue
            resolved = _resolve_md_target(md_path, str(ref.get("target") or ""))
            if resolved and resolved in (touched_paths | renamed_from_paths):
                _record_doc(
                    md_path,
                    "likely",
                    f"markdown link references {resolved}",
                    f"{md_path}:{ref.get('line', 1)}",
                )

    # 5. Unresolved relationships overlapping changed/deleted/renamed/impacted paths.
    overlap_paths = touched_paths | renamed_from_paths | set(direct_map.keys())
    overlap_stems = {PurePosixPath(p).stem for p in (touched_paths | renamed_from_paths)}
    unresolved_relationships: list[dict[str, Any]] = []
    for item in dependency_graph.get("unresolved_dependencies", []):
        if not isinstance(item, dict):
            continue
        src = item.get("source")
        targets = item.get("targets") or []
        mod = str(item.get("module") or "")
        mod_leaf = mod.split(".")[-1] if mod else ""
        if (
            src in overlap_paths
            or any(t in overlap_paths for t in targets)
            or (mod_leaf and mod_leaf in overlap_stems)
        ):
            unresolved_relationships.append(dict(item))

    unresolved_relationships.sort(
        key=lambda u: (
            str(u.get("source", "")),
            int(u["line"]) if isinstance(u.get("line"), int) else 0,
            str(u.get("module") or ""),
            str(u.get("reason", "")),
        )
    )

    direct_impact = sorted(direct_map.values(), key=lambda x: (-_CONFIDENCE_RANK[x["confidence"]], x["node_id"]))
    transitive_impact = sorted(transitive_map.values(), key=lambda x: (x["depth"], -_CONFIDENCE_RANK[x["confidence"]], x["node_id"]))
    candidate_tests = sorted(candidate_tests_map.values(), key=lambda x: (-_CONFIDENCE_RANK[x["confidence"]], x["path"]))
    candidate_docs = sorted(candidate_docs_map.values(), key=lambda x: (-_CONFIDENCE_RANK[x["confidence"]], x["path"]))

    confidence_summary = {
        "confirmed": 0,
        "likely": 0,
        "possible": 0,
        "unknown": 0,
    }
    for bucket in (direct_impact, transitive_impact, candidate_tests, candidate_docs):
        for item in bucket:
            c = item.get("confidence", "unknown")
            if c not in confidence_summary:
                c = "unknown"
            confidence_summary[c] += 1
    confidence_summary["unknown"] += len(unresolved_relationships)

    # Recommended next action.
    if not changed_files and not deleted_files and not renamed_files and not changed_mod_nodes:
        recommended_next_action = "No repository changes detected; no targeted impact verification required."
    elif unresolved_relationships or config_changes or deleted_files or changed_symbols["signature_changes"] or changed_symbols["inheritance_changes"]:
        if candidate_tests:
            recommended_next_action = (
                f"Run {len(candidate_tests)} candidate test(s) first, then run the full regression gate "
                "(unresolved/config/deletion/public-contract changes detected)."
            )
        else:
            recommended_next_action = (
                "Run the full regression gate and review impacted docs "
                "(unresolved/config/deletion/public-contract changes detected)."
            )
    elif candidate_tests:
        recommended_next_action = (
            f"Run {len(candidate_tests)} candidate test(s) and review {len(candidate_docs)} doc/flowmap file(s) before final gate."
        )
    else:
        recommended_next_action = "No candidate tests matched statically; run the relevant test suite or full regression gate."

    limitations = list(_HONEST_LIMITATIONS)
    if previous_symbol_map is None:
        limitations.append("No previous symbol map baseline provided; symbol diffs represent current state only.")
    if dependency_graph.get("stats", {}).get("nodes_truncated"):
        limitations.append("Dependency graph was truncated at max_graph_nodes; impact results may be incomplete.")

    return {
        "changed_files": changed_files,
        "deleted_files": deleted_files,
        "renamed_files": renamed_files,
        "config_changes": config_changes,
        "changed_symbols": changed_symbols,
        "direct_impact": direct_impact,
        "transitive_impact": transitive_impact,
        "candidate_tests": candidate_tests,
        "candidate_docs": candidate_docs,
        "unresolved_relationships": unresolved_relationships,
        "confidence_summary": confidence_summary,
        "recommended_next_action": recommended_next_action,
        "limitations": limitations,
    }


def _format_text_summary(report: dict[str, Any]) -> str:
    cs = report["changed_symbols"]
    lines = [
        f"changed_files: {len(report['changed_files'])}, deleted_files: {len(report['deleted_files'])}, "
        f"renamed_files: {len(report['renamed_files'])}, config_changes: {len(report['config_changes'])}",
        f"symbols: +{len(cs['added'])} -{len(cs['removed'])} ~{len(cs['modified'])} "
        f"renamed={len(cs['renamed'])} sig={len(cs['signature_changes'])} bases={len(cs['inheritance_changes'])}",
        f"impact: direct={len(report['direct_impact'])}, transitive={len(report['transitive_impact'])}, "
        f"tests={len(report['candidate_tests'])}, docs={len(report['candidate_docs'])}, "
        f"unresolved={len(report['unresolved_relationships'])}",
        f"confidence: {report['confidence_summary']}",
        f"next_action: {report['recommended_next_action']}",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FlowMap static impact analyzer CLI")
    parser.add_argument("--root", default=".", help="Repository root directory")
    parser.add_argument("--format", dest="fmt", choices=("json", "text"), default="json", help="Output format")
    args = parser.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        sys.stderr.write(f"error: root directory not found: {args.root}\n")
        return 2

    try:
        from . import change_detector, symbol_mapper
    except ImportError:
        import change_detector  # type: ignore[no-redef]
        import symbol_mapper  # type: ignore[no-redef]

    prev_snapshot: dict[str, Any] | None = None
    snap_path = root / common.SNAPSHOT_REL_PATH
    if snap_path.is_file():
        try:
            loaded = common.read_json_strict(snap_path)
            if isinstance(loaded, dict):
                prev_snapshot = loaded
        except common.FlowMapError:
            prev_snapshot = None

    prev_symbol_map: dict[str, Any] | None = None
    sym_path = root / common.SYMBOL_MAP_REL_PATH
    if sym_path.is_file():
        try:
            loaded = common.read_json_strict(sym_path)
            if isinstance(loaded, dict):
                prev_symbol_map = loaded
        except common.FlowMapError:
            prev_symbol_map = None

    changes = change_detector.detect_changes(root, previous_snapshot=prev_snapshot)
    curr_symbol_map = symbol_mapper.map_symbols(root, changes["fingerprints"])

    file_map_data: dict[str, Any] | None = None
    file_map_path = root / ".agentix" / "FILE_MAP.json"
    if file_map_path.is_file():
        try:
            loaded = common.read_json_strict(file_map_path)
            if isinstance(loaded, dict):
                file_map_data = loaded
        except common.FlowMapError:
            file_map_data = None

    graph = dep_graph.build_dependency_graph(curr_symbol_map, file_map=file_map_data)
    report = analyze_impact(
        prev_symbol_map,
        curr_symbol_map,
        graph,
        changes,
        current_file_map=file_map_data,
    )

    if args.fmt == "json":
        sys.stdout.write(common.dumps_deterministic(report))
    else:
        sys.stdout.write(_format_text_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
