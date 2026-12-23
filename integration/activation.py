"""Lightweight adaptive skill activation advisor & compact preflight bundle (pure stdlib)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .contracts import TRUST_LABEL, utf8_bytes
from .execution_profile import select_execution_profile
from .knowledge_router import classify_task

_IGNORED_DIRS = frozenset({
    ".git",
    "__pycache__",
    ".venv",
    ".venv-ml",
    ".agentix",
    "node_modules",
    ".pytest_cache",
})
_SOURCE_SUFFIXES = frozenset({".py", ".sql", ".js", ".ts", ".jsx", ".tsx", ".go", ".rs", ".java"})
_SPECIALIZED_CATEGORIES = frozenset({
    "data-engineering",
    "sql",
    "machine-learning",
    "deep-learning",
    "computer-vision",
    "nlp",
    "reinforcement-learning",
    "time-series",
    "cloud-computing",
    "mlops",
    "llm-agents",
    "security",
    "research",
    "performance-optimization",
})
_TRIVIAL_FILE_LIMIT = 5
_COUNT_CAP = 50


def _count_source_files(root: Path, cap: int = _COUNT_CAP) -> int:
    count = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in sorted(dirnames) if d not in _IGNORED_DIRS]
        for fname in filenames:
            if Path(fname).suffix.lower() in _SOURCE_SUFFIXES:
                count += 1
                if count >= cap:
                    return count
    return count


def _has_recovery_checkpoint(root: Path) -> tuple[bool, bool]:
    cp_dir = root / ".agentix" / "memory" / "checkpoints"
    has_store_cp = False
    if cp_dir.is_dir() and not cp_dir.is_symlink():
        has_store_cp = any(
            p.suffix == ".json" and not p.name.startswith(".")
            for p in cp_dir.iterdir()
        )
    has_legacy_cp = (root / "checkpoint.json").is_file()
    return has_store_cp, has_legacy_cp


def advise_activation(
    repo_root: Path,
    task: str,
    *,
    files: list[str] | tuple[str, ...] = (),
    symbols: list[str] | tuple[str, ...] = (),
    explicit_profile: str | None = None,
    budget_bytes: int = 8192,
    constraints: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Recommend the minimum sufficient Agentix components and execution profile."""
    root = Path(repo_root).resolve()
    has_flowmap = (root / ".agentix" / "snapshots" / "current.json").is_file()
    has_store_cp, has_legacy_cp = _has_recovery_checkpoint(root)
    source_file_count = _count_source_files(root)
    trivial_repo = (not has_flowmap) and (source_file_count <= _TRIVIAL_FILE_LIMIT)

    classified = classify_task(task, files=list(files), symbols=list(symbols))
    categories = list(classified.get("categories") or ())
    domains = list(classified.get("domains") or ())
    specialized_hits = [c for c in categories if c in _SPECIALIZED_CATEGORIES]

    profile_info = select_execution_profile(
        root,
        task,
        files=files,
        symbols=symbols,
        explicit_profile=explicit_profile,
        budget_bytes=budget_bytes,
        constraints=constraints,
        source_file_count=source_file_count,
        has_checkpoint=has_store_cp,
        has_legacy_checkpoint=has_legacy_cp,
        specialized_hits=specialized_hits,
        has_flowmap=has_flowmap,
    )

    use_knowledge = bool(specialized_hits)
    use_flowmap = bool(has_flowmap or source_file_count > _TRIVIAL_FILE_LIMIT)
    use_recovery = bool(has_store_cp or has_legacy_cp)

    recommended_commands: list[str] = []
    reasons: dict[str, str] = {}
    skip_reasons: dict[str, str] = {}

    if use_recovery:
        if has_store_cp:
            recommended_commands.append(f"python3 -m integration.cli recovery status --root {root} --format text")
            reasons["recovery"] = "Agentix CheckpointStore checkpoint detected under .agentix/memory/checkpoints/."
        else:
            reasons["recovery"] = "Legacy root checkpoint.json detected; inspect directly (do not trust stale reports)."
    else:
        skip_reasons["recovery"] = "No prior checkpoint detected."

    if use_flowmap:
        recommended_commands.append(f"python3 skills/agentix-flowmap/scripts/flowmap.py status --root {root} --format text")
        reasons["flowmap"] = (
            "Existing FlowMap snapshot detected."
            if has_flowmap
            else f"Repository exceeds trivial threshold ({source_file_count} source files > {_TRIVIAL_FILE_LIMIT})."
        )
    else:
        skip_reasons["flowmap"] = f"Trivial repo ({source_file_count} source files <= {_TRIVIAL_FILE_LIMIT}) with no pre-existing map; use native file search."

    if use_knowledge:
        recommended_commands.append("python3 skills/agentix-knowledge/scripts/search.py \"<focused query>\" --metadata-only --top-k 3 --budget 2048")
        reasons["knowledge"] = f"Specialized technical domain(s) detected: {', '.join(specialized_hits)}."
    else:
        skip_reasons["knowledge"] = "No specialized domain signal detected; prefer direct implementation."

    return {
        "status": "ok",
        "repo_root": str(root),
        "execution_profile": profile_info["profile"],
        "profile_selection_mode": profile_info["selection_mode"],
        "profile_reason": profile_info["reason"],
        "workflow_stage_policy": profile_info["workflow_stage_policy"],
        "escalation_triggers": profile_info["escalation_triggers"],
        "trivial_repo": trivial_repo,
        "source_file_count": source_file_count,
        "has_flowmap": has_flowmap,
        "has_checkpoint": has_store_cp,
        "has_legacy_checkpoint": has_legacy_cp,
        "categories": categories,
        "domains": domains,
        "use_knowledge": use_knowledge,
        "use_flowmap": use_flowmap,
        "use_recovery": use_recovery,
        "reasons": reasons,
        "skip_reasons": skip_reasons,
        "recommended_commands": recommended_commands,
        "mandatory_constraints_note": "Always preserve explicit user constraints regardless of skipped components.",
    }


def _json_bytes(payload: Any) -> int:
    return utf8_bytes(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def build_preflight_bundle(
    repo_root: Path,
    task: str,
    *,
    files: list[str] | tuple[str, ...] = (),
    symbols: list[str] | tuple[str, ...] = (),
    explicit_profile: str | None = None,
    budget_bytes: int = 4096,
    compact: bool = True,
    constraints: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Assemble a single read-only preflight bundle under a strict byte budget.

    Combines adaptive activation, execution profile, FlowMap freshness, recovery
    status (when applicable), and selective reverse dependencies for explicit
    target file(s) — never serializing full dependency graphs.
    """
    if isinstance(budget_bytes, bool) or not isinstance(budget_bytes, int) or budget_bytes < 256:
        raise ValueError(f"budget_bytes must be an integer >= 256, got {budget_bytes!r}")

    root = Path(repo_root).resolve()
    advised = advise_activation(
        root,
        task,
        files=files,
        symbols=symbols,
        explicit_profile=explicit_profile,
        budget_bytes=budget_bytes,
        constraints=constraints,
    )

    bundle: dict[str, Any] = {
        "status": "ok",
        "trust": TRUST_LABEL,
        "execution_profile": advised["execution_profile"],
        "profile_reason": advised["profile_reason"],
        "use_knowledge": advised["use_knowledge"],
        "use_flowmap": advised["use_flowmap"],
        "use_recovery": advised["use_recovery"],
        "trivial_repo": advised["trivial_repo"],
        "source_file_count": advised["source_file_count"],
        "mandatory_gates": advised["workflow_stage_policy"].get("mandatory_gates", []),
        "mandatory_constraints_note": advised["mandatory_constraints_note"],
        "budget_bytes": budget_bytes,
        "compact": bool(compact),
        "omitted_items": [],
        "truncated": False,
        "bundle_bytes": 0,
    }
    if not compact:
        bundle["categories"] = advised["categories"]
        bundle["domains"] = advised["domains"]
        bundle["reasons"] = advised["reasons"]
        bundle["skip_reasons"] = advised["skip_reasons"]
        bundle["recommended_commands"] = advised["recommended_commands"]
        bundle["workflow_stage_policy"] = advised["workflow_stage_policy"]
        bundle["escalation_triggers"] = advised["escalation_triggers"]

    def _sized_bytes(payload: dict[str, Any]) -> int:
        probe = {**payload, "bundle_bytes": budget_bytes}
        return _json_bytes(probe)

    def _try_add(key: str, value: Any) -> bool:
        bundle[key] = value
        if _sized_bytes(bundle) <= budget_bytes:
            return True
        del bundle[key]
        bundle["omitted_items"].append(key)
        bundle["truncated"] = True
        return False

    # Lazy adapter import avoids circularity at module import time.
    adapter = None
    if advised["use_flowmap"] and advised["has_flowmap"]:
        from .adapter import AgentixAdapter
        adapter = AgentixAdapter(root)
        fm_stat = adapter.flowmap_status()
        fd = fm_stat.get("flowmap_freshness") or {}
        _try_add("flowmap_freshness", {
            "status": fd.get("freshness_status", fm_stat.get("status")),
            "source_freshness": fd.get("source_freshness"),
            "integrity": fd.get("generated_map_integrity"),
        })

    if advised["use_recovery"] and advised["has_checkpoint"]:
        from .recovery.recovery_engine import recovery_status
        rec = recovery_status(root)
        _try_add("recovery_status", {
            "status": rec.get("status"),
            "latest_checkpoint_id": rec.get("latest_checkpoint_id"),
            "snapshot_freshness": rec.get("snapshot_freshness"),
        })
    elif advised["has_legacy_checkpoint"]:
        _try_add("recovery_status", {
            "status": "legacy-checkpoint-present",
            "path": "checkpoint.json",
        })

    if advised["use_flowmap"] and files and adapter is not None:
        dep_summary: dict[str, dict[str, list[str]]] = {}
        for rel in list(files)[:5]:
            res = adapter.flowmap_dependencies(rel, direction="reverse")
            data = res.get("data") or {}
            if res.get("status") == "ok" and isinstance(data, dict):
                direct = list(data.get("direct") or ())[:12]
                trans = list(data.get("transitive") or ())[:12]
                dep_summary[rel] = {"direct_rev": direct, "transitive_rev": trans}
        if dep_summary:
            _try_add("reverse_dependencies", dep_summary)

    # Trim optional/verbose core fields if tight budget is exceeded; never hide overflow.
    for droppable in ("mandatory_gates", "profile_reason", "mandatory_constraints_note"):
        if _sized_bytes(bundle) <= budget_bytes:
            break
        if droppable in bundle:
            bundle["omitted_items"].append(droppable)
            bundle["truncated"] = True
            bundle.pop(droppable, None)

    bundle["bundle_bytes"] = _json_bytes(bundle)
    if bundle["bundle_bytes"] > budget_bytes:
        bundle["status"] = "insufficient-budget"
    # Recompute final serialized byte count once status settles.
    bundle["bundle_bytes"] = _json_bytes(bundle)
    return bundle


__all__ = ["advise_activation", "build_preflight_bundle"]
