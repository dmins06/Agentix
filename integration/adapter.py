"""Thin platform-independent coordination adapter over Agentix Knowledge and FlowMap engines."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from integration.contracts import (
    DEFAULT_APPROVAL_POLICY,
    INTEGRATION_VERSION,
    TRUST_LABEL,
    ApprovalPolicy,
    IntegrationError,
    make_response,
    redact_sensitive,
    safe_repo_path,
    utf8_bytes,
)

_SNAPSHOT_REL_PATH = ".agentix/snapshots/current.json"
_SYMBOL_MAP_REL_PATH = ".agentix/generated/SYMBOL_MAP.json"
_DEPENDENCY_GRAPH_REL_PATH = ".agentix/generated/DEPENDENCY_GRAPH.json"
_FILE_MAP_REL_PATH = ".agentix/FILE_MAP.json"

_VALID_KNOWLEDGE_MODES = frozenset({"metadata", "summary", "section", "full"})
_VALID_DIRECTIONS = frozenset({"forward", "reverse", "both"})
_VALID_SYNC_MODES = frozenset({"check", "dry-run", "apply"})
_VALID_LOADING_LEVELS = frozenset({"overview", "metadata", "signatures", "dependencies", "ranges", "full"})
_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_ENTRY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

_KNOWLEDGE_SIBLING_NAMES = frozenset({"common", "search", "index", "validate"})
_FLOWMAP_SIBLING_NAMES = frozenset({
    "change_detector",
    "check_freshness",
    "context_selector",
    "dependency_graph",
    "detect_drift",
    "file_fingerprint",
    "flowmap",
    "flowmap_common",
    "handoff_builder",
    "impact_analyzer",
    "state_manager",
    "symbol_mapper",
    "sync_flowmap",
})

_UNSET = object()

_FRESHNESS_STATUS_MAP = {
    "fresh": "ok",
    "stale": "stale",
    "partially-stale": "stale",
    "missing-map": "unavailable",
    "incompatible-map": "unavailable",
    "unknown": "partial",
}

_KNOWLEDGE_STATUS_MAP = {
    "ok": "ok",
    "no-results": "no-results",
    "budget-exhausted": "insufficient-budget",
}

_CONTEXT_STATUS_MAP = {
    "ok": "ok",
    "partial": "partial",
    "stale": "stale",
    "blocked": "blocked",
    "insufficient-budget": "insufficient-budget",
    "no-results": "no-results",
}


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"invalid JSON constant: {value}")


def _loads_strict(text: str) -> Any:
    """Parse JSON strictly, rejecting NaN/Infinity constants."""
    return json.loads(text, parse_constant=_reject_json_constant)


def _redact_obj(value: Any) -> Any:
    """Recursively redact sensitive string values while preserving structure."""
    if isinstance(value, str):
        return redact_sensitive(value)
    if isinstance(value, list):
        return [_redact_obj(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_obj(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _redact_obj(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _apply_test_evidence_guard(state: dict[str, Any]) -> list[str]:
    """Phase 3 QA L2 guard: downgrade contradictory test_evidence pass claims.

    Mutates ``state["test_evidence"]`` in place if contradictory and returns
    warning strings describing any downgrades performed.
    """
    warnings: list[str] = []
    ev = state.get("test_evidence")
    if not isinstance(ev, dict):
        return warnings
    ev_status = str(ev.get("status", "")).strip().lower()
    failed = ev.get("failed")
    passed = ev.get("passed")
    errors = ev.get("errors")
    failed_pos = isinstance(failed, int) and not isinstance(failed, bool) and failed > 0
    errors_pos = isinstance(errors, int) and not isinstance(errors, bool) and errors > 0
    passed_zero = isinstance(passed, int) and not isinstance(passed, bool) and passed == 0
    if ev_status == "passed" and (failed_pos or errors_pos or passed_zero):
        reason = (
            "L2 guard downgraded contradictory test_evidence from 'passed' to 'invalid' "
            f"(stale=True): passed={passed!r}, failed={failed!r}, errors={errors!r}"
        )
        ev["status"] = "invalid"
        ev["stale"] = True
        ev["freshness_status"] = "invalid"
        ev["freshness_reason"] = reason
        warnings.append(reason)
    return warnings


@contextmanager
def _scoped_sys_path(scripts_dir: Path, sibling_names: frozenset[str]) -> Iterator[None]:
    """Temporarily expose ``scripts_dir`` for sibling imports without polluting global state."""
    dir_str = str(scripts_dir.resolve())
    saved_path = list(sys.path)
    saved_modules: dict[str, Any] = {}
    for name in sibling_names:
        existing = sys.modules.get(name)
        if existing is not None:
            mod_file = getattr(existing, "__file__", None)
            if mod_file is None or Path(mod_file).resolve().parent != scripts_dir.resolve():
                saved_modules[name] = existing
                del sys.modules[name]
    if dir_str not in sys.path:
        sys.path.insert(0, dir_str)
    try:
        yield
    finally:
        sys.path[:] = saved_path
        for name in sibling_names:
            current = sys.modules.get(name)
            if current is not None:
                mod_file = getattr(current, "__file__", None)
                if mod_file is not None and Path(mod_file).resolve().parent == scripts_dir.resolve():
                    del sys.modules[name]
        sys.modules.update(saved_modules)


def _load_script_module(scripts_dir: Path, module_name: str, sibling_names: frozenset[str]) -> Any | None:
    """Safely load a Python script module from ``scripts_dir`` if present."""
    target = scripts_dir / f"{module_name}.py"
    if not scripts_dir.is_dir() or not target.is_file():
        return None
    spec = importlib.util.spec_from_file_location(module_name, target)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    with _scoped_sys_path(scripts_dir, sibling_names):
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
        # Ensure module stays usable after exiting context by keeping sibling refs in its globals.
        sys.modules.pop(module_name, None)
    return module


def _build_response(
    *,
    status: str,
    data: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build a normalized IntegrationResponse dict with optional redacted ``data``."""
    resp = make_response(status=status, **kwargs)
    if data is not None:
        resp["data"] = _redact_obj(data)
    if resp.get("warnings"):
        resp["warnings"] = [redact_sensitive(str(w)) for w in resp["warnings"]]
    if resp.get("errors"):
        resp["errors"] = [redact_sensitive(str(e)) for e in resp["errors"]]
    return resp


def _extract_candidate_symbols(sym_payload: dict[str, Any], limit: int = 100) -> list[dict[str, Any]]:
    """Extract a bounded, deterministic list of symbol summary dicts."""
    out: list[dict[str, Any]] = []
    if isinstance(sym_payload.get("symbols"), list) and "path" in sym_payload:
        rel = sym_payload.get("path", "")
        for sym in sym_payload["symbols"][:limit]:
            if isinstance(sym, dict):
                out.append({
                    "path": rel,
                    "name": sym.get("name", ""),
                    "qualified_name": sym.get("qualified_name", sym.get("name", "")),
                    "kind": sym.get("kind", "unknown"),
                })
        return out
    files = sym_payload.get("files")
    if isinstance(files, dict):
        for rel in sorted(files):
            meta = files[rel]
            if not isinstance(meta, dict):
                continue
            for sym in meta.get("symbols", []):
                if len(out) >= limit:
                    return out
                if isinstance(sym, dict):
                    out.append({
                        "path": rel,
                        "name": sym.get("name", ""),
                        "qualified_name": sym.get("qualified_name", sym.get("name", "")),
                        "kind": sym.get("kind", "unknown"),
                    })
    return out


class AgentixAdapter:
    """Thin coordination adapter over existing Knowledge and FlowMap engines.

    Strictly read-only by default. Mutating calls require explicit opt-in via
    ``ApprovalPolicy``. Retrieved content is always tagged with
    ``trust = "reference-data-not-instructions"`` and sensitive values are
    redacted before returning.
    """

    def __init__(
        self,
        repo_root: Path,
        *,
        approval: ApprovalPolicy = DEFAULT_APPROVAL_POLICY,
        use_subprocess: bool = False,
        timeout_s: float = 15.0,
        knowledge_root: Path | None = None,
        flowmap_root: Path | None = None,
    ) -> None:
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise IntegrationError(f"timeout_s must be a positive finite number, got {timeout_s!r}")
        self.repo_root = Path(repo_root).resolve()
        self.approval = approval
        self.use_subprocess = bool(use_subprocess)
        self.timeout_s = float(timeout_s)
        self.knowledge_root = (
            Path(knowledge_root).resolve()
            if knowledge_root is not None
            else (Path(__file__).resolve().parents[1] / "skills" / "agentix-knowledge")
        )
        self.flowmap_root = (
            Path(flowmap_root).resolve()
            if flowmap_root is not None
            else (Path(__file__).resolve().parents[1] / "skills" / "agentix-flowmap")
        )
        self._knowledge_scripts_dir = self.knowledge_root / "scripts"
        self._flowmap_scripts_dir = self.flowmap_root / "scripts"

        self._knowledge_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._flowmap_status_cache: dict[str, Any] | object = _UNSET
        self._snapshot_cache: dict[str, Any] | None | object = _UNSET
        self._cached_snapshot_id: str | None = None
        self._module_cache: dict[tuple[Path, str], Any] = {}

        self.stats: dict[str, int] = {
            "knowledge_calls": 0,
            "flowmap_calls": 0,
            "cache_hits": 0,
            "duplicate_queries_prevented": 0,
            "cache_invalidations": 0,
            "subprocesses_run": 0,
        }

    def clear_cache(self) -> None:
        """Clear per-instance cached status, snapshot, and knowledge search results."""
        self._knowledge_cache.clear()
        self._flowmap_status_cache = _UNSET
        self._snapshot_cache = _UNSET
        self._cached_snapshot_id = None

    def invalidate_if_snapshot_changed(self, current_snapshot_id: str | None) -> bool:
        """Invalidate cached context if the active source snapshot ID changed."""
        if current_snapshot_id == self._cached_snapshot_id:
            return False
        had_cached = bool(self._knowledge_cache) or self._flowmap_status_cache is not _UNSET
        self._knowledge_cache.clear()
        self._flowmap_status_cache = _UNSET
        self._snapshot_cache = _UNSET
        self._cached_snapshot_id = current_snapshot_id
        if had_cached:
            self.stats["cache_invalidations"] += 1
        return had_cached

    def _current_snapshot_id(self) -> str | None:
        snap = self._read_optional_json(_SNAPSHOT_REL_PATH)
        sid = snap.get("source_snapshot_id") if isinstance(snap, dict) else None
        return str(sid) if isinstance(sid, str) and sid else None

    def _permission_scope(self) -> tuple[bool, ...]:
        ap = self.approval
        return (
            ap.allow_map_writes,
            ap.allow_handoff_writes,
            ap.allow_git_mutations,
            ap.allow_global_skill_writes,
            ap.allow_package_installs,
            ap.allow_external_network,
            ap.allow_shell_exec,
        )

    def _provenance(self, engine: str, source_ref: str, **extra: Any) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "engine": engine,
            "source_ref": source_ref,
            "mode": "subprocess" if self.use_subprocess else "in-process",
            "trust": TRUST_LABEL,
        }
        entry.update(extra)
        return entry

    def _import_knowledge(self, module_name: str) -> Any | None:
        key = (self._knowledge_scripts_dir.resolve(), module_name)
        if key in self._module_cache:
            return self._module_cache[key]
        mod = _load_script_module(self._knowledge_scripts_dir, module_name, _KNOWLEDGE_SIBLING_NAMES)
        if mod is not None:
            self._module_cache[key] = mod
        return mod

    def _import_flowmap(self, module_name: str) -> Any | None:
        key = (self._flowmap_scripts_dir.resolve(), module_name)
        if key in self._module_cache:
            return self._module_cache[key]
        mod = _load_script_module(self._flowmap_scripts_dir, module_name, _FLOWMAP_SIBLING_NAMES)
        if mod is not None:
            self._module_cache[key] = mod
        return mod

    def _flowmap_unavailable(self, action: str, detail: str | None = None) -> dict[str, Any]:
        msg = detail or f"FlowMap engine unavailable at {self._flowmap_scripts_dir}"
        return _build_response(
            status="unavailable",
            flowmap_freshness={"freshness_status": "unavailable"},
            errors=[msg],
            provenance=[self._provenance("flowmap", action, available=False)],
        )

    def _knowledge_unavailable(self, action: str, detail: str | None = None) -> dict[str, Any]:
        msg = detail or f"Knowledge engine unavailable at {self._knowledge_scripts_dir}"
        return _build_response(
            status="unavailable",
            errors=[msg],
            provenance=[self._provenance("knowledge", action, available=False)],
        )

    def _read_optional_json(self, rel_path: str) -> dict[str, Any] | None:
        try:
            _, path = safe_repo_path(self.repo_root, rel_path, must_exist=True)
            if not path.is_file():
                return None
            data = _loads_strict(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (IntegrationError, OSError, UnicodeDecodeError, ValueError):
            return None

    def _get_snapshot(self) -> dict[str, Any] | None:
        if self._snapshot_cache is not _UNSET:
            self.stats["cache_hits"] += 1
            return copy.deepcopy(self._snapshot_cache)  # type: ignore[arg-type]
        snap = self._read_optional_json(_SNAPSHOT_REL_PATH)
        self._snapshot_cache = snap
        return copy.deepcopy(snap)

    def _run_subprocess_json(self, argv: list[str]) -> tuple[dict[str, Any] | None, str | None]:
        """Execute a script with shell=False and parse strict JSON stdout."""
        self.stats["subprocesses_run"] += 1
        try:
            proc = subprocess.run(
                argv,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, f"subprocess timed out after {self.timeout_s}s: {Path(argv[1]).name}"
        except OSError as exc:
            return None, f"subprocess execution failed: {redact_sensitive(str(exc))}"

        if proc.returncode != 0:
            err_detail = (proc.stderr or proc.stdout or "").strip()
            snippet = redact_sensitive(err_detail[:400]) if err_detail else f"exit code {proc.returncode}"
            return None, f"subprocess failed (rc={proc.returncode}): {snippet}"

        try:
            parsed = _loads_strict(proc.stdout)
        except (ValueError, json.JSONDecodeError) as exc:
            return None, f"malformed JSON from subprocess {Path(argv[1]).name}: {exc}"

        if not isinstance(parsed, dict):
            return None, f"expected JSON object from subprocess {Path(argv[1]).name}, got {type(parsed).__name__}"

        return parsed, None

    def _flowmap_script_path(self, script_name: str = "flowmap.py") -> Path | None:
        path = self._flowmap_scripts_dir / script_name
        return path if self._flowmap_scripts_dir.is_dir() and path.is_file() else None

    def _knowledge_script_path(self, script_name: str = "search.py") -> Path | None:
        path = self._knowledge_scripts_dir / script_name
        return path if self._knowledge_scripts_dir.is_dir() and path.is_file() else None

    def _validate_rel_file(self, rel_file: str) -> tuple[str | None, str | None]:
        try:
            norm, _ = safe_repo_path(self.repo_root, rel_file)
            return norm, None
        except IntegrationError as exc:
            return None, str(exc)

    # ------------------------------------------------------------------
    # Knowledge Engine methods
    # ------------------------------------------------------------------

    def knowledge_search(
        self,
        query: str,
        *,
        domain: str | None = None,
        tags: tuple[str, ...] | list[str] = (),
        versions: tuple[str, ...] | list[str] = (),
        top_k: int = 5,
        mode: str = "summary",
        section: str | None = None,
        budget: int = 4096,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Search the local Knowledge Engine with snapshot-aware per-instance caching."""
        if not isinstance(query, str) or not query.strip():
            return _build_response(
                status="error",
                knowledge_queries=[],
                errors=["query must be a nonempty string"],
                provenance=[self._provenance("knowledge", "search")],
            )
        if mode not in _VALID_KNOWLEDGE_MODES:
            return _build_response(
                status="error",
                knowledge_queries=[query],
                errors=[f"invalid retrieval mode: {mode!r}"],
                provenance=[self._provenance("knowledge", "search")],
            )

        snapshot_id = self._current_snapshot_id()
        if snapshot_id != self._cached_snapshot_id:
            self.invalidate_if_snapshot_changed(snapshot_id)

        tags_t = tuple(sorted(set(str(t) for t in tags)))
        versions_t = tuple(sorted(set(str(v) for v in versions)))
        cache_key = (
            str(self.repo_root),
            snapshot_id,
            task_id,
            budget,
            query,
            domain,
            tags_t,
            versions_t,
            mode,
            section,
            top_k,
            INTEGRATION_VERSION,
            self._permission_scope(),
        )
        if cache_key in self._knowledge_cache:
            self.stats["cache_hits"] += 1
            self.stats["duplicate_queries_prevented"] += 1
            return copy.deepcopy(self._knowledge_cache[cache_key])

        search_py = self._knowledge_script_path("search.py")
        if search_py is None or not self.knowledge_root.is_dir():
            return self._knowledge_unavailable("search")
        if not (self.knowledge_root / "catalog.json").is_file():
            return self._knowledge_unavailable(
                "search",
                f"knowledge catalog not found: {self.knowledge_root / 'catalog.json'}",
            )

        self.stats["knowledge_calls"] += 1
        payload: dict[str, Any] | None = None
        error_msg: str | None = None

        if self.use_subprocess:
            argv = [
                sys.executable,
                str(search_py),
                query,
                "--root",
                str(self.knowledge_root),
                "--top-k",
                str(top_k),
                "--budget",
                str(budget),
                "--format",
                "json",
            ]
            if domain is not None:
                argv.extend(["--domain", domain])
            for tag in tags_t:
                argv.extend(["--tag", tag])
            for ver in versions_t:
                argv.extend(["--version", ver])
            if mode == "metadata":
                argv.append("--metadata-only")
            elif mode == "summary":
                argv.append("--summary")
            elif mode == "section":
                argv.extend(["--section", section or ""])
            elif mode == "full":
                argv.append("--full")
            payload, error_msg = self._run_subprocess_json(argv)
        else:
            try:
                search_mod = self._import_knowledge("search")
                if search_mod is None:
                    return self._knowledge_unavailable("search")
                payload, _ = search_mod.search(
                    self.knowledge_root,
                    query,
                    domain=domain,
                    tags=tags_t,
                    versions=versions_t,
                    top_k=top_k,
                    mode=mode,
                    section=section,
                    budget=budget,
                    output_format="json",
                )
            except Exception as exc:
                error_msg = f"knowledge search error: {redact_sensitive(str(exc))}"

        if error_msg is not None or not isinstance(payload, dict):
            return _build_response(
                status="error",
                knowledge_queries=[query],
                errors=[error_msg or "invalid knowledge search response"],
                provenance=[self._provenance("knowledge", "search")],
            )

        raw_status = payload.get("status")
        results = payload.get("results")
        if raw_status not in _KNOWLEDGE_STATUS_MAP or not isinstance(results, list):
            return _build_response(
                status="error",
                knowledge_queries=[query],
                errors=[f"malformed knowledge search payload status={raw_status!r}"],
                provenance=[self._provenance("knowledge", "search")],
            )

        status = _KNOWLEDGE_STATUS_MAP[raw_status]
        redacted_payload = _redact_obj(payload)
        redacted_results: list[dict[str, Any]] = []
        provenance = [self._provenance("knowledge", "catalog.json", query=query)]
        for row in redacted_payload.get("results", []):
            if isinstance(row, dict):
                row_copy = dict(row)
                row_copy["trust"] = TRUST_LABEL
                redacted_results.append(row_copy)
                provenance.append({
                    "engine": "knowledge",
                    "source_type": "knowledge",
                    "source_ref": row_copy.get("path", ""),
                    "entry_id": row_copy.get("id", ""),
                    "verification_status": row_copy.get("verification_status", "unknown"),
                    "last_verified": row_copy.get("last_verified"),
                    "trust": TRUST_LABEL,
                })
        redacted_payload["results"] = redacted_results
        redacted_payload["trust"] = TRUST_LABEL

        warnings: list[str] = []
        if status == "insufficient-budget":
            warnings.append("knowledge results omitted because budget was insufficient")

        response = _build_response(
            status=status,
            knowledge_queries=[query],
            knowledge_results=redacted_results,
            context_allocation={
                "budget_bytes": redacted_payload.get("budget_bytes", budget),
                "output_bytes": redacted_payload.get("output_bytes", 0),
                "estimated_tokens": redacted_payload.get("estimated_tokens", 0),
                "unit": "bytes",
            },
            warnings=warnings,
            provenance=provenance,
            data=redacted_payload,
        )
        self._knowledge_cache[cache_key] = copy.deepcopy(response)
        return response

    def knowledge_get(
        self,
        entry_id: str,
        *,
        mode: str = "summary",
        section: str | None = None,
        budget: int = 4096,
    ) -> dict[str, Any]:
        """Safely retrieve a single knowledge entry by ID from catalog metadata."""
        if not isinstance(entry_id, str) or not _ENTRY_ID_RE.fullmatch(entry_id) or ".." in entry_id:
            return _build_response(
                status="error",
                errors=[f"invalid knowledge entry_id: {entry_id!r}"],
                provenance=[self._provenance("knowledge", "catalog.json")],
            )
        if mode not in _VALID_KNOWLEDGE_MODES:
            return _build_response(
                status="error",
                errors=[f"invalid retrieval mode: {mode!r}"],
                provenance=[self._provenance("knowledge", "catalog.json")],
            )
        if mode == "section" and (not isinstance(section, str) or not _SLUG_RE.fullmatch(section)):
            return _build_response(
                status="error",
                errors=["section must be a lowercase heading slug"],
                provenance=[self._provenance("knowledge", "catalog.json")],
            )
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
            return _build_response(
                status="error",
                errors=[f"budget must be a positive integer, got {budget!r}"],
                provenance=[self._provenance("knowledge", "catalog.json")],
            )

        search_py = self._knowledge_script_path("search.py")
        common_py = self._knowledge_script_path("common.py")
        if search_py is None or common_py is None or not self.knowledge_root.is_dir():
            return self._knowledge_unavailable("get")
        if not (self.knowledge_root / "catalog.json").is_file():
            return self._knowledge_unavailable(
                "get",
                f"knowledge catalog not found: {self.knowledge_root / 'catalog.json'}",
            )

        self.stats["knowledge_calls"] += 1
        try:
            search_mod = self._import_knowledge("search")
            common_mod = self._import_knowledge("common")
            if search_mod is None or common_mod is None:
                return self._knowledge_unavailable("get")
            catalog = search_mod.load_catalog(self.knowledge_root)
        except Exception as exc:
            return _build_response(
                status="error",
                errors=[f"failed to load knowledge catalog: {redact_sensitive(str(exc))}"],
                provenance=[self._provenance("knowledge", "catalog.json")],
            )

        entry = next((item for item in catalog.get("entries", []) if item.get("id") == entry_id), None)
        if entry is None:
            return _build_response(
                status="no-results",
                warnings=[f"knowledge entry not found: {entry_id}"],
                provenance=[self._provenance("knowledge", "catalog.json", entry_id=entry_id)],
            )

        try:
            norm_path, target_path = safe_repo_path(self.knowledge_root, entry["path"], must_exist=True)
        except IntegrationError as exc:
            return _build_response(
                status="error",
                errors=[f"unsafe knowledge entry path: {exc}"],
                provenance=[self._provenance("knowledge", "catalog.json", entry_id=entry_id)],
            )

        if mode == "section" and section not in entry.get("sections", []):
            return _build_response(
                status="no-results",
                warnings=[f"section {section!r} unavailable in entry {entry_id!r}"],
                provenance=[self._provenance("knowledge", norm_path, entry_id=entry_id)],
            )

        record = {k: v for k, v in entry.items() if k not in {"summary", "content_sha256"}}
        record["path"] = norm_path
        if mode == "summary":
            record["summary"] = entry["summary"]
        elif mode in {"section", "full"}:
            try:
                raw_text = target_path.read_text(encoding="utf-8")
                if common_mod.digest(raw_text) != entry["content_sha256"]:
                    return _build_response(
                        status="stale",
                        errors=[f"stale knowledge entry digest for {entry_id!r}; run index.py"],
                        provenance=[self._provenance("knowledge", norm_path, entry_id=entry_id)],
                    )
                _, body, parts = common_mod.parse_entry(raw_text)
                record["content"] = body if mode == "full" else parts[section]
                if mode == "section":
                    record["section"] = section
            except Exception as exc:
                return _build_response(
                    status="error",
                    errors=[f"failed to read knowledge entry {entry_id!r}: {redact_sensitive(str(exc))}"],
                    provenance=[self._provenance("knowledge", norm_path, entry_id=entry_id)],
                )

        record = _redact_obj(record)
        record["trust"] = TRUST_LABEL
        serialized = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)
        size_bytes = utf8_bytes(serialized)
        if size_bytes > budget:
            return _build_response(
                status="insufficient-budget",
                context_allocation={"budget_bytes": budget, "required_bytes": size_bytes, "unit": "bytes"},
                warnings=[f"knowledge entry {entry_id!r} requires {size_bytes} bytes > budget {budget}"],
                provenance=[self._provenance("knowledge", norm_path, entry_id=entry_id)],
            )

        return _build_response(
            status="ok",
            knowledge_results=[record],
            context_allocation={"budget_bytes": budget, "output_bytes": size_bytes, "unit": "bytes"},
            provenance=[{
                "engine": "knowledge",
                "source_type": "knowledge",
                "source_ref": norm_path,
                "entry_id": entry_id,
                "verification_status": record.get("verification_status", "unknown"),
                "last_verified": record.get("last_verified"),
                "trust": TRUST_LABEL,
            }],
            data=record,
        )

    # ------------------------------------------------------------------
    # FlowMap Engine methods
    # ------------------------------------------------------------------

    def flowmap_status(self) -> dict[str, Any]:
        """Check FlowMap freshness (cached per instance)."""
        if self._flowmap_status_cache is not _UNSET:
            self.stats["cache_hits"] += 1
            return copy.deepcopy(self._flowmap_status_cache)  # type: ignore[arg-type]

        if self.use_subprocess:
            flowmap_py = self._flowmap_script_path("flowmap.py")
            if flowmap_py is None:
                return self._flowmap_unavailable("status")
            self.stats["flowmap_calls"] += 1
            payload, err = self._run_subprocess_json(
                [sys.executable, str(flowmap_py), "status", "--root", str(self.repo_root), "--format", "json"]
            )
            if err is not None or not isinstance(payload, dict):
                return _build_response(
                    status="error",
                    errors=[err or "invalid flowmap status response"],
                    provenance=[self._provenance("flowmap", "status")],
                )
        else:
            if self._flowmap_script_path("check_freshness.py") is None:
                return self._flowmap_unavailable("status")
            self.stats["flowmap_calls"] += 1
            try:
                fresh_mod = self._import_flowmap("check_freshness")
                if fresh_mod is None:
                    return self._flowmap_unavailable("status")
                payload = fresh_mod.check_freshness(self.repo_root)
            except Exception as exc:
                return _build_response(
                    status="error",
                    errors=[f"flowmap status error: {redact_sensitive(str(exc))}"],
                    provenance=[self._provenance("flowmap", "status")],
                )

        if not isinstance(payload, dict) or "freshness_status" not in payload:
            return _build_response(
                status="error",
                errors=["malformed flowmap status payload: missing freshness_status"],
                provenance=[self._provenance("flowmap", "status")],
            )

        raw_fresh = str(payload["freshness_status"])
        warnings: list[str] = []
        if raw_fresh in _FRESHNESS_STATUS_MAP:
            status = _FRESHNESS_STATUS_MAP[raw_fresh]
        else:
            status = "partial"
            warnings.append(f"unrecognized flowmap freshness_status: {raw_fresh!r}")

        redacted = _redact_obj(payload)
        redacted["freshness_status"] = raw_fresh
        response = _build_response(
            status=status,
            flowmap_freshness=redacted,
            warnings=warnings,
            provenance=[self._provenance("flowmap", "status", freshness_status=raw_fresh)],
            data=redacted,
        )
        self._flowmap_status_cache = copy.deepcopy(response)
        return response

    def flowmap_changes(self) -> dict[str, Any]:
        """Detect repository changes via Git and/or FlowMap snapshot comparison."""
        if self.use_subprocess:
            flowmap_py = self._flowmap_script_path("flowmap.py")
            if flowmap_py is None:
                return self._flowmap_unavailable("changes")
            self.stats["flowmap_calls"] += 1
            payload, err = self._run_subprocess_json(
                [sys.executable, str(flowmap_py), "changes", "--root", str(self.repo_root), "--format", "json"]
            )
            if err is not None or not isinstance(payload, dict):
                return _build_response(
                    status="error",
                    errors=[err or "invalid flowmap changes response"],
                    provenance=[self._provenance("flowmap", "changes")],
                )
        else:
            if self._flowmap_script_path("change_detector.py") is None:
                return self._flowmap_unavailable("changes")
            self.stats["flowmap_calls"] += 1
            try:
                chg_mod = self._import_flowmap("change_detector")
                if chg_mod is None:
                    return self._flowmap_unavailable("changes")
                prev = self._get_snapshot()
                payload = chg_mod.detect_changes(self.repo_root, previous_snapshot=prev)
            except Exception as exc:
                return _build_response(
                    status="error",
                    errors=[f"flowmap changes error: {redact_sensitive(str(exc))}"],
                    provenance=[self._provenance("flowmap", "changes")],
                )

        redacted = _redact_obj(payload)
        candidates = sorted(
            {
                str(p)
                for p in list(redacted.get("changed_paths", [])) + list(redacted.get("deleted_paths", []))
                if isinstance(p, str) and p
            }
        )
        return _build_response(
            status="ok",
            candidate_files=candidates,
            provenance=[self._provenance("flowmap", "changes", mode=redacted.get("mode", "unknown"))],
            data=redacted,
        )

    def flowmap_symbols(self, rel_file: str | None = None) -> dict[str, Any]:
        """Extract symbols for the repository or a validated single relative file."""
        norm_file: str | None = None
        if rel_file is not None:
            norm_file, err = self._validate_rel_file(rel_file)
            if err is not None:
                return _build_response(
                    status="error",
                    errors=[err],
                    provenance=[self._provenance("flowmap", "symbols")],
                )

        if self.use_subprocess:
            flowmap_py = self._flowmap_script_path("flowmap.py")
            if flowmap_py is None:
                return self._flowmap_unavailable("symbols")
            self.stats["flowmap_calls"] += 1
            argv = [sys.executable, str(flowmap_py), "symbols", "--root", str(self.repo_root), "--format", "json"]
            if norm_file is not None:
                argv.extend(["--file", norm_file])
            payload, err = self._run_subprocess_json(argv)
            if err is not None or not isinstance(payload, dict):
                return _build_response(
                    status="error",
                    errors=[err or "invalid flowmap symbols response"],
                    provenance=[self._provenance("flowmap", "symbols")],
                )
        else:
            if self._flowmap_script_path("symbol_mapper.py") is None or self._flowmap_script_path("file_fingerprint.py") is None:
                return self._flowmap_unavailable("symbols")
            self.stats["flowmap_calls"] += 1
            try:
                fp_mod = self._import_flowmap("file_fingerprint")
                sym_mod = self._import_flowmap("symbol_mapper")
                if fp_mod is None or sym_mod is None:
                    return self._flowmap_unavailable("symbols")
                scan = fp_mod.scan_repository(self.repo_root)
                if norm_file is not None:
                    py_paths = [p for p, m in scan["fingerprints"].items() if m.get("language") == "python"]
                    idx = sym_mod.build_module_index(py_paths)
                    payload = sym_mod.analyze_file(self.repo_root, norm_file, module_index=idx)
                else:
                    payload = sym_mod.map_symbols(self.repo_root, scan["fingerprints"])
            except Exception as exc:
                return _build_response(
                    status="error",
                    errors=[f"flowmap symbols error: {redact_sensitive(str(exc))}"],
                    provenance=[self._provenance("flowmap", "symbols")],
                )

        redacted = _redact_obj(payload)
        cand_files = [norm_file] if norm_file is not None else sorted(redacted.get("files", {}).keys())
        return _build_response(
            status="ok",
            candidate_files=cand_files,
            candidate_symbols=_extract_candidate_symbols(redacted),
            provenance=[self._provenance("flowmap", norm_file or "symbols")],
            data=redacted,
        )

    def flowmap_dependencies(self, rel_file: str | None = None, *, direction: str = "both") -> dict[str, Any]:
        """Inspect repository or single-file dependencies via FlowMap."""
        if direction not in _VALID_DIRECTIONS:
            return _build_response(
                status="error",
                errors=[f"invalid direction {direction!r}; expected one of {sorted(_VALID_DIRECTIONS)}"],
                provenance=[self._provenance("flowmap", "dependencies")],
            )
        norm_file: str | None = None
        if rel_file is not None:
            norm_file, err = self._validate_rel_file(rel_file)
            if err is not None:
                return _build_response(
                    status="error",
                    errors=[err],
                    provenance=[self._provenance("flowmap", "dependencies")],
                )

        if self.use_subprocess:
            flowmap_py = self._flowmap_script_path("flowmap.py")
            if flowmap_py is None:
                return self._flowmap_unavailable("dependencies")
            self.stats["flowmap_calls"] += 1
            argv = [
                sys.executable,
                str(flowmap_py),
                "dependencies",
                "--root",
                str(self.repo_root),
                "--direction",
                direction,
                "--format",
                "json",
            ]
            if norm_file is not None:
                argv.extend(["--file", norm_file])
            payload, err = self._run_subprocess_json(argv)
            if err is not None or not isinstance(payload, dict):
                return _build_response(
                    status="error",
                    errors=[err or "invalid flowmap dependencies response"],
                    provenance=[self._provenance("flowmap", "dependencies")],
                )
        else:
            if (
                self._flowmap_script_path("dependency_graph.py") is None
                or self._flowmap_script_path("symbol_mapper.py") is None
                or self._flowmap_script_path("file_fingerprint.py") is None
            ):
                return self._flowmap_unavailable("dependencies")
            self.stats["flowmap_calls"] += 1
            try:
                dep_mod = self._import_flowmap("dependency_graph")
                sym_mod = self._import_flowmap("symbol_mapper")
                fp_mod = self._import_flowmap("file_fingerprint")
                if dep_mod is None or sym_mod is None or fp_mod is None:
                    return self._flowmap_unavailable("dependencies")
                graph = self._read_optional_json(_DEPENDENCY_GRAPH_REL_PATH)
                if graph is None:
                    sym = self._read_optional_json(_SYMBOL_MAP_REL_PATH)
                    fmap = self._read_optional_json(_FILE_MAP_REL_PATH)
                    if sym is None:
                        scan = fp_mod.scan_repository(self.repo_root)
                        sym = sym_mod.map_symbols(self.repo_root, scan["fingerprints"])
                    graph = dep_mod.build_dependency_graph(sym, file_map=fmap)
                if norm_file is not None:
                    if direction == "forward":
                        payload = {
                            "node": norm_file,
                            "direction": "forward",
                            "direct": dep_mod.direct_dependencies(graph, norm_file),
                            "transitive": dep_mod.transitive_dependencies(graph, norm_file, direction="forward"),
                        }
                    elif direction == "reverse":
                        payload = {
                            "node": norm_file,
                            "direction": "reverse",
                            "direct": dep_mod.reverse_dependencies(graph, norm_file),
                            "transitive": dep_mod.transitive_dependencies(graph, norm_file, direction="reverse"),
                        }
                    else:
                        payload = {
                            "node": norm_file,
                            "direction": "both",
                            "forward": dep_mod.transitive_dependencies(graph, norm_file, direction="forward"),
                            "reverse": dep_mod.transitive_dependencies(graph, norm_file, direction="reverse"),
                        }
                else:
                    payload = graph
            except Exception as exc:
                return _build_response(
                    status="error",
                    errors=[f"flowmap dependencies error: {redact_sensitive(str(exc))}"],
                    provenance=[self._provenance("flowmap", "dependencies")],
                )

        redacted = _redact_obj(payload)
        cand_files = [norm_file] if norm_file is not None else sorted(redacted.get("nodes", {}).keys())
        return _build_response(
            status="ok",
            candidate_files=cand_files,
            provenance=[self._provenance("flowmap", norm_file or "dependencies", direction=direction)],
            data=redacted,
        )

    def flowmap_impact(self) -> dict[str, Any]:
        """Analyze change impact and candidate tests via FlowMap."""
        if self.use_subprocess:
            flowmap_py = self._flowmap_script_path("flowmap.py")
            if flowmap_py is None:
                return self._flowmap_unavailable("impact")
            self.stats["flowmap_calls"] += 1
            payload, err = self._run_subprocess_json(
                [sys.executable, str(flowmap_py), "impact", "--root", str(self.repo_root), "--format", "json"]
            )
            if err is not None or not isinstance(payload, dict):
                return _build_response(
                    status="error",
                    errors=[err or "invalid flowmap impact response"],
                    provenance=[self._provenance("flowmap", "impact")],
                )
        else:
            required = ("change_detector.py", "symbol_mapper.py", "dependency_graph.py", "impact_analyzer.py")
            if any(self._flowmap_script_path(name) is None for name in required):
                return self._flowmap_unavailable("impact")
            self.stats["flowmap_calls"] += 1
            try:
                chg_mod = self._import_flowmap("change_detector")
                sym_mod = self._import_flowmap("symbol_mapper")
                dep_mod = self._import_flowmap("dependency_graph")
                imp_mod = self._import_flowmap("impact_analyzer")
                if chg_mod is None or sym_mod is None or dep_mod is None or imp_mod is None:
                    return self._flowmap_unavailable("impact")
                prev_snap = self._get_snapshot()
                prev_sym = self._read_optional_json(_SYMBOL_MAP_REL_PATH)
                fmap = self._read_optional_json(_FILE_MAP_REL_PATH)
                changes = chg_mod.detect_changes(self.repo_root, previous_snapshot=prev_snap)
                curr_sym = sym_mod.map_symbols(
                    self.repo_root,
                    changes["fingerprints"],
                    source_snapshot_id=changes["source_snapshot_id"],
                )
                graph = dep_mod.build_dependency_graph(
                    curr_sym,
                    file_map=fmap,
                    source_snapshot_id=changes["source_snapshot_id"],
                )
                payload = imp_mod.analyze_impact(
                    prev_sym,
                    curr_sym,
                    graph,
                    changes,
                    previous_file_map=fmap,
                    current_file_map=fmap,
                )
            except Exception as exc:
                return _build_response(
                    status="error",
                    errors=[f"flowmap impact error: {redact_sensitive(str(exc))}"],
                    provenance=[self._provenance("flowmap", "impact")],
                )

        redacted = _redact_obj(payload)
        cand_files: set[str] = set()
        for key in ("changed_files", "candidate_tests", "candidate_docs"):
            vals = redacted.get(key)
            if isinstance(vals, list):
                for item in vals:
                    if isinstance(item, str) and item:
                        cand_files.add(item)
                    elif isinstance(item, dict) and isinstance(item.get("path"), str):
                        cand_files.add(item["path"])
        return _build_response(
            status="ok",
            candidate_files=sorted(cand_files),
            impact_analysis=redacted,
            provenance=[self._provenance("flowmap", "impact")],
            data=redacted,
        )

    def flowmap_drift(self) -> dict[str, Any]:
        """Detect drift between human-authored maps and static repository evidence."""
        if self.use_subprocess:
            flowmap_py = self._flowmap_script_path("flowmap.py")
            if flowmap_py is None:
                return self._flowmap_unavailable("drift")
            self.stats["flowmap_calls"] += 1
            payload, err = self._run_subprocess_json(
                [sys.executable, str(flowmap_py), "drift", "--root", str(self.repo_root), "--format", "json"]
            )
            if err is not None or not isinstance(payload, dict):
                return _build_response(
                    status="error",
                    errors=[err or "invalid flowmap drift response"],
                    provenance=[self._provenance("flowmap", "drift")],
                )
        else:
            if self._flowmap_script_path("detect_drift.py") is None:
                return self._flowmap_unavailable("drift")
            self.stats["flowmap_calls"] += 1
            try:
                drift_mod = self._import_flowmap("detect_drift")
                if drift_mod is None:
                    return self._flowmap_unavailable("drift")
                payload = drift_mod.detect_drift(self.repo_root, snapshot=self._get_snapshot())
            except Exception as exc:
                return _build_response(
                    status="error",
                    errors=[f"flowmap drift error: {redact_sensitive(str(exc))}"],
                    provenance=[self._provenance("flowmap", "drift")],
                )

        redacted = _redact_obj(payload)
        warnings: list[str] = []
        summary = redacted.get("summary")
        if isinstance(summary, dict):
            by_sev = summary.get("by_severity")
            if isinstance(by_sev, dict) and by_sev.get("error", 0) > 0:
                warnings.append(f"drift detected {by_sev['error']} error-severity finding(s)")
        return _build_response(
            status="ok",
            warnings=warnings,
            provenance=[self._provenance("flowmap", "drift")],
            data=redacted,
        )

    def flowmap_state(self) -> dict[str, Any]:
        """Load project state with Phase 3 QA L2 guard on contradictory test_evidence."""
        if self.use_subprocess:
            state_py = self._flowmap_script_path("state_manager.py")
            if state_py is None:
                return self._flowmap_unavailable("state")
            self.stats["flowmap_calls"] += 1
            payload, err = self._run_subprocess_json(
                [sys.executable, str(state_py), "--root", str(self.repo_root), "--format", "json"]
            )
            if err is not None or not isinstance(payload, dict):
                return _build_response(
                    status="error",
                    errors=[err or "invalid flowmap state response"],
                    provenance=[self._provenance("flowmap", "state")],
                )
        else:
            if self._flowmap_script_path("state_manager.py") is None:
                return self._flowmap_unavailable("state")
            self.stats["flowmap_calls"] += 1
            try:
                state_mod = self._import_flowmap("state_manager")
                if state_mod is None:
                    return self._flowmap_unavailable("state")
                fresh_resp = self.flowmap_status()
                fresh_dict = fresh_resp.get("flowmap_freshness") or None
                payload = state_mod.load_project_state(
                    self.repo_root,
                    snapshot=self._get_snapshot(),
                    freshness=fresh_dict,
                )
            except Exception as exc:
                return _build_response(
                    status="error",
                    errors=[f"flowmap state error: {redact_sensitive(str(exc))}"],
                    provenance=[self._provenance("flowmap", "state")],
                )

        if not isinstance(payload, dict):
            return _build_response(
                status="error",
                errors=["malformed flowmap state payload"],
                provenance=[self._provenance("flowmap", "state")],
            )

        state_copy = copy.deepcopy(payload)
        guard_warnings = _apply_test_evidence_guard(state_copy)
        redacted = _redact_obj(state_copy)
        status = "partial" if guard_warnings else "ok"
        return _build_response(
            status=status,
            project_context=redacted,
            warnings=guard_warnings,
            provenance=[self._provenance("flowmap", ".agentix/STATE.json")],
            data=redacted,
        )

    def flowmap_context(
        self,
        task: str,
        *,
        explicit_files: tuple[str, ...] | list[str] = (),
        explicit_symbols: tuple[str, ...] | list[str] = (),
        budget_bytes: int = 4096,
        reserve_output_bytes: int = 0,
        require_fresh: bool = False,
        loading_level: str = "signatures",
    ) -> dict[str, Any]:
        """Select bounded, provenance-tagged task context via FlowMap."""
        if not isinstance(task, str) or not task.strip():
            return _build_response(
                status="error",
                errors=["task must be a nonempty string"],
                provenance=[self._provenance("flowmap", "context")],
            )
        if loading_level not in _VALID_LOADING_LEVELS:
            return _build_response(
                status="error",
                errors=[f"invalid loading_level: {loading_level!r}"],
                provenance=[self._provenance("flowmap", "context")],
            )
        if isinstance(budget_bytes, bool) or not isinstance(budget_bytes, int) or budget_bytes < 0:
            return _build_response(
                status="error",
                errors=[f"budget_bytes must be a non-negative integer, got {budget_bytes!r}"],
                provenance=[self._provenance("flowmap", "context")],
            )
        if isinstance(reserve_output_bytes, bool) or not isinstance(reserve_output_bytes, int) or reserve_output_bytes < 0:
            return _build_response(
                status="error",
                errors=[f"reserve_output_bytes must be a non-negative integer, got {reserve_output_bytes!r}"],
                provenance=[self._provenance("flowmap", "context")],
            )

        norm_files: list[str] = []
        for rel in explicit_files:
            norm, err = self._validate_rel_file(rel)
            if err is not None or norm is None:
                return _build_response(
                    status="error",
                    errors=[err or f"invalid path: {rel!r}"],
                    provenance=[self._provenance("flowmap", "context")],
                )
            norm_files.append(norm)

        if self.use_subprocess:
            flowmap_py = self._flowmap_script_path("flowmap.py")
            if flowmap_py is None:
                return self._flowmap_unavailable("context")
            self.stats["flowmap_calls"] += 1
            argv = [
                sys.executable,
                str(flowmap_py),
                "context",
                "--root",
                str(self.repo_root),
                "--task",
                task,
                "--budget",
                str(budget_bytes),
                "--reserve-output",
                str(reserve_output_bytes),
                "--level",
                loading_level,
                "--format",
                "json",
            ]
            for nf in norm_files:
                argv.extend(["--file", nf])
            for sym in explicit_symbols:
                argv.extend(["--symbol", sym])
            if require_fresh:
                argv.append("--require-fresh")
            payload, err = self._run_subprocess_json(argv)
            if err is not None or not isinstance(payload, dict):
                return _build_response(
                    status="error",
                    errors=[err or "invalid flowmap context response"],
                    provenance=[self._provenance("flowmap", "context")],
                )
            guard_warnings: list[str] = []
        else:
            if (
                self._flowmap_script_path("context_selector.py") is None
                or self._flowmap_script_path("state_manager.py") is None
            ):
                return self._flowmap_unavailable("context")
            self.stats["flowmap_calls"] += 1
            try:
                ctx_mod = self._import_flowmap("context_selector")
                state_mod = self._import_flowmap("state_manager")
                if ctx_mod is None or state_mod is None:
                    return self._flowmap_unavailable("context")
                snap = self._get_snapshot()
                fresh_resp = self.flowmap_status()
                fresh_dict = fresh_resp.get("flowmap_freshness") or None
                state_dict = state_mod.load_project_state(
                    self.repo_root,
                    snapshot=snap,
                    freshness=fresh_dict,
                )
                guard_warnings = _apply_test_evidence_guard(state_dict)
                sym = self._read_optional_json(_SYMBOL_MAP_REL_PATH)
                graph = self._read_optional_json(_DEPENDENCY_GRAPH_REL_PATH)
                payload = ctx_mod.select_context(
                    self.repo_root,
                    task=task,
                    explicit_files=norm_files or None,
                    explicit_symbols=list(explicit_symbols) or None,
                    symbol_map=sym,
                    dependency_graph=graph,
                    state=state_dict,
                    freshness=fresh_dict,
                    budget_bytes=budget_bytes,
                    reserve_output_bytes=reserve_output_bytes,
                    require_fresh=require_fresh,
                    loading_level=loading_level,
                )
            except Exception as exc:
                return _build_response(
                    status="error",
                    errors=[f"flowmap context error: {redact_sensitive(str(exc))}"],
                    provenance=[self._provenance("flowmap", "context")],
                )

        redacted = _redact_obj(payload)
        raw_status = str(redacted.get("status", "ok"))
        status = _CONTEXT_STATUS_MAP.get(raw_status, "partial")
        warnings = list(guard_warnings)
        if redacted.get("limitations"):
            warnings.extend(str(item) for item in redacted["limitations"])

        return _build_response(
            status=status,
            flowmap_freshness={"freshness_status": redacted.get("freshness_status", "unknown")},
            candidate_files=norm_files,
            context_allocation={
                "budget_bytes": redacted.get("budget_bytes", budget_bytes),
                "effective_budget_bytes": redacted.get("effective_budget_bytes", budget_bytes),
                "used_bytes": redacted.get("used_bytes", 0),
                "estimated_tokens": redacted.get("estimated_tokens", 0),
                "loading_level": redacted.get("loading_level", loading_level),
                "unit": "bytes",
            },
            warnings=warnings,
            provenance=[self._provenance("flowmap", "context")],
            data=redacted,
        )

    def flowmap_sync(self, *, mode: str = "dry-run", full: bool = False) -> dict[str, Any]:
        """Synchronize FlowMap artifacts; ``mode='apply'`` requires ApprovalPolicy opt-in."""
        if mode not in _VALID_SYNC_MODES:
            return _build_response(
                status="error",
                errors=[f"invalid sync mode {mode!r}; expected one of {sorted(_VALID_SYNC_MODES)}"],
                provenance=[self._provenance("flowmap", "sync")],
            )
        if mode == "apply" and not self.approval.allow_map_writes:
            return _build_response(
                status="approval-required",
                approval_requirements=["allow_map_writes"],
                required_actions=["Approve map writes via ApprovalPolicy(allow_map_writes=True) before running sync(mode='apply')."],
                warnings=["sync(mode='apply') blocked by ApprovalPolicy: allow_map_writes=False"],
                provenance=[self._provenance("flowmap", "sync", mode=mode, blocked=True)],
            )

        if self.use_subprocess:
            flowmap_py = self._flowmap_script_path("flowmap.py")
            if flowmap_py is None:
                return self._flowmap_unavailable("sync")
            self.stats["flowmap_calls"] += 1
            argv = [
                sys.executable,
                str(flowmap_py),
                "sync",
                "--root",
                str(self.repo_root),
                f"--{mode}",
                "--format",
                "json",
            ]
            if full:
                argv.append("--full")
            payload, err = self._run_subprocess_json(argv)
            if err is not None or not isinstance(payload, dict):
                return _build_response(
                    status="error",
                    errors=[err or "invalid flowmap sync response"],
                    provenance=[self._provenance("flowmap", "sync", mode=mode)],
                )
        else:
            if self._flowmap_script_path("sync_flowmap.py") is None:
                return self._flowmap_unavailable("sync")
            self.stats["flowmap_calls"] += 1
            try:
                sync_mod = self._import_flowmap("sync_flowmap")
                if sync_mod is None:
                    return self._flowmap_unavailable("sync")
                payload = sync_mod.sync_flowmap(self.repo_root, mode=mode, full=full)
            except Exception as exc:
                return _build_response(
                    status="error",
                    errors=[f"flowmap sync error: {redact_sensitive(str(exc))}"],
                    provenance=[self._provenance("flowmap", "sync", mode=mode)],
                )

        redacted = _redact_obj(payload)
        raw_status = str(redacted.get("status", "ok"))
        if raw_status in {"failed", "concurrent-modification-aborted", "validation-failed", "error"}:
            status = "error"
            errors = [f"sync ended with status={raw_status!r}"]
        else:
            status = "ok"
            errors = []
            if mode == "apply":
                self.clear_cache()

        return _build_response(
            status=status,
            errors=errors,
            provenance=[self._provenance("flowmap", "sync", mode=mode, full=full)],
            data=redacted,
        )

    def handoff_preview(self, *, task_focus: str | None = None) -> dict[str, Any]:
        """Build a strictly read-only preview of GENERATED_HANDOFF.md."""
        return self._run_handoff(task_focus=task_focus, apply=False)

    def handoff_write(self, *, task_focus: str | None = None, apply: bool = False) -> dict[str, Any]:
        """Preview or write GENERATED_HANDOFF.md; ``apply=True`` requires ApprovalPolicy opt-in."""
        if apply and not self.approval.allow_handoff_writes:
            return _build_response(
                status="approval-required",
                approval_requirements=["allow_handoff_writes"],
                required_actions=["Approve handoff writes via ApprovalPolicy(allow_handoff_writes=True) before running handoff_write(apply=True)."],
                warnings=["handoff_write(apply=True) blocked by ApprovalPolicy: allow_handoff_writes=False"],
                provenance=[self._provenance("flowmap", "handoff", apply=True, blocked=True)],
            )
        return self._run_handoff(task_focus=task_focus, apply=apply)

    def _run_handoff(self, *, task_focus: str | None, apply: bool) -> dict[str, Any]:
        if self.use_subprocess:
            flowmap_py = self._flowmap_script_path("flowmap.py")
            if flowmap_py is None:
                return self._flowmap_unavailable("handoff")
            self.stats["flowmap_calls"] += 1
            argv = [
                sys.executable,
                str(flowmap_py),
                "handoff",
                "--root",
                str(self.repo_root),
                "--apply" if apply else "--dry-run",
                "--format",
                "json",
            ]
            if task_focus is not None:
                argv.extend(["--task-focus", task_focus])
            payload, err = self._run_subprocess_json(argv)
            if err is not None or not isinstance(payload, dict):
                return _build_response(
                    status="error",
                    errors=[err or "invalid flowmap handoff response"],
                    provenance=[self._provenance("flowmap", "handoff", apply=apply)],
                )
            guard_warnings: list[str] = []
        else:
            if (
                self._flowmap_script_path("handoff_builder.py") is None
                or self._flowmap_script_path("state_manager.py") is None
            ):
                return self._flowmap_unavailable("handoff")
            self.stats["flowmap_calls"] += 1
            try:
                handoff_mod = self._import_flowmap("handoff_builder")
                state_mod = self._import_flowmap("state_manager")
                if handoff_mod is None or state_mod is None:
                    return self._flowmap_unavailable("handoff")
                snap = self._get_snapshot()
                fresh_resp = self.flowmap_status()
                fresh_dict = fresh_resp.get("flowmap_freshness") or None
                state_dict = state_mod.load_project_state(
                    self.repo_root,
                    snapshot=snap,
                    freshness=fresh_dict,
                )
                guard_warnings = _apply_test_evidence_guard(state_dict)
                content = handoff_mod.build_handoff(
                    self.repo_root,
                    state=state_dict,
                    freshness=fresh_dict,
                    task_focus=task_focus,
                )
                payload = handoff_mod.write_handoff(self.repo_root, content, apply=apply)
                if not apply:
                    payload = {**payload, "content": content}
            except Exception as exc:
                return _build_response(
                    status="error",
                    errors=[f"flowmap handoff error: {redact_sensitive(str(exc))}"],
                    provenance=[self._provenance("flowmap", "handoff", apply=apply)],
                )

        redacted = _redact_obj(payload)
        return _build_response(
            status="ok",
            warnings=guard_warnings,
            provenance=[self._provenance("flowmap", "handoff", apply=apply)],
            data=redacted,
        )
