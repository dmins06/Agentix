"""Nine idempotent, read-only-by-default workflow integration checkpoints (stdlib only).

All mutating operations require explicit ``dry_run=False`` AND the matching
``ApprovalPolicy`` opt-in flag. Checkpoints never auto-stage, commit, push,
modify global skills, deploy services, execute shell commands found in repo
content, or overwrite human-authored maps.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from integration.adapter import AgentixAdapter
from integration.context_assembler import assemble_context
from integration.contracts import (
    CHECKPOINT_NAMES,
    DEFAULT_APPROVAL_POLICY,
    TRUST_LABEL,
    ApprovalPolicy,
    IntegrationError,
    budget_to_bytes,
    make_response,
    normalize_rel_path,
    redact_sensitive,
    safe_repo_path,
)
from integration.knowledge_router import DEFAULT_KNOWLEDGE_ROOT, route_and_retrieve

_VALID_TEST_STATUSES = frozenset(
    {"passed", "failed", "skipped", "unexecuted", "invalid", "partial"}
)
_COUNT_FIELDS = ("passed", "failed", "skipped", "unexecuted", "errors")

CHECKPOINT_SPECS: dict[str, dict[str, Any]] = {
    "session-start": {
        "required_inputs": ["repo_root"],
        "engine_ops": [
            "flowmap_status",
            "flowmap_state",
            "flowmap_changes",
            "handoff_preview",
            "route_and_retrieve",
        ],
        "read_permissions": [
            ".agentix/STATE.json",
            ".agentix/snapshots/current.json",
            ".agentix/generated/GENERATED_HANDOFF.md",
            ".agentix/FILE_MAP.json",
        ],
        "write_permissions": [],
        "expected_outputs": [
            "flowmap_freshness",
            "project_context",
            "candidate_files",
            "handoff_preview",
        ],
        "failure_behavior": "Preserve existing state; return status='error' or 'partial' with recovery recommendation; never mark complete.",
        "approval_requirements": [],
    },
    "pre-design": {
        "required_inputs": ["repo_root"],
        "engine_ops": [
            "flowmap_status",
            "flowmap_drift",
            "route_and_retrieve",
            "assemble_context",
        ],
        "read_permissions": [
            ".agentix/FILE_MAP.json",
            ".agentix/MODULE_MAP.json",
            ".agentix/generated/DEPENDENCY_GRAPH.json",
            "skills/agentix-knowledge/catalog.json",
        ],
        "write_permissions": [],
        "expected_outputs": [
            "flowmap_freshness",
            "drift_report",
            "knowledge_results",
            "context_allocation",
        ],
        "failure_behavior": "Preserve existing state; identify blocked design inputs; return status='error' or 'partial' with recovery recommendation.",
        "approval_requirements": [],
    },
    "pre-implement": {
        "required_inputs": ["repo_root"],
        "engine_ops": [
            "flowmap_status",
            "flowmap_impact",
            "flowmap_state",
            "route_and_retrieve",
            "assemble_context",
        ],
        "read_permissions": [
            ".agentix/STATE.json",
            ".agentix/generated/SYMBOL_MAP.json",
            ".agentix/generated/DEPENDENCY_GRAPH.json",
            "skills/agentix-knowledge/catalog.json",
        ],
        "write_permissions": [".agentix/generated/"],
        "expected_outputs": [
            "flowmap_freshness",
            "impact_analysis",
            "knowledge_results",
            "context_allocation",
        ],
        "failure_behavior": "Refuse stale symbol ranges when require_fresh=True; preserve existing state; return status='stale', 'approval-required', 'error', or 'partial'.",
        "approval_requirements": ["allow_map_writes (only when dry_run=False and syncing maps)"],
    },
    "post-implement": {
        "required_inputs": ["repo_root"],
        "engine_ops": [
            "flowmap_changes",
            "flowmap_impact",
            "flowmap_status",
            "flowmap_sync",
        ],
        "read_permissions": [
            ".agentix/snapshots/current.json",
            ".agentix/generated/SYMBOL_MAP.json",
            ".agentix/generated/DEPENDENCY_GRAPH.json",
        ],
        "write_permissions": [".agentix/generated/", ".agentix/snapshots/"],
        "expected_outputs": [
            "candidate_files",
            "impact_analysis",
            "flowmap_freshness",
            "sync_result",
        ],
        "failure_behavior": "Abort mutating sync without allow_map_writes; preserve existing state on failure; never overwrite human-authored maps.",
        "approval_requirements": ["allow_map_writes (required when dry_run=False)"],
    },
    "pre-test": {
        "required_inputs": ["repo_root"],
        "engine_ops": ["flowmap_changes", "flowmap_impact"],
        "read_permissions": [
            ".agentix/snapshots/current.json",
            ".agentix/generated/DEPENDENCY_GRAPH.json",
        ],
        "write_permissions": [],
        "expected_outputs": ["candidate_files", "impact_analysis", "candidate_tests"],
        "failure_behavior": "Preserve existing state; surface missing impact data as partial/error with recovery recommendation.",
        "approval_requirements": [],
    },
    "post-test": {
        "required_inputs": ["repo_root", "test_evidence"],
        "engine_ops": ["flowmap_status", "validate_test_evidence"],
        "read_permissions": [".agentix/snapshots/current.json"],
        "write_permissions": [],
        "expected_outputs": ["test_evidence_validation", "flowmap_freshness"],
        "failure_behavior": "Reject contradictory pass claims (e.g., passed with failed>0 or passed==0); distinguish passed/failed/skipped/unexecuted; never mark failed validation complete.",
        "approval_requirements": [],
    },
    "pre-review": {
        "required_inputs": ["repo_root"],
        "engine_ops": [
            "flowmap_status",
            "flowmap_changes",
            "flowmap_drift",
        ],
        "read_permissions": [
            ".agentix/FILE_MAP.json",
            ".agentix/snapshots/current.json",
        ],
        "write_permissions": [],
        "expected_outputs": [
            "flowmap_freshness",
            "candidate_files",
            "drift_report",
            "review_readiness",
        ],
        "failure_behavior": "Preserve existing state; flag drift errors and invalid test evidence without claiming review readiness.",
        "approval_requirements": [],
    },
    "pre-commit": {
        "required_inputs": ["repo_root"],
        "engine_ops": [
            "flowmap_status",
            "flowmap_changes",
            "flowmap_drift",
        ],
        "read_permissions": [
            ".agentix/FILE_MAP.json",
            ".agentix/snapshots/current.json",
        ],
        "write_permissions": [],
        "expected_outputs": [
            "flowmap_freshness",
            "candidate_files",
            "drift_report",
            "approval_requirements",
        ],
        "failure_behavior": "Never execute git add, commit, or push; always report approval_requirements for Git mutations and warn on stale maps.",
        "approval_requirements": ["allow_git_mutations"],
    },
    "session-end": {
        "required_inputs": ["repo_root"],
        "engine_ops": [
            "flowmap_status",
            "flowmap_state",
            "flowmap_changes",
            "handoff_preview",
            "handoff_write",
        ],
        "read_permissions": [
            ".agentix/STATE.json",
            ".agentix/snapshots/current.json",
            ".agentix/generated/GENERATED_HANDOFF.md",
        ],
        "write_permissions": [".agentix/generated/GENERATED_HANDOFF.md"],
        "expected_outputs": [
            "flowmap_freshness",
            "project_context",
            "handoff_result",
        ],
        "failure_behavior": "Abort handoff writes when dry_run=False without allow_handoff_writes; preserve existing state on failure.",
        "approval_requirements": ["allow_handoff_writes (required when dry_run=False)"],
    },
}

assert tuple(CHECKPOINT_SPECS.keys()) == CHECKPOINT_NAMES


class _KnowledgeSearchShim:
    """Adapts ``AgentixAdapter.knowledge_search`` to ``route_and_retrieve``'s ``.search()`` contract."""

    def __init__(self, adapter: Any) -> None:
        self._adapter = adapter

    def search(
        self,
        query: str,
        *,
        domain: str | None = None,
        versions: tuple[str, ...] | list[str] = (),
        top_k: int = 3,
        mode: str = "summary",
        budget: int = 4096,
    ) -> dict[str, Any]:
        resp = self._adapter.knowledge_search(
            query,
            domain=domain,
            versions=tuple(versions),
            top_k=top_k,
            mode=mode,
            budget=budget,
        )
        if not isinstance(resp, dict):
            return {"status": "error", "results": []}
        status = str(resp.get("status", "error"))
        if status == "error":
            raise IntegrationError("; ".join(str(e) for e in resp.get("errors", [])) or "knowledge search failed")
        if status == "unavailable":
            raise IntegrationError("; ".join(str(e) for e in resp.get("errors", [])) or "knowledge engine unavailable")
        results = resp.get("knowledge_results")
        if not isinstance(results, list):
            data = resp.get("data")
            results = data.get("results", []) if isinstance(data, dict) else []
        return {
            "status": status,
            "results": list(results),
        }


def _dedup_sorted(items: list[str]) -> list[str]:
    return sorted({redact_sensitive(str(item)) for item in items if str(item).strip()})


def _safe_int(value: Any) -> tuple[int | None, bool]:
    if value is None:
        return None, True
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None, False
    return value, True


def _extract_freshness_label(freshness_dict: dict[str, Any]) -> str:
    raw = freshness_dict.get("freshness_status") or freshness_dict.get("status") or "unknown"
    return str(raw).strip().lower() or "unknown"


def _strip_volatile_routing(routed: dict[str, Any]) -> dict[str, Any]:
    """Remove volatile timing fields so repeated checkpoint runs remain byte-identical."""
    cleaned = copy.deepcopy(routed)
    classification = cleaned.get("classification")
    if isinstance(classification, dict):
        classification.pop("classification_ms", None)
    metrics = cleaned.get("metrics")
    if isinstance(metrics, dict):
        metrics.pop("classification_ms", None)
    return cleaned


def _safe_call(label: str, fn: Any) -> tuple[dict[str, Any] | None, str | None]:
    try:
        res = fn()
        if not isinstance(res, dict):
            return None, f"{label}: invalid non-dict response ({type(res).__name__})"
        return res, None
    except Exception as exc:  # noqa: BLE001 — preserve state and report structured failure
        return None, f"{label}: {redact_sensitive(str(exc))}"


def _extract_candidate_tests(impact_data: dict[str, Any]) -> list[dict[str, Any]]:
    tests: list[dict[str, Any]] = []
    raw_tests = impact_data.get("candidate_tests")
    if isinstance(raw_tests, list):
        for item in raw_tests:
            if isinstance(item, str) and item.strip():
                tests.append({
                    "source_ref": item,
                    "section_or_symbol": "",
                    "reason": "impacted candidate test",
                })
            elif isinstance(item, dict):
                ref = str(item.get("path") or item.get("file") or item.get("source_ref") or "")
                tests.append({
                    "source_ref": ref,
                    "section_or_symbol": str(item.get("symbol") or item.get("name") or ""),
                    "reason": str(item.get("reason") or "impacted candidate test"),
                })
    tests.sort(key=lambda t: (t["source_ref"], t["section_or_symbol"], t["reason"]))
    return tests


def _extract_drift_error_count(drift_data: dict[str, Any]) -> int:
    summary = drift_data.get("summary")
    if isinstance(summary, dict):
        by_sev = summary.get("by_severity")
        if isinstance(by_sev, dict):
            val = by_sev.get("error", 0)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
    return 0


def _route_knowledge_safe(
    task: str,
    adapter: Any,
    explicit_files: list[str],
    explicit_symbols: tuple[str, ...] | list[str],
) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    if not task.strip():
        return [], [], []
    warnings: list[str] = []
    knowledge_root = getattr(adapter, "knowledge_root", None)
    if knowledge_root is None:
        knowledge_root = DEFAULT_KNOWLEDGE_ROOT
    elif not Path(knowledge_root).is_dir():
        return [], [], [f"knowledge_root unavailable: {knowledge_root}"]
    use_adapter = _KnowledgeSearchShim(adapter) if hasattr(adapter, "knowledge_search") else None
    try:
        routed = route_and_retrieve(
            task,
            adapter=use_adapter,
            knowledge_root=Path(knowledge_root),
            files=tuple(explicit_files),
            symbols=tuple(explicit_symbols),
            max_queries=3,
            top_k=3,
            budget_per_query=4096,
        )
    except Exception as exc:  # noqa: BLE001 — surface warning without crashing checkpoint
        return [], [], [f"knowledge routing error: {redact_sensitive(str(exc))}"]

    cleaned = _strip_volatile_routing(routed)
    queries = [str(q.get("query", "")) for q in cleaned.get("queries", []) if isinstance(q, dict) and q.get("query")]
    results = list(cleaned.get("results") or [])
    if cleaned.get("status") in {"error", "unavailable"}:
        warnings.append(f"knowledge routing returned status={cleaned['status']!r}")
    for gap in cleaned.get("gaps", []):
        if isinstance(gap, dict) and gap.get("reason"):
            reason = str(gap["reason"])
            if reason.startswith("query-error:"):
                warnings.append(f"knowledge gap ({gap.get('domain')}): {redact_sensitive(reason)}")
    return sorted(set(queries)), results, warnings


def validate_test_evidence(test_evidence: dict[str, Any] | None) -> dict[str, Any]:
    """Validate ``test_evidence`` honestly, flagging contradictory pass claims.

    Distinguishes ``passed``, ``failed``, ``skipped``, ``unexecuted``, ``partial``,
    and ``invalid`` outcomes without masking failures or missing runs.
    """
    if test_evidence is None:
        return {
            "valid": False,
            "evidence_status": "unexecuted",
            "contradictory": False,
            "counts": {k: 0 for k in _COUNT_FIELDS},
            "warnings": ["no test_evidence provided; tests are unexecuted"],
            "errors": [],
        }

    if not isinstance(test_evidence, dict):
        return {
            "valid": False,
            "evidence_status": "invalid",
            "contradictory": False,
            "counts": {k: 0 for k in _COUNT_FIELDS},
            "warnings": [],
            "errors": [f"test_evidence must be a dict or None, got {type(test_evidence).__name__}"],
        }

    warnings: list[str] = []
    errors: list[str] = []
    counts: dict[str, int] = {}

    for field in _COUNT_FIELDS:
        raw_val = test_evidence.get(field)
        parsed, ok = _safe_int(raw_val)
        if not ok:
            errors.append(f"test_evidence[{field!r}] must be a non-negative integer, got {raw_val!r}")
            counts[field] = 0
        else:
            counts[field] = parsed or 0

    raw_status = str(test_evidence.get("status", "")).strip().lower()
    if not raw_status:
        # Infer conservatively only when status is omitted.
        if counts["failed"] > 0 or counts["errors"] > 0:
            raw_status = "failed"
        elif counts["passed"] > 0 and counts["skipped"] == 0 and counts["unexecuted"] == 0:
            raw_status = "passed"
        elif counts["passed"] > 0:
            raw_status = "partial"
        elif counts["skipped"] > 0 and counts["unexecuted"] == 0:
            raw_status = "skipped"
        else:
            raw_status = "unexecuted"

    if raw_status not in _VALID_TEST_STATUSES:
        errors.append(
            f"invalid test_evidence status {raw_status!r}; expected one of {sorted(_VALID_TEST_STATUSES)}"
        )
        return {
            "valid": False,
            "evidence_status": "invalid",
            "contradictory": False,
            "counts": counts,
            "warnings": _dedup_sorted(warnings),
            "errors": _dedup_sorted(errors),
        }

    contradictory = False
    evidence_status = raw_status

    if raw_status == "passed":
        if counts["failed"] > 0 or counts["errors"] > 0:
            contradictory = True
            evidence_status = "invalid"
            errors.append(
                "contradictory test_evidence: status='passed' with "
                f"failed={counts['failed']} and errors={counts['errors']}"
            )
        elif counts["passed"] == 0:
            contradictory = True
            evidence_status = "invalid"
            errors.append("contradictory test_evidence: status='passed' with passed=0")
        elif counts["skipped"] > 0 or counts["unexecuted"] > 0:
            warnings.append(
                f"tests passed with skipped={counts['skipped']} and unexecuted={counts['unexecuted']}; "
                "report incomplete coverage honestly"
            )
    elif raw_status == "failed":
        if counts["failed"] == 0 and counts["errors"] == 0 and counts["passed"] > 0:
            warnings.append("test_evidence status='failed' but failed=0 and errors=0")
    elif raw_status == "skipped":
        if counts["failed"] > 0 or counts["errors"] > 0:
            contradictory = True
            evidence_status = "invalid"
            errors.append(
                "contradictory test_evidence: status='skipped' with "
                f"failed={counts['failed']} and errors={counts['errors']}"
            )
        else:
            warnings.append("tests were skipped; verification is incomplete")
    elif raw_status == "unexecuted":
        if counts["passed"] > 0 or counts["failed"] > 0:
            contradictory = True
            evidence_status = "invalid"
            errors.append(
                "contradictory test_evidence: status='unexecuted' with executed counts "
                f"(passed={counts['passed']}, failed={counts['failed']})"
            )
        else:
            warnings.append("tests are unexecuted; run targeted verification before completion")
    elif raw_status == "partial":
        warnings.append("test verification is partial")
    elif raw_status == "invalid":
        errors.append("test_evidence explicitly marked invalid")

    valid = (not errors) and (evidence_status == "passed")
    return {
        "valid": valid,
        "evidence_status": evidence_status,
        "contradictory": contradictory,
        "counts": counts,
        "warnings": _dedup_sorted(warnings),
        "errors": _dedup_sorted(errors),
    }


def _build_checkpoint_output(
    *,
    checkpoint_name: str,
    dry_run: bool,
    status: str,
    checkpoint_complete: bool,
    blocked_actions: list[str] | None = None,
    recovery_recommendation: str | None = None,
    data: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    resp = make_response(status=status, **kwargs)
    resp["checkpoint"] = checkpoint_name
    resp["dry_run"] = bool(dry_run)
    resp["checkpoint_complete"] = bool(checkpoint_complete)
    resp["state_preserved"] = True
    resp["blocked_actions"] = _dedup_sorted(list(blocked_actions or []))
    resp["recovery_recommendation"] = (
        redact_sensitive(recovery_recommendation) if recovery_recommendation else None
    )
    resp["warnings"] = _dedup_sorted(list(resp.get("warnings") or []))
    resp["errors"] = _dedup_sorted(list(resp.get("errors") or []))
    resp["required_actions"] = _dedup_sorted(list(resp.get("required_actions") or []))
    resp["approval_requirements"] = _dedup_sorted(list(resp.get("approval_requirements") or []))
    resp["data"] = data if data is not None else {}
    return resp


def _freshness_warnings_and_actions(
    freshness_label: str,
) -> tuple[list[str], list[str]]:
    if freshness_label == "fresh":
        return [], []
    if freshness_label in {"stale", "partially-stale"}:
        return (
            [f"FlowMap snapshot is {freshness_label}; verify symbol ranges before editing"],
            ["Run flowmap_sync(mode='dry-run') to review updates; apply only with allow_map_writes=True"],
        )
    if freshness_label == "missing-map":
        return (
            ["FlowMap artifacts are missing (missing-map); operating with reduced repository context"],
            ["Generate FlowMap artifacts only after explicit approval via ApprovalPolicy(allow_map_writes=True)"],
        )
    if freshness_label in {"incompatible-map", "unknown", "unavailable"}:
        return (
            [f"FlowMap freshness is {freshness_label}; static map context cannot be trusted as fresh"],
            ["Inspect FlowMap artifacts and regenerate only with explicit approval if needed"],
        )
    return (
        [f"Unrecognized FlowMap freshness status: {freshness_label}"],
        ["Inspect FlowMap status output before proceeding"],
    )


def _merge_status_for_freshness(
    base_status: str,
    freshness_label: str,
    *,
    has_errors: bool,
    has_partial_issue: bool = False,
) -> str:
    if has_errors:
        return "error"
    if base_status == "approval-required":
        return "approval-required"
    if freshness_label in {"stale", "partially-stale"}:
        return "stale"
    if has_partial_issue or freshness_label in {"missing-map", "incompatible-map", "unknown", "unavailable"}:
        return "partial"
    return base_status


def run_checkpoint(
    checkpoint_name: str,
    repo_root: Path,
    *,
    task: str = "",
    explicit_files: tuple[str, ...] | list[str] = (),
    explicit_symbols: tuple[str, ...] | list[str] = (),
    constraints: tuple[str, ...] | list[str] = (),
    budget_amount: int = 8192,
    budget_unit: str = "bytes",
    test_evidence: dict[str, Any] | None = None,
    approval: ApprovalPolicy = DEFAULT_APPROVAL_POLICY,
    dry_run: bool = True,
    adapter: Any = None,
) -> dict[str, Any]:
    """Execute one of the 9 idempotent workflow checkpoints.

    Strictly read-only when ``dry_run=True`` (the default). Mutating actions
    require ``dry_run=False`` AND the matching flag on ``approval``.
    """
    if not isinstance(checkpoint_name, str) or checkpoint_name not in CHECKPOINT_SPECS:
        raise IntegrationError(
            f"unknown checkpoint {checkpoint_name!r}; expected one of {list(CHECKPOINT_NAMES)}"
        )

    # Validate budget unit and amount upfront.
    budget_to_bytes(budget_amount, budget_unit)

    resolved_root = Path(repo_root).resolve()

    # Validate all explicit_files stay strictly within repo_root.
    norm_files: list[str] = []
    for raw_file in explicit_files:
        try:
            norm, _ = safe_repo_path(resolved_root, str(raw_file))
            norm_files.append(norm)
        except IntegrationError as exc:
            return _build_checkpoint_output(
                checkpoint_name=checkpoint_name,
                dry_run=dry_run,
                status="error",
                checkpoint_complete=False,
                blocked_actions=[checkpoint_name],
                recovery_recommendation="Provide repository-relative POSIX paths within repo_root without traversal or symlinks escaping root.",
                errors=[f"invalid explicit file path: {exc}"],
                provenance=[{"engine": "checkpoints", "source_ref": checkpoint_name, "trust": TRUST_LABEL}],
            )
    norm_files = sorted(set(norm_files))

    active_adapter = adapter if adapter is not None else AgentixAdapter(resolved_root, approval=approval)

    warnings: list[str] = []
    errors: list[str] = []
    required_actions: list[str] = []
    approval_requirements: list[str] = []
    blocked_actions: list[str] = []
    provenance: list[dict[str, Any]] = [
        {
            "engine": "checkpoints",
            "source_ref": checkpoint_name,
            "dry_run": bool(dry_run),
            "trust": TRUST_LABEL,
        }
    ]
    candidate_files: set[str] = set(norm_files)
    knowledge_queries: list[str] = []
    knowledge_results: list[dict[str, Any]] = []
    flowmap_freshness: dict[str, Any] = {}
    project_context: dict[str, Any] = {}
    impact_analysis: dict[str, Any] = {}
    context_allocation: dict[str, Any] = {}
    extra_data: dict[str, Any] = {}

    def _consume_response(label: str, resp: dict[str, Any] | None, err: str | None) -> bool:
        if err is not None or resp is None:
            errors.append(err or f"{label}: unavailable response")
            return False
        if resp.get("warnings"):
            warnings.extend(str(w) for w in resp["warnings"])
        if resp.get("provenance"):
            provenance.extend(resp["provenance"])
        if resp.get("status") == "error":
            errs = resp.get("errors") or [f"{label} returned status='error'"]
            errors.extend(f"{label}: {e}" for e in errs)
            return False
        if resp.get("status") == "unavailable":
            errs = resp.get("errors") or [f"{label} unavailable"]
            warnings.extend(f"{label}: {e}" for e in errs)
            return False
        return True

    # Shared helper: query FlowMap freshness status safely.
    def _load_status() -> str:
        nonlocal flowmap_freshness
        resp, err = _safe_call("flowmap_status", active_adapter.flowmap_status)
        ok = _consume_response("flowmap_status", resp, err)
        if not ok or resp is None:
            flowmap_freshness = {"freshness_status": "unavailable"}
            return "unavailable"
        flowmap_freshness = dict(resp.get("flowmap_freshness") or {})
        label = _extract_freshness_label(flowmap_freshness)
        flowmap_freshness["freshness_status"] = label
        fw, fa = _freshness_warnings_and_actions(label)
        warnings.extend(fw)
        required_actions.extend(fa)
        return label

    def _load_changes() -> dict[str, Any]:
        resp, err = _safe_call("flowmap_changes", active_adapter.flowmap_changes)
        ok = _consume_response("flowmap_changes", resp, err)
        if not ok or resp is None:
            return {}
        for cf in resp.get("candidate_files", []):
            if isinstance(cf, str) and cf:
                candidate_files.add(cf)
        data = resp.get("data")
        return data if isinstance(data, dict) else {}

    def _load_state() -> dict[str, Any]:
        nonlocal project_context
        resp, err = _safe_call("flowmap_state", active_adapter.flowmap_state)
        ok = _consume_response("flowmap_state", resp, err)
        if not ok or resp is None:
            return {}
        pc = resp.get("project_context")
        if isinstance(pc, dict):
            project_context = pc
            return pc
        return {}

    def _load_impact() -> dict[str, Any]:
        nonlocal impact_analysis
        resp, err = _safe_call("flowmap_impact", active_adapter.flowmap_impact)
        ok = _consume_response("flowmap_impact", resp, err)
        if not ok or resp is None:
            return {}
        imp = resp.get("impact_analysis")
        if isinstance(imp, dict):
            impact_analysis = imp
            for cf in resp.get("candidate_files", []):
                if isinstance(cf, str) and cf:
                    candidate_files.add(cf)
            return imp
        return {}

    def _load_drift() -> dict[str, Any]:
        resp, err = _safe_call("flowmap_drift", active_adapter.flowmap_drift)
        ok = _consume_response("flowmap_drift", resp, err)
        if not ok or resp is None:
            return {}
        data = resp.get("data")
        return data if isinstance(data, dict) else {}

    # ------------------------------------------------------------------
    # Dispatch per checkpoint
    # ------------------------------------------------------------------

    freshness_label = "unknown"
    has_partial_issue = False
    status = "ok"
    checkpoint_complete = True
    recovery_recommendation: str | None = None

    if checkpoint_name == "session-start":
        freshness_label = _load_status()
        state_data = _load_state()
        changes_data = _load_changes()
        preview_resp, preview_err = _safe_call(
            "handoff_preview", lambda: active_adapter.handoff_preview(task_focus=task or None)
        )
        preview_ok = _consume_response("handoff_preview", preview_resp, preview_err)
        if preview_ok and preview_resp is not None:
            extra_data["handoff_preview"] = preview_resp.get("data") or {}
        else:
            has_partial_issue = True

        # Only treat non-empty changed/deleted paths as requiring action.
        changed_paths = sorted(set(changes_data.get("changed_paths", []) or []))
        deleted_paths = sorted(set(changes_data.get("deleted_paths", []) or []))
        if changed_paths or deleted_paths:
            warnings.append(
                f"repository has pending changes: changed={len(changed_paths)}, deleted={len(deleted_paths)}"
            )

        extra_data["changes_summary"] = {
            "changed_count": len(changed_paths),
            "deleted_count": len(deleted_paths),
        }
        if task.strip():
            kq, kr, kw = _route_knowledge_safe(task, active_adapter, norm_files, explicit_symbols)
            knowledge_queries.extend(kq)
            knowledge_results.extend(kr)
            warnings.extend(kw)
            context_allocation = assemble_context(
                task=task,
                constraints=constraints,
                state_summary=state_data or None,
                freshness=flowmap_freshness,
                knowledge_results=kr,
                budget_amount=budget_amount,
                budget_unit=budget_unit,
            )

        if errors:
            status = "error"
            checkpoint_complete = False
            blocked_actions.append("session-start")
            recovery_recommendation = "Inspect engine errors and confirm repository FlowMap/state readability before retrying session-start."
        else:
            status = _merge_status_for_freshness(
                "ok", freshness_label, has_errors=False, has_partial_issue=has_partial_issue
            )
            if status == "stale":
                recovery_recommendation = "Review stale map diff with flowmap_sync(mode='dry-run') before trusting symbol line ranges."
            elif status == "partial":
                recovery_recommendation = "Proceed with reduced context or approve map generation via ApprovalPolicy(allow_map_writes=True)."

    elif checkpoint_name == "pre-design":
        freshness_label = _load_status()
        drift_data = _load_drift()
        extra_data["drift_report"] = drift_data
        drift_errors = _extract_drift_error_count(drift_data)
        if drift_errors > 0:
            warnings.append(f"map drift report contains {drift_errors} error-severity finding(s)")
            has_partial_issue = True

        if task.strip():
            kq, kr, kw = _route_knowledge_safe(task, active_adapter, norm_files, explicit_symbols)
            knowledge_queries.extend(kq)
            knowledge_results.extend(kr)
            warnings.extend(kw)
            context_allocation = assemble_context(
                task=task,
                constraints=constraints,
                freshness=flowmap_freshness,
                knowledge_results=kr,
                budget_amount=budget_amount,
                budget_unit=budget_unit,
            )

        if freshness_label in {"stale", "partially-stale", "missing-map"}:
            approval_requirements.append("allow_map_writes")

        if errors:
            status = "error"
            checkpoint_complete = False
            blocked_actions.append("pre-design")
            recovery_recommendation = "Resolve FlowMap errors before finalizing design decisions."
        else:
            status = _merge_status_for_freshness(
                "ok", freshness_label, has_errors=False, has_partial_issue=has_partial_issue
            )
            if status in {"stale", "partial"}:
                recovery_recommendation = "Review drift and map freshness before locking architecture contracts."

    elif checkpoint_name == "pre-implement":
        if not dry_run and not approval.allow_map_writes:
            status = "approval-required"
            checkpoint_complete = False
            approval_requirements.append("allow_map_writes")
            blocked_actions.append("flowmap_sync(mode='apply')")
            required_actions.append(
                "Set ApprovalPolicy(allow_map_writes=True) or run pre-implement with dry_run=True."
            )
            recovery_recommendation = "Re-run with dry_run=True for read-only analysis or grant explicit allow_map_writes approval."
        else:
            freshness_label = _load_status()
            state_data = _load_state()
            impact_data = _load_impact()
            kq, kr, kw = _route_knowledge_safe(task, active_adapter, norm_files, explicit_symbols)
            knowledge_queries.extend(kq)
            knowledge_results.extend(kr)
            warnings.extend(kw)

            # Build flowmap_items from explicit files/symbols or impact candidates tagged with current freshness.
            flowmap_items: list[dict[str, Any]] = []
            for sym in sorted(set(str(s) for s in explicit_symbols if str(s).strip())):
                flowmap_items.append({
                    "item_id": f"sym-{sym}",
                    "source_type": "symbol",
                    "source_ref": norm_files[0] if norm_files else "",
                    "section_or_symbol": sym,
                    "content": f"explicit symbol target: {sym}",
                    "freshness_status": freshness_label,
                    "selection_reason": "explicit pre-implement symbol target",
                })
            if not flowmap_items and impact_data.get("changed_files"):
                for path in sorted(set(str(p) for p in impact_data["changed_files"] if str(p))):
                    flowmap_items.append({
                        "item_id": f"impact-{normalize_rel_path(path)}",
                        "source_type": "map",
                        "source_ref": normalize_rel_path(path),
                        "section_or_symbol": path,
                        "content": f"impacted file: {path}",
                        "freshness_status": freshness_label,
                        "selection_reason": "impact analysis candidate",
                    })

            active_task = task.strip() or "pre-implement readiness check"
            require_fresh = freshness_label in {"stale", "partially-stale"} or bool(explicit_symbols)
            context_allocation = assemble_context(
                task=active_task,
                constraints=constraints,
                state_summary=state_data or None,
                freshness=flowmap_freshness,
                flowmap_items=flowmap_items,
                knowledge_results=kr,
                candidate_tests=_extract_candidate_tests(impact_data),
                budget_amount=budget_amount,
                budget_unit=budget_unit,
                require_fresh=require_fresh,
            )
            if context_allocation.get("warnings"):
                warnings.extend(str(w) for w in context_allocation["warnings"])
            if context_allocation.get("refused_stale_count", 0) > 0:
                warnings.append(
                    f"refused {context_allocation['refused_stale_count']} stale symbol/source item(s) due to require_fresh=True"
                )

            if errors:
                status = "error"
                checkpoint_complete = False
                blocked_actions.append("pre-implement")
                recovery_recommendation = "Resolve FlowMap errors before editing source files."
            elif freshness_label in {"stale", "partially-stale"} or context_allocation.get("refused_stale_count", 0) > 0:
                status = "stale"
                checkpoint_complete = False
                blocked_actions.append("stale_symbol_range_context")
                recovery_recommendation = "Refresh stale map artifacts with explicit approval before relying on symbol line ranges."
            else:
                status = _merge_status_for_freshness("ok", freshness_label, has_errors=False)
                if status == "partial":
                    recovery_recommendation = "Operating without fresh FlowMap artifacts; proceed cautiously using direct file reads."

    elif checkpoint_name == "post-implement":
        changes_data = _load_changes()
        _load_impact()
        freshness_label = _load_status()
        extra_data["changes_summary"] = {
            "changed_count": len(changes_data.get("changed_paths", []) or []),
            "deleted_count": len(changes_data.get("deleted_paths", []) or []),
        }

        if not dry_run:
            if not approval.allow_map_writes:
                status = "approval-required"
                checkpoint_complete = False
                approval_requirements.append("allow_map_writes")
                blocked_actions.append("flowmap_sync(mode='apply')")
                required_actions.append(
                    "Approve map writes via ApprovalPolicy(allow_map_writes=True) before applying post-implement sync."
                )
                recovery_recommendation = "Re-run with dry_run=True to preview sync changes or grant allow_map_writes=True."
            else:
                sync_resp, sync_err = _safe_call(
                    "flowmap_sync", lambda: active_adapter.flowmap_sync(mode="apply")
                )
                sync_ok = _consume_response("flowmap_sync", sync_resp, sync_err)
                if sync_ok and sync_resp is not None:
                    extra_data["sync_result"] = sync_resp.get("data") or {}
                    freshness_label = _load_status()
                else:
                    blocked_actions.append("flowmap_sync(mode='apply')")
        else:
            sync_resp, sync_err = _safe_call(
                "flowmap_sync", lambda: active_adapter.flowmap_sync(mode="dry-run")
            )
            sync_ok = _consume_response("flowmap_sync", sync_resp, sync_err)
            if sync_ok and sync_resp is not None:
                extra_data["sync_preview"] = sync_resp.get("data") or {}
            else:
                has_partial_issue = True

        if status != "approval-required":
            if errors:
                status = "error"
                checkpoint_complete = False
                blocked_actions.append("post-implement")
                recovery_recommendation = "Resolve sync/FlowMap errors without overwriting human-authored maps."
            else:
                status = _merge_status_for_freshness(
                    "ok", freshness_label, has_errors=False, has_partial_issue=has_partial_issue
                )
                if status in {"stale", "partial"}:
                    recovery_recommendation = "Review sync preview before running post-implement with allow_map_writes=True."

    elif checkpoint_name == "pre-test":
        changes_data = _load_changes()
        impact_data = _load_impact()
        candidate_tests = _extract_candidate_tests(impact_data)
        extra_data["candidate_tests"] = candidate_tests
        extra_data["changes_summary"] = {
            "changed_count": len(changes_data.get("changed_paths", []) or []),
            "deleted_count": len(changes_data.get("deleted_paths", []) or []),
        }
        if not candidate_tests:
            warnings.append("no candidate tests identified by impact analysis; select targeted tests manually")

        if errors:
            status = "error"
            checkpoint_complete = False
            blocked_actions.append("pre-test")
            recovery_recommendation = "Inspect FlowMap change/impact errors and identify minimum sufficient tests directly."
        else:
            status = "ok"

    elif checkpoint_name == "post-test":
        freshness_label = _load_status()
        validation = validate_test_evidence(test_evidence)
        extra_data["test_evidence_validation"] = validation
        warnings.extend(validation["warnings"])
        errors.extend(validation["errors"])

        ev_status = validation["evidence_status"]
        if errors or ev_status in {"failed", "invalid"}:
            status = "error"
            checkpoint_complete = False
            blocked_actions.append("claim_tests_passed")
            recovery_recommendation = (
                "Fix failing tests or submit accurate non-contradictory test_evidence before advancing."
            )
        elif ev_status in {"unexecuted", "skipped", "partial"}:
            status = "partial"
            checkpoint_complete = False
            blocked_actions.append("claim_tests_complete")
            recovery_recommendation = (
                "Execute required verification tests and report complete outcomes before marking post-test complete."
            )
        else:
            status = _merge_status_for_freshness("ok", freshness_label, has_errors=False)
            if status in {"stale", "partial"}:
                recovery_recommendation = "Tests passed; review FlowMap freshness before commit."

    elif checkpoint_name == "pre-review":
        freshness_label = _load_status()
        _load_changes()
        drift_data = _load_drift()
        extra_data["drift_report"] = drift_data
        drift_errors = _extract_drift_error_count(drift_data)
        if drift_errors > 0:
            warnings.append(f"drift report contains {drift_errors} error-severity finding(s)")
            has_partial_issue = True

        if test_evidence is not None:
            validation = validate_test_evidence(test_evidence)
            extra_data["test_evidence_validation"] = validation
            warnings.extend(validation["warnings"])
            errors.extend(validation["errors"])
            if not validation["valid"]:
                has_partial_issue = True

        extra_data["review_readiness"] = (
            not errors and drift_errors == 0 and freshness_label == "fresh" and not has_partial_issue
        )

        if errors:
            status = "error"
            checkpoint_complete = False
            blocked_actions.append("pre-review")
            recovery_recommendation = "Resolve errors and invalid test evidence before approving code review."
        else:
            status = _merge_status_for_freshness(
                "ok", freshness_label, has_errors=False, has_partial_issue=has_partial_issue
            )
            if status in {"stale", "partial"}:
                recovery_recommendation = "Address drift warnings, stale maps, or incomplete test evidence before review sign-off."

    elif checkpoint_name == "pre-commit":
        freshness_label = _load_status()
        _load_changes()
        drift_data = _load_drift()
        extra_data["drift_report"] = drift_data
        drift_errors = _extract_drift_error_count(drift_data)
        if drift_errors > 0:
            warnings.append(f"drift report contains {drift_errors} error-severity finding(s)")

        # NEVER execute git add, git commit, or git push. ALWAYS report approval requirement.
        approval_requirements.append("allow_git_mutations")
        blocked_actions.extend(["git add", "git commit", "git push"])
        required_actions.append(
            "Explicit human approval is required for any Git mutation (git add, git commit, git push)."
        )
        required_actions.append(
            "Confirm README.md and AI_USAGE.md are updated before the final commit per diminn-workflow v1.2."
        )
        if freshness_label in {"stale", "partially-stale", "missing-map"}:
            approval_requirements.append("allow_map_writes")
            warnings.append(
                f"map freshness is {freshness_label} prior to commit; consider approved map sync before committing"
            )

        if errors:
            status = "error"
            checkpoint_complete = False
            recovery_recommendation = "Resolve FlowMap errors before requesting commit approval."
        elif freshness_label in {"stale", "partially-stale"}:
            status = "stale"
            checkpoint_complete = False
            recovery_recommendation = "Review stale FlowMap artifacts before requesting explicit Git commit approval."
        else:
            status = "approval-required"
            checkpoint_complete = True
            recovery_recommendation = "Await explicit human approval before executing git add, git commit, or git push."

    elif checkpoint_name == "session-end":
        freshness_label = _load_status()
        _load_state()
        changes_data = _load_changes()
        extra_data["changes_summary"] = {
            "changed_count": len(changes_data.get("changed_paths", []) or []),
            "deleted_count": len(changes_data.get("deleted_paths", []) or []),
        }

        if not dry_run:
            if not approval.allow_handoff_writes:
                status = "approval-required"
                checkpoint_complete = False
                approval_requirements.append("allow_handoff_writes")
                blocked_actions.append("handoff_write")
                required_actions.append(
                    "Approve handoff writes via ApprovalPolicy(allow_handoff_writes=True) before writing GENERATED_HANDOFF.md."
                )
                recovery_recommendation = "Re-run with dry_run=True for preview or grant explicit allow_handoff_writes approval."
            else:
                write_resp, write_err = _safe_call(
                    "handoff_write",
                    lambda: active_adapter.handoff_write(task_focus=task or None, apply=True),
                )
                write_ok = _consume_response("handoff_write", write_resp, write_err)
                if write_ok and write_resp is not None:
                    extra_data["handoff_result"] = write_resp.get("data") or {}
                else:
                    blocked_actions.append("handoff_write")
        else:
            preview_resp, preview_err = _safe_call(
                "handoff_preview",
                lambda: active_adapter.handoff_preview(task_focus=task or None),
            )
            preview_ok = _consume_response("handoff_preview", preview_resp, preview_err)
            if preview_ok and preview_resp is not None:
                extra_data["handoff_preview"] = preview_resp.get("data") or {}
            else:
                has_partial_issue = True

        if freshness_label in {"stale", "partially-stale"} and not approval.allow_map_writes:
            approval_requirements.append("allow_map_writes")

        if status != "approval-required":
            if errors:
                status = "error"
                checkpoint_complete = False
                blocked_actions.append("session-end")
                recovery_recommendation = "Preserve existing handoff artifact and resolve errors before retrying session-end."
            else:
                status = _merge_status_for_freshness(
                    "ok", freshness_label, has_errors=False, has_partial_issue=has_partial_issue
                )
                if status in {"stale", "partial"}:
                    recovery_recommendation = "Review warnings before closing session; existing state is preserved."

    return _build_checkpoint_output(
        checkpoint_name=checkpoint_name,
        dry_run=dry_run,
        status=status,
        checkpoint_complete=checkpoint_complete,
        blocked_actions=blocked_actions,
        recovery_recommendation=recovery_recommendation,
        knowledge_queries=knowledge_queries,
        knowledge_results=knowledge_results,
        flowmap_freshness=flowmap_freshness,
        project_context=project_context,
        candidate_files=sorted(candidate_files),
        impact_analysis=impact_analysis,
        context_allocation=context_allocation,
        required_actions=required_actions,
        approval_requirements=approval_requirements,
        warnings=warnings,
        errors=errors,
        provenance=provenance,
        data=extra_data,
    )
