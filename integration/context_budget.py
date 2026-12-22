"""Deterministic context budget accounting and progressive shedding (stdlib only)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from integration.contracts import (
    TOKEN_ESTIMATOR_LABEL,
    TRUST_LABEL,
    ContextItem,
    IntegrationError,
    approx_tokens_from_bytes,
    budget_to_bytes,
    redact_sensitive,
    utf8_bytes,
)

COMPONENT_SOURCE_TYPES: tuple[str, ...] = (
    "constraint",
    "conversation-history",
    "decision",
    "dependency",
    "handoff",
    "knowledge",
    "map",
    "source",
    "state",
    "symbol",
    "test",
    "tool-result",
    "workflow",
)

_SIGNATURE_PREFIXES: tuple[str, ...] = (
    "# ",
    "## ",
    "### ",
    "def ",
    "async def ",
    "class ",
    "Summary:",
    "Purpose:",
    "Returns:",
    "Signature:",
)


def _is_required(entry: dict[str, Any]) -> bool:
    return bool(entry["required"] or entry["priority"] == 0)


def _measure_tokens(text: str, tokenizer_fn: Callable[[str], int]) -> int:
    count = tokenizer_fn(text)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise IntegrationError(
            f"tokenizer_fn must return a non-negative integer, got {count!r}"
        )
    return count


def _tokenizer_label(tokenizer_fn: Callable[[str], int]) -> str:
    name = getattr(tokenizer_fn, "__name__", "")
    if isinstance(name, str) and name.isidentifier():
        return f"tokenizer:{name}"
    return "custom tokenizer"


def _empty_component_bytes() -> dict[str, int]:
    return {source_type: 0 for source_type in COMPONENT_SOURCE_TYPES}


def _compute_component_bytes(entries: list[dict[str, Any]]) -> dict[str, int]:
    totals = _empty_component_bytes()
    for entry in entries:
        key = str(entry["source_type"])
        totals[key] = totals.get(key, 0) + int(entry["bytes"])
    return dict(sorted(totals.items()))


def _to_omitted_record(entry: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        "item_id": entry["item_id"],
        "priority": entry["priority"],
        "source_type": entry["source_type"],
        "source_ref": entry["source_ref"],
        "section_or_symbol": entry["section_or_symbol"],
        "line_range": entry["line_range"],
        "snapshot_id": entry["snapshot_id"],
        "freshness_status": entry["freshness_status"],
        "selection_reason": entry["selection_reason"],
        "required": _is_required(entry),
        "trust": TRUST_LABEL,
        "bytes": entry["bytes"],
        "estimated_tokens": entry["estimated_tokens"],
        "compacted": bool(entry.get("compacted", False)),
        "reason": reason,
    }


def _compact_text(content: str) -> str | None:
    lines = content.splitlines()
    if len(lines) <= 1:
        return None
    kept: list[str] = []
    seen: set[str] = set()
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if not kept:
            kept.append(line.rstrip())
            seen.add(stripped)
            continue
        if stripped in seen:
            continue
        if stripped.startswith(_SIGNATURE_PREFIXES):
            kept.append(line.rstrip())
            seen.add(stripped)
            if len(kept) >= 3:
                break
    if not kept:
        return None
    if len(kept) >= len([ln for ln in lines if ln.strip()]):
        return None
    return "\n".join(kept) + "\n[... compacted]"


def _can_compact(entry: dict[str, Any]) -> bool:
    if _is_required(entry):
        return False
    if entry["priority"] not in (2, 3):
        return False
    if entry["source_type"] in {"constraint", "workflow"}:
        return False
    if entry.get("compacted", False):
        return False
    explicit = entry.get("_compactable")
    if explicit is False:
        return False
    line_count = len(entry["content"].splitlines())
    if explicit is True:
        return line_count > 1
    return line_count > 2


def _finalize_entry(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if not k.startswith("_")}


def _prepare_entries(
    items: list[ContextItem],
    *,
    use_tokenizer: bool,
    tokenizer_fn: Callable[[str], int] | None,
    token_measurement: str,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, ContextItem):
            raise IntegrationError(
                f"expected ContextItem at index {idx}, got {type(item).__name__}"
            )
        if isinstance(item.priority, bool) or not isinstance(item.priority, int):
            raise IntegrationError(
                f"item {item.item_id!r} priority must be an integer, got {item.priority!r}"
            )
        data = item.to_dict()
        safe_content = redact_sensitive(data["content"])
        n_bytes = utf8_bytes(safe_content)
        data["content"] = safe_content
        data["bytes"] = n_bytes
        data["trust"] = TRUST_LABEL
        data["compacted"] = False
        data["token_measurement"] = token_measurement
        if use_tokenizer and tokenizer_fn is not None:
            tok_count = _measure_tokens(safe_content, tokenizer_fn)
            data["tokens"] = tok_count
            data["estimated_tokens"] = tok_count
        else:
            data["estimated_tokens"] = approx_tokens_from_bytes(n_bytes)
        data["_compactable"] = getattr(item, "compactable", None)
        data["_orig_index"] = idx
        prepared.append(data)
    prepared.sort(key=lambda e: (e["priority"], e["source_type"], e["item_id"], e["_orig_index"]))
    return prepared


def allocate_budget(
    items: list[ContextItem],
    *,
    budget_amount: int,
    budget_unit: str = "bytes",
    reserve_output: int = 0,
    safety_margin: int = 0,
    task_category: str = "general",
    tokenizer_fn: Callable[[str], int] | None = None,
) -> dict[str, Any]:
    """Allocate context items into an explicit budget using deterministic shedding.

    Explicitly distinguishes ``budget_unit="bytes"`` from ``budget_unit="tokens"``.
    Never silently truncates or drops mandatory (``required=True`` or ``priority==0``)
    items. Makes zero LLM or network calls.
    """
    budget_bytes, _ = budget_to_bytes(budget_amount, budget_unit)
    reserve_output_bytes, _ = budget_to_bytes(reserve_output, budget_unit)
    safety_margin_bytes, _ = budget_to_bytes(safety_margin, budget_unit)

    use_tokenizer = bool(tokenizer_fn is not None and budget_unit == "tokens")
    token_measurement = "tokenizer" if use_tokenizer else "estimated"
    token_estimator = (
        _tokenizer_label(tokenizer_fn)
        if use_tokenizer and tokenizer_fn is not None
        else TOKEN_ESTIMATOR_LABEL
    )

    effective_budget_bytes = budget_bytes - reserve_output_bytes - safety_margin_bytes
    effective_budget_tokens = (
        budget_amount - reserve_output - safety_margin if use_tokenizer else None
    )

    prepared = _prepare_entries(
        items,
        use_tokenizer=use_tokenizer,
        tokenizer_fn=tokenizer_fn,
        token_measurement=token_measurement,
    )

    warnings: list[str] = []
    omitted: list[dict[str, Any]] = []

    if effective_budget_bytes < 0:
        required_bytes = sum(e["bytes"] for e in prepared if _is_required(e))
        headroom_shortfall = abs(effective_budget_bytes)
        min_needed_bytes = reserve_output_bytes + safety_margin_bytes + required_bytes
        for entry in prepared:
            omitted.append(_to_omitted_record(entry, "insufficient-budget-headroom"))
        omitted.sort(key=lambda e: (e["priority"], e["source_type"], e["item_id"], e["reason"]))
        warnings.append(
            f"effective budget is negative ({effective_budget_bytes} bytes); "
            f"headroom shortfall is {headroom_shortfall} bytes "
            f"(minimum budget needed: {min_needed_bytes} bytes)"
        )
        result: dict[str, Any] = {
            "status": "insufficient-budget",
            "task_category": task_category,
            "budget_unit": budget_unit,
            "budget_amount": budget_amount,
            "budget_bytes": budget_bytes,
            "reserve_output": reserve_output,
            "reserve_output_bytes": reserve_output_bytes,
            "safety_margin": safety_margin,
            "safety_margin_bytes": safety_margin_bytes,
            "effective_budget_bytes": effective_budget_bytes,
            "used_bytes": 0,
            "required_bytes": required_bytes,
            "shortfall_bytes": headroom_shortfall + required_bytes,
            "estimated_tokens": 0,
            "token_measurement": token_measurement,
            "token_estimator": token_estimator,
            "component_bytes": _empty_component_bytes(),
            "selected_items": [],
            "omitted_items": omitted,
            "deduplicated_count": 0,
            "compacted_count": 0,
            "required_retained": False,
            "recommendation": (
                f"Increase budget to at least {min_needed_bytes} bytes or reduce "
                "reserve_output, safety_margin, or mandatory scope."
            ),
            "warnings": warnings,
        }
        if effective_budget_tokens is not None:
            result["effective_budget_tokens"] = effective_budget_tokens
            result["used_tokens"] = 0
        return result

    def _cost(entry: dict[str, Any]) -> int:
        return int(entry["tokens"]) if use_tokenizer else int(entry["bytes"])

    def _limit() -> int:
        if use_tokenizer and effective_budget_tokens is not None:
            return effective_budget_tokens
        return effective_budget_bytes

    def _fits(entries: list[dict[str, Any]]) -> bool:
        return sum(_cost(e) for e in entries) <= _limit()

    # Step 1: Remove exact duplicates (keeping distinct priority==0 constraints).
    active: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_contents: set[str] = set()
    deduplicated_count = 0

    for entry in prepared:
        item_id = entry["item_id"]
        norm_content = entry["content"].strip()
        if item_id in seen_ids:
            deduplicated_count += 1
            omitted.append(_to_omitted_record(entry, "duplicate-item-id"))
            continue
        if entry["priority"] == 0:
            # Keep distinct P0 constraints even if wording is identical or similar.
            seen_ids.add(item_id)
            if norm_content:
                seen_contents.add(norm_content)
            active.append(entry)
            continue
        if norm_content and norm_content in seen_contents:
            deduplicated_count += 1
            omitted.append(_to_omitted_record(entry, "duplicate-content"))
            continue
        seen_ids.add(item_id)
        if norm_content:
            seen_contents.add(norm_content)
        active.append(entry)

    dropped_non_dup = False
    compacted_any = False

    # Step 2: Drop optional priority==4 background items while over budget.
    if not _fits(active):
        p4_candidates = sorted(
            [e for e in active if e["priority"] >= 4 and not _is_required(e)],
            key=lambda e: (-e["priority"], -_cost(e), e["source_type"], e["item_id"]),
        )
        drop_ids: set[str] = set()
        for candidate in p4_candidates:
            if _fits([e for e in active if e["item_id"] not in drop_ids]):
                break
            drop_ids.add(candidate["item_id"])
            omitted.append(_to_omitted_record(candidate, "dropped-optional-p4"))
            dropped_non_dup = True
        if drop_ids:
            active = [e for e in active if e["item_id"] not in drop_ids]

    # Step 3: Compact priority==3 then priority==2 multi-line items if still over budget.
    if not _fits(active):
        for target_priority in (3, 2):
            if _fits(active):
                break
            compact_candidates = sorted(
                [e for e in active if e["priority"] == target_priority and _can_compact(e)],
                key=lambda e: (-_cost(e), e["source_type"], e["item_id"]),
            )
            for candidate in compact_candidates:
                if _fits(active):
                    break
                compacted_text = _compact_text(candidate["content"])
                if compacted_text is None:
                    continue
                new_bytes = utf8_bytes(compacted_text)
                if new_bytes >= candidate["bytes"]:
                    continue
                if use_tokenizer and tokenizer_fn is not None:
                    new_tokens = _measure_tokens(compacted_text, tokenizer_fn)
                    if new_tokens >= candidate["tokens"]:
                        continue
                    candidate["tokens"] = new_tokens
                    candidate["estimated_tokens"] = new_tokens
                else:
                    candidate["estimated_tokens"] = approx_tokens_from_bytes(new_bytes)
                candidate["original_bytes"] = candidate["bytes"]
                candidate["content"] = compacted_text
                candidate["bytes"] = new_bytes
                candidate["compacted"] = True
                compacted_any = True

    # Step 4: Drop remaining non-required items in reverse priority order (3, 2, 1).
    if not _fits(active):
        for target_priority in (3, 2, 1):
            if _fits(active):
                break
            drop_candidates = sorted(
                [
                    e
                    for e in active
                    if e["priority"] == target_priority and not _is_required(e)
                ],
                key=lambda e: (-_cost(e), e["source_type"], e["item_id"]),
            )
            drop_ids = set()
            for candidate in drop_candidates:
                if _fits([e for e in active if e["item_id"] not in drop_ids]):
                    break
                drop_ids.add(candidate["item_id"])
                omitted.append(_to_omitted_record(candidate, f"dropped-p{target_priority}"))
                dropped_non_dup = True
            if drop_ids:
                active = [e for e in active if e["item_id"] not in drop_ids]

    # Step 5: Never silently truncate or drop required/P0 items.
    required_entries = [e for e in active if _is_required(e)]
    required_bytes = sum(e["bytes"] for e in required_entries)

    if not _fits(active):
        for entry in active:
            reason = (
                "exceeds-effective-budget-required"
                if _is_required(entry)
                else "dropped-over-budget"
            )
            omitted.append(_to_omitted_record(entry, reason))
        omitted.sort(key=lambda e: (e["priority"], e["source_type"], e["item_id"], e["reason"]))
        shortfall_bytes = max(0, required_bytes - effective_budget_bytes)
        min_budget_bytes = required_bytes + reserve_output_bytes + safety_margin_bytes
        if use_tokenizer and effective_budget_tokens is not None:
            required_tokens = sum(int(e["tokens"]) for e in required_entries)
            shortfall_tokens = max(0, required_tokens - effective_budget_tokens)
            warnings.append(
                f"mandatory items require {required_tokens} tokens ({required_bytes} bytes), "
                f"exceeding effective budget of {effective_budget_tokens} tokens "
                f"({effective_budget_bytes} bytes); no required items were truncated"
            )
            recommendation = (
                f"Increase token budget by at least {shortfall_tokens} tokens "
                f"(or narrow task scope/constraints) so mandatory items fit without truncation."
            )
        else:
            warnings.append(
                f"mandatory items require {required_bytes} bytes, exceeding effective budget "
                f"of {effective_budget_bytes} bytes by {shortfall_bytes} bytes; "
                "no required items were truncated"
            )
            recommendation = (
                f"Increase budget to at least {min_budget_bytes} bytes "
                f"(+{shortfall_bytes} bytes headroom) or narrow task scope/constraints."
            )
        result = {
            "status": "insufficient-budget",
            "task_category": task_category,
            "budget_unit": budget_unit,
            "budget_amount": budget_amount,
            "budget_bytes": budget_bytes,
            "reserve_output": reserve_output,
            "reserve_output_bytes": reserve_output_bytes,
            "safety_margin": safety_margin,
            "safety_margin_bytes": safety_margin_bytes,
            "effective_budget_bytes": effective_budget_bytes,
            "used_bytes": 0,
            "required_bytes": required_bytes,
            "shortfall_bytes": shortfall_bytes,
            "estimated_tokens": 0,
            "token_measurement": token_measurement,
            "token_estimator": token_estimator,
            "component_bytes": _empty_component_bytes(),
            "selected_items": [],
            "omitted_items": omitted,
            "deduplicated_count": deduplicated_count,
            "compacted_count": 0,
            "required_retained": False,
            "recommendation": recommendation,
            "warnings": warnings,
        }
        if effective_budget_tokens is not None:
            result["effective_budget_tokens"] = effective_budget_tokens
            result["used_tokens"] = 0
            result["required_tokens"] = sum(int(e["tokens"]) for e in required_entries)
        return result

    active.sort(key=lambda e: (e["priority"], e["source_type"], e["item_id"], e["_orig_index"]))
    omitted.sort(key=lambda e: (e["priority"], e["source_type"], e["item_id"], e["reason"]))

    used_bytes = sum(e["bytes"] for e in active)
    if use_tokenizer:
        used_tokens = sum(int(e["tokens"]) for e in active)
        estimated_tokens = used_tokens
    else:
        used_tokens = None
        estimated_tokens = approx_tokens_from_bytes(used_bytes)

    compacted_count = sum(1 for e in active if e.get("compacted", False))
    status = "partial" if (dropped_non_dup or compacted_any) else "ok"

    result = {
        "status": status,
        "task_category": task_category,
        "budget_unit": budget_unit,
        "budget_amount": budget_amount,
        "budget_bytes": budget_bytes,
        "reserve_output": reserve_output,
        "reserve_output_bytes": reserve_output_bytes,
        "safety_margin": safety_margin,
        "safety_margin_bytes": safety_margin_bytes,
        "effective_budget_bytes": effective_budget_bytes,
        "used_bytes": used_bytes,
        "required_bytes": required_bytes,
        "estimated_tokens": estimated_tokens,
        "token_measurement": token_measurement,
        "token_estimator": token_estimator,
        "component_bytes": _compute_component_bytes(active),
        "selected_items": [_finalize_entry(e) for e in active],
        "omitted_items": omitted,
        "deduplicated_count": deduplicated_count,
        "compacted_count": compacted_count,
        "required_retained": True,
        "recommendation": None,
        "warnings": warnings,
    }
    if effective_budget_tokens is not None and used_tokens is not None:
        result["effective_budget_tokens"] = effective_budget_tokens
        result["used_tokens"] = used_tokens
    return result
