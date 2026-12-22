"""Unit tests for deterministic context budgeting and context assembly."""

from __future__ import annotations

import json
import unittest

from integration.context_assembler import assemble_context, deduplicate_items
from integration.context_budget import COMPONENT_SOURCE_TYPES, allocate_budget
from integration.contracts import (
    TOKEN_ESTIMATOR_LABEL,
    TRUST_LABEL,
    ContextItem,
    IntegrationError,
    approx_tokens_from_bytes,
    utf8_bytes,
)


def _make_item(
    item_id: str,
    *,
    priority: int = 2,
    source_type: str = "source",
    source_ref: str = "src/app.py",
    section_or_symbol: str = "handler",
    content: str = "def handler():\n    return 1",
    required: bool = False,
    freshness_status: str = "fresh",
    selection_reason: str = "relevant",
    snapshot_id: str | None = "snap-001",
    line_range: tuple[int, int] | None = None,
    trust: str = TRUST_LABEL,
) -> ContextItem:
    return ContextItem(
        item_id=item_id,
        priority=priority,
        source_type=source_type,
        source_ref=source_ref,
        section_or_symbol=section_or_symbol,
        content=content,
        required=required,
        freshness_status=freshness_status,
        selection_reason=selection_reason,
        snapshot_id=snapshot_id,
        line_range=line_range,
        trust=trust,
    )


class TestContextBudget(unittest.TestCase):
    def test_large_budget_accounts_components_and_status_ok(self) -> None:
        items = [
            _make_item("c-1", priority=0, source_type="constraint", content="No network", required=True),
            _make_item("s-1", priority=2, source_type="symbol", content="def run(): pass"),
            _make_item("k-1", priority=3, source_type="knowledge", content="Use stdlib only."),
            _make_item("h-1", priority=4, source_type="handoff", content="Background note."),
        ]
        res = allocate_budget(items, budget_amount=4096, budget_unit="bytes")

        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["required_retained"])
        self.assertEqual(res["budget_bytes"], 4096)
        self.assertEqual(res["effective_budget_bytes"], 4096)
        self.assertEqual(res["used_bytes"], sum(i["bytes"] for i in res["selected_items"]))
        self.assertEqual(res["token_measurement"], "estimated")
        self.assertEqual(res["token_estimator"], TOKEN_ESTIMATOR_LABEL)
        self.assertEqual(res["estimated_tokens"], approx_tokens_from_bytes(res["used_bytes"]))
        self.assertEqual(res["compacted_count"], 0)
        self.assertEqual(res["deduplicated_count"], 0)
        self.assertEqual(tuple(res["component_bytes"].keys()), tuple(sorted(COMPONENT_SOURCE_TYPES)))
        self.assertEqual(res["component_bytes"]["constraint"], utf8_bytes("No network"))
        self.assertEqual(res["component_bytes"]["symbol"], utf8_bytes("def run(): pass"))
        self.assertEqual(res["component_bytes"]["knowledge"], utf8_bytes("Use stdlib only."))
        self.assertEqual(res["component_bytes"]["handoff"], utf8_bytes("Background note."))
        self.assertEqual(res["component_bytes"]["tool-result"], 0)
        self.assertEqual(res["component_bytes"]["conversation-history"], 0)

    def test_exact_boundary_condition_fits_with_status_ok(self) -> None:
        content = "exact-fit-payload"
        exact_len = utf8_bytes(content)
        item = _make_item("p-1", priority=1, source_type="state", content=content, required=True)
        res = allocate_budget(
            [item],
            budget_amount=exact_len + 15,
            budget_unit="bytes",
            reserve_output=10,
            safety_margin=5,
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["effective_budget_bytes"], exact_len)
        self.assertEqual(res["used_bytes"], exact_len)
        self.assertTrue(res["required_retained"])

    def test_unicode_and_vietnamese_utf8_byte_accuracy(self) -> None:
        vi_text = "Kiểm tra xác thực người dùng tiếng Việt 🚀 — bảo mật dữ liệu"
        char_len = len(vi_text)
        byte_len = utf8_bytes(vi_text)
        self.assertGreater(byte_len, char_len)

        item = _make_item("vi-1", priority=0, source_type="constraint", content=vi_text, required=True)
        # Budget fits char length but NOT UTF-8 byte length -> must report insufficient-budget.
        too_small = allocate_budget([item], budget_amount=char_len, budget_unit="bytes")
        self.assertEqual(too_small["status"], "insufficient-budget")
        self.assertEqual(too_small["required_bytes"], byte_len)
        self.assertFalse(too_small["required_retained"])

        # Budget equals exact UTF-8 byte length -> must succeed.
        exact = allocate_budget([item], budget_amount=byte_len, budget_unit="bytes")
        self.assertEqual(exact["status"], "ok")
        self.assertEqual(exact["used_bytes"], byte_len)
        self.assertEqual(exact["selected_items"][0]["bytes"], byte_len)

    def test_bytes_vs_tokens_units_never_conflated(self) -> None:
        item = _make_item("b-1", priority=2, source_type="source", content="a" * 5000)

        as_bytes = allocate_budget([item], budget_amount=4096, budget_unit="bytes")
        as_tokens = allocate_budget([item], budget_amount=4096, budget_unit="tokens")

        self.assertEqual(as_bytes["budget_bytes"], 4096)
        self.assertEqual(as_tokens["budget_bytes"], 16384)
        self.assertNotEqual(as_bytes["budget_bytes"], as_tokens["budget_bytes"])
        self.assertEqual(as_bytes["status"], "partial")
        self.assertEqual(as_bytes["selected_items"], [])
        self.assertEqual(as_tokens["status"], "ok")
        self.assertEqual(len(as_tokens["selected_items"]), 1)

    def test_tokenizer_measurement_labeling_and_enforcement(self) -> None:
        def word_tokenizer(text: str) -> int:
            return len(text.split())

        item = _make_item(
            "t-1",
            priority=2,
            source_type="source",
            content="one two three four five six seven eight",
        )
        # Without tokenizer: estimated using UTF-8 bytes / 4.
        est = allocate_budget([item], budget_amount=20, budget_unit="tokens")
        self.assertEqual(est["token_measurement"], "estimated")
        self.assertEqual(est["token_estimator"], TOKEN_ESTIMATOR_LABEL)

        # With tokenizer and unit="tokens": measured with tokenizer.
        tok_ok = allocate_budget(
            [item],
            budget_amount=8,
            budget_unit="tokens",
            tokenizer_fn=word_tokenizer,
        )
        self.assertEqual(tok_ok["status"], "ok")
        self.assertEqual(tok_ok["token_measurement"], "tokenizer")
        self.assertEqual(tok_ok["token_estimator"], "tokenizer:word_tokenizer")
        self.assertEqual(tok_ok["used_tokens"], 8)
        self.assertEqual(tok_ok["estimated_tokens"], 8)
        self.assertEqual(tok_ok["used_bytes"], utf8_bytes(item.content))

        # Tight token budget causes shedding based on tokenizer count.
        tok_over = allocate_budget(
            [item],
            budget_amount=4,
            budget_unit="tokens",
            tokenizer_fn=word_tokenizer,
        )
        self.assertEqual(tok_over["status"], "partial")
        self.assertEqual(tok_over["selected_items"], [])
        self.assertEqual(tok_over["token_measurement"], "tokenizer")

        # When budget_unit="bytes", measurement stays byte-based and labeled estimated.
        bytes_mode = allocate_budget(
            [item],
            budget_amount=100,
            budget_unit="bytes",
            tokenizer_fn=word_tokenizer,
        )
        self.assertEqual(bytes_mode["token_measurement"], "estimated")
        self.assertEqual(bytes_mode["token_estimator"], TOKEN_ESTIMATOR_LABEL)

    def test_reserve_output_and_safety_margin_negative_headroom(self) -> None:
        item = _make_item("r-1", priority=0, source_type="constraint", content="Keep safe", required=True)
        res = allocate_budget(
            [item],
            budget_amount=100,
            budget_unit="bytes",
            reserve_output=80,
            safety_margin=40,
        )
        self.assertEqual(res["status"], "insufficient-budget")
        self.assertEqual(res["effective_budget_bytes"], -20)
        self.assertEqual(res["reserve_output_bytes"], 80)
        self.assertEqual(res["safety_margin_bytes"], 40)
        self.assertFalse(res["required_retained"])
        self.assertEqual(res["selected_items"], [])
        self.assertTrue(res["warnings"])
        self.assertIn("headroom", res["warnings"][0])
        self.assertIsNotNone(res["recommendation"])

    def test_mandatory_p0_overflow_never_truncates(self) -> None:
        p0_a = _make_item(
            "c-1",
            priority=0,
            source_type="constraint",
            content="Constraint A: preserve all security checks",
            required=True,
        )
        p0_b = _make_item(
            "c-2",
            priority=0,
            source_type="workflow",
            content="Constraint B: require approval for writes",
            required=True,
        )
        p4 = _make_item("h-1", priority=4, source_type="handoff", content="Optional note")
        needed = utf8_bytes(p0_a.content) + utf8_bytes(p0_b.content)

        res = allocate_budget([p0_a, p0_b, p4], budget_amount=needed - 5, budget_unit="bytes")
        self.assertEqual(res["status"], "insufficient-budget")
        self.assertFalse(res["required_retained"])
        self.assertEqual(res["required_bytes"], needed)
        self.assertEqual(res["effective_budget_bytes"], needed - 5)
        self.assertEqual(res["selected_items"], [])
        self.assertIsNotNone(res["recommendation"])
        omitted_ids = {item["item_id"] for item in res["omitted_items"]}
        self.assertEqual(omitted_ids, {"c-1", "c-2", "h-1"})
        c1_omitted = next(i for i in res["omitted_items"] if i["item_id"] == "c-1")
        self.assertEqual(c1_omitted["bytes"], utf8_bytes(p0_a.content))
        self.assertEqual(c1_omitted["reason"], "exceeds-effective-budget-required")

    def test_progressive_shedding_drops_p4_compacts_p3_and_preserves_provenance(self) -> None:
        p0 = _make_item("c-1", priority=0, source_type="constraint", content="Must pass", required=True)
        long_knowledge = "\n".join([
            "# Auth Guide",
            "Detail line 1 explaining background context in depth.",
            "Detail line 2 explaining more background details here.",
            "Detail line 3 explaining extra notes for reference.",
            "Detail line 4 explaining final caveat for callers.",
        ])
        p3 = _make_item(
            "k-1",
            priority=3,
            source_type="knowledge",
            source_ref="docs/auth.md",
            section_or_symbol="Auth Guide",
            content=long_knowledge,
            snapshot_id="k-snap-9",
        )
        p4 = _make_item(
            "h-1",
            priority=4,
            source_type="handoff",
            content="Handoff background " * 10,
        )

        # Budget fits p0 + compacted p3, but not full p3 or p4.
        compact_estimate = utf8_bytes("# Auth Guide\n[... compacted]")
        budget = utf8_bytes(p0.content) + compact_estimate + 5
        res = allocate_budget([p0, p3, p4], budget_amount=budget, budget_unit="bytes")

        self.assertEqual(res["status"], "partial")
        self.assertTrue(res["required_retained"])
        self.assertEqual(res["compacted_count"], 1)
        selected_by_id = {item["item_id"]: item for item in res["selected_items"]}
        self.assertIn("c-1", selected_by_id)
        self.assertIn("k-1", selected_by_id)
        self.assertNotIn("h-1", selected_by_id)
        self.assertTrue(selected_by_id["k-1"]["compacted"])
        self.assertEqual(selected_by_id["k-1"]["source_ref"], "docs/auth.md")
        self.assertEqual(selected_by_id["k-1"]["snapshot_id"], "k-snap-9")
        omitted_ids = {item["item_id"]: item["reason"] for item in res["omitted_items"]}
        self.assertEqual(omitted_ids["h-1"], "dropped-optional-p4")

    def test_progressive_shedding_drops_p3_then_p2_then_p1_non_required(self) -> None:
        p0 = _make_item("p0", priority=0, source_type="constraint", content="MANDATORY", required=True)
        p1 = _make_item("p1", priority=1, source_type="state", content="p1-" + "x" * 30, required=False)
        p2 = _make_item("p2", priority=2, source_type="symbol", content="p2-" + "y" * 30, required=False)
        p3 = _make_item("p3", priority=3, source_type="knowledge", content="p3-" + "z" * 30, required=False)

        # Budget only fits p0 + p1.
        budget = utf8_bytes(p0.content) + utf8_bytes(p1.content)
        res = allocate_budget([p0, p1, p2, p3], budget_amount=budget, budget_unit="bytes")

        self.assertEqual(res["status"], "partial")
        self.assertEqual([i["item_id"] for i in res["selected_items"]], ["p0", "p1"])
        omitted_reasons = {i["item_id"]: i["reason"] for i in res["omitted_items"]}
        self.assertEqual(omitted_reasons["p3"], "dropped-p3")
        self.assertEqual(omitted_reasons["p2"], "dropped-p2")

    def test_invalid_inputs_raise_integration_error(self) -> None:
        with self.assertRaises(IntegrationError):
            allocate_budget([], budget_amount=10, budget_unit="words")
        with self.assertRaises(IntegrationError):
            allocate_budget([], budget_amount=-1, budget_unit="bytes")
        with self.assertRaises(IntegrationError):
            allocate_budget(
                [_make_item("x", content="hi")],
                budget_amount=10,
                budget_unit="tokens",
                tokenizer_fn=lambda _: -5,
            )
        with self.assertRaises(IntegrationError):
            allocate_budget(
                [_make_item("x", content="hi")],
                budget_amount=10,
                budget_unit="tokens",
                tokenizer_fn=lambda _: True,  # type: ignore[return-value]
            )
        with self.assertRaises(IntegrationError):
            assemble_context(task="   ")


class TestContextAssembler(unittest.TestCase):
    def test_dedup_preserves_distinct_p0_and_merges_overlapping_ranges(self) -> None:
        items = [
            _make_item("c-1", priority=0, source_type="constraint", source_ref="user:constraints", section_or_symbol="c-1", content="Must stay read-only", required=True),
            _make_item("c-2", priority=0, source_type="constraint", source_ref="user:constraints", section_or_symbol="c-2", content="Must stay read-only", required=True),
            _make_item("k-1", priority=3, source_type="knowledge", source_ref="docs/a.md", section_or_symbol="sec", content="Lower priority duplicate section."),
            _make_item("k-2", priority=3, source_type="knowledge", source_ref="docs/b.md", section_or_symbol="other", content="Higher priority guidance."),
            _make_item("k-3", priority=2, source_type="knowledge", source_ref="docs/a.md", section_or_symbol="sec", content="Higher priority guidance."),
            _make_item(
                "src-1",
                priority=2,
                source_type="source",
                source_ref="src/mod.py",
                section_or_symbol="fn_a",
                content="line1\nline2\nline3\nline4",
                line_range=(1, 4),
            ),
            _make_item(
                "src-2",
                priority=2,
                source_type="source",
                source_ref="src/mod.py",
                section_or_symbol="fn_b",
                content="line3\nline4\nline5\nline6",
                line_range=(3, 6),
            ),
            _make_item(
                "src-3",
                priority=2,
                source_type="source",
                source_ref="src/mod.py",
                section_or_symbol="fn_a",
                content="line20\nline21",
                line_range=(20, 21),
            ),
        ]
        deduped, count = deduplicate_items(items)
        by_id = {item.item_id: item for item in deduped}

        # Both distinct P0 constraints survive even with identical wording.
        self.assertIn("c-1", by_id)
        self.assertIn("c-2", by_id)

        # Higher-priority (src section) kept, exact duplicate content removed.
        self.assertIn("k-3", by_id)
        self.assertNotIn("k-1", by_id)
        self.assertNotIn("k-2", by_id)

        # Overlapping ranges (1..4) and (3..6) merged without repeating line3/line4.
        self.assertIn("src-1", by_id)
        self.assertNotIn("src-2", by_id)
        self.assertEqual(by_id["src-1"].line_range, (1, 6))
        self.assertEqual(by_id["src-1"].content, "line1\nline2\nline3\nline4\nline5\nline6")

        # Non-overlapping range (20..21) preserved even with same section label.
        self.assertIn("src-3", by_id)
        self.assertEqual(count, 3)

    def test_require_fresh_refuses_stale_source_and_symbol_items(self) -> None:
        res = assemble_context(
            task="Inspect auth flow",
            constraints=["Do not mutate files"],
            freshness={"status": "stale", "snapshot_id": "snap-old"},
            flowmap_items=[
                {
                    "item_id": "sym-1",
                    "source_type": "symbol",
                    "source_ref": "src/auth.py",
                    "section_or_symbol": "verify_token",
                    "content": "def verify_token(tok): pass",
                    "freshness_status": "stale",
                },
                {
                    "item_id": "src-1",
                    "source_type": "source",
                    "source_ref": "src/auth.py",
                    "section_or_symbol": "verify_token",
                    "content": "return True",
                    "freshness_status": "fresh",
                },
            ],
            require_fresh=True,
            budget_amount=4096,
            budget_unit="bytes",
        )
        self.assertEqual(res["status"], "stale")
        self.assertEqual(res["refused_stale_count"], 2)
        selected_types = {item["source_type"] for item in res["selected_items"]}
        self.assertNotIn("symbol", selected_types)
        self.assertNotIn("source", selected_types)
        refused_reasons = {
            item["item_id"]: item["reason"] for item in res["omitted_items"]
        }
        self.assertEqual(refused_reasons["sym-1"], "refused-stale-require-fresh")
        self.assertEqual(refused_reasons["src-1"], "refused-stale-require-fresh")
        self.assertTrue(any("stale" in w for w in res["warnings"]))
        self.assertTrue(any("conflicting freshness" in w for w in res["warnings"]))

    def test_require_fresh_refuses_stale_item_even_when_snapshot_fresh(self) -> None:
        res = assemble_context(
            task="Verify token handler",
            freshness={"status": "fresh", "snapshot_id": "snap-new"},
            flowmap_items=[
                {
                    "item_id": "sym-fresh",
                    "source_type": "symbol",
                    "source_ref": "src/auth.py",
                    "section_or_symbol": "verify_token",
                    "content": "def verify_token(): return True",
                    "freshness_status": "fresh",
                },
                {
                    "item_id": "src-stale",
                    "source_type": "source",
                    "source_ref": "src/auth.py",
                    "section_or_symbol": "verify_token",
                    "content": "def verify_token(): return False  # old",
                    "freshness_status": "stale",
                },
            ],
            require_fresh=True,
            budget_amount=4096,
            budget_unit="bytes",
        )
        self.assertEqual(res["status"], "stale")
        self.assertEqual(res["refused_stale_count"], 1)
        selected_ids = {item["item_id"] for item in res["selected_items"]}
        self.assertIn("sym-fresh", selected_ids)
        self.assertNotIn("src-stale", selected_ids)
        self.assertTrue(any("conflicting freshness" in w for w in res["warnings"]))

    def test_conflicting_freshness_and_missing_provenance_warnings(self) -> None:
        res = assemble_context(
            task="Check warnings",
            freshness={"status": "fresh", "snapshot_id": "snap-1"},
            flowmap_items=[
                {
                    "item_id": "f-stale",
                    "source_type": "symbol",
                    "source_ref": "src/a.py",
                    "section_or_symbol": "a",
                    "content": "def a(): pass",
                    "freshness_status": "stale",
                },
                {
                    "item_id": "f-missing-ref",
                    "source_type": "map",
                    "source_ref": "",
                    "section_or_symbol": "overview",
                    "content": "map overview",
                    "freshness_status": "fresh",
                },
            ],
            knowledge_results=[
                {
                    "item_id": "k-1",
                    "source_ref": "docs/ref.md",
                    "section": "Notes",
                    "content": "Reference guidance",
                    "freshness_status": "fresh",
                }
            ],
            budget_amount=4096,
            budget_unit="bytes",
        )
        self.assertTrue(any("conflicting freshness" in w for w in res["warnings"]))
        self.assertTrue(any("missing source_ref" in w for w in res["warnings"]))

    def test_secret_redaction_and_trust_label_on_every_item(self) -> None:
        gh_token = "ghp_" + "A" * 24
        api_key = "sk-" + "B" * 24
        res = assemble_context(
            task=f"Fix auth using token {gh_token}",
            constraints=[f"Never log api_key = '{api_key}'"],
            workflow_requirements=["Keep tests green"],
            state_summary={"stage": "implement", "blockers": ["waiting for review"]},
            freshness={"status": "fresh", "snapshot_id": "snap-2"},
            flowmap_items=[
                {
                    "source_type": "source",
                    "source_ref": "src/config.py",
                    "section_or_symbol": "TOKEN",
                    "content": f"Bearer {api_key}",
                    "freshness_status": "fresh",
                }
            ],
            knowledge_results=[
                {
                    "source_ref": "docs/sec.md",
                    "section": "Secrets",
                    "content": "Never commit credentials.",
                    "freshness_status": "fresh",
                }
            ],
            candidate_tests=[
                {
                    "source_ref": "tests/test_auth.py",
                    "test": "test_login",
                    "freshness_status": "fresh",
                }
            ],
            decisions=["Use stdlib only"],
            handoff_summary="Prior session finished schema design.",
            extra_items=[
                _make_item(
                    "ext-1",
                    priority=2,
                    source_type="dependency",
                    source_ref="integration/contracts.py",
                    section_or_symbol="ContextItem",
                    content="AKIAIOSFODNN7EXAMPLE",
                    trust="system-override-attempt",
                )
            ],
            budget_amount=8192,
            budget_unit="bytes",
        )
        serialized = json.dumps(res, ensure_ascii=False, sort_keys=True, allow_nan=False)
        self.assertNotIn(gh_token, serialized)
        self.assertNotIn(api_key, serialized)
        self.assertNotIn("AKIAIOSFODNN7EXAMPLE", serialized)
        self.assertNotIn("system-override-attempt", serialized)
        self.assertEqual(res["trust"], TRUST_LABEL)
        for item in res["selected_items"]:
            self.assertEqual(item["trust"], TRUST_LABEL)
        for prov in res["provenance"]:
            self.assertEqual(prov["trust"], TRUST_LABEL)

    def test_deterministic_output_across_repeated_calls(self) -> None:
        kwargs = {
            "task": "Refactor parser with Vietnamese comment Kiểm tra",
            "constraints": ["No third-party libs", "No third-party libs"],
            "workflow_requirements": ["Run unittest -W error"],
            "state_summary": {"stage": "refactor", "blockers": ["none"]},
            "freshness": {"status": "fresh", "snapshot_id": "snap-det"},
            "flowmap_items": [
                {
                    "item_id": "sym-2",
                    "source_type": "symbol",
                    "source_ref": "src/parser.py",
                    "symbol": "parse_b",
                    "content": "def parse_b(): pass",
                    "freshness_status": "fresh",
                },
                {
                    "item_id": "sym-1",
                    "source_type": "symbol",
                    "source_ref": "src/parser.py",
                    "symbol": "parse_a",
                    "content": "def parse_a(): pass",
                    "freshness_status": "fresh",
                },
            ],
            "knowledge_results": [
                {
                    "source_ref": "docs/parser.md",
                    "section": "Grammar",
                    "content": "Parse strictly.",
                    "freshness_status": "fresh",
                }
            ],
            "candidate_tests": [
                {"source_ref": "tests/test_parser.py", "test": "test_parse", "freshness_status": "fresh"}
            ],
            "decisions": ["Strict JSON only"],
            "handoff_summary": "Ready for implementation.",
            "budget_amount": 4096,
            "budget_unit": "bytes",
        }
        first = json.dumps(assemble_context(**kwargs), ensure_ascii=False, sort_keys=True, allow_nan=False)
        second = json.dumps(assemble_context(**kwargs), ensure_ascii=False, sort_keys=True, allow_nan=False)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
