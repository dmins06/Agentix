"""Unit tests for Phase 5 deterministic context compaction (stdlib only)."""

from __future__ import annotations

import json
import unittest

from integration.contracts import IntegrationError
from integration.recovery.compaction import compact_recovery_context
from integration.recovery.contracts import (
    MANDATORY_COMPACTION_FIELDS,
    TOKEN_ESTIMATOR_LABEL,
    TRUST_LABEL,
    utf8_bytes,
)


def _full_mandatory_kwargs() -> dict:
    return {
        "objective": "Implement Phase 5 context recovery compaction",
        "constraints": ["Use Python 3.13 stdlib only", "Zero LLM calls"],
        "security_restrictions": ["Never use shell=True", "Never persist raw secrets"],
        "approval_boundaries": ["No memory deletes without approval"],
        "active_task": {"id": "T5-2-compaction", "status": "in-progress"},
        "incomplete_work": ["Wire compaction into recovery engine"],
        "failed_tests": [{"test": "test_budget_overflow", "error": "AssertionError"}],
        "blockers": ["Waiting on snapshot format confirmation"],
        "decisions": [{"id": "D-01", "decision": "Reuse integration.context_budget.allocate_budget"}],
        "snapshot_id": "snap-2026-12-22-001",
        "next_action": "Run python3 -W error -m unittest tests/recovery/test_compaction.py -v",
    }


def _canonical(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


class TestRecoveryCompaction(unittest.TestCase):
    def test_exact_duplicates_removed_and_distinct_constraints_kept(self) -> None:
        kwargs = _full_mandatory_kwargs()
        kwargs["constraints"] = [
            "Use Python 3.13 stdlib only",
            "Use Python 3.13 stdlib only",
            "Zero LLM calls",
            "Keep deterministic key ordering",
        ]
        kwargs["security_restrictions"] = [
            "Never use shell=True",
            "Use Python 3.13 stdlib only",  # Same wording, distinct mandatory field.
        ]
        kwargs["completed_work"] = ["Created module", "Created module", "Added docstrings"]
        kwargs["handoff_notes"] = ["Check edge cases", "Check edge cases"]

        result = compact_recovery_context(**kwargs)

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["required_retained"])
        self.assertEqual(result["duplicates_removed"], 3)
        self.assertEqual(
            result["compact_package"]["constraints"],
            [
                "Use Python 3.13 stdlib only",
                "Zero LLM calls",
                "Keep deterministic key ordering",
            ],
        )
        # Distinct mandatory field with identical text must still be preserved.
        self.assertIn("Use Python 3.13 stdlib only", result["compact_package"]["security"])
        self.assertEqual(
            result["compact_package"]["completed_work"],
            ["Created module", "Added docstrings"],
        )
        self.assertEqual(result["compact_package"]["handoff_notes"], ["Check edge cases"])

    def test_overlapping_source_ranges_consolidated(self) -> None:
        kwargs = _full_mandatory_kwargs()
        kwargs["file_refs"] = [
            {"path": "src/engine.py", "line_range": [10, 25], "symbol": "run"},
            {"path": "./src/engine.py", "line_range": [20, 40], "symbol": "validate"},
            "src/engine.py:41-55",
            {"path": "src/engine.py", "line_range": [100, 120]},
        ]

        result = compact_recovery_context(**kwargs)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["references_compacted"], 2)
        file_refs = [r for r in result["source_references"] if r["kind"] == "file"]
        self.assertEqual(len(file_refs), 1)
        self.assertEqual(file_refs[0]["path"], "src/engine.py")
        self.assertEqual(file_refs[0]["line_ranges"], [[10, 55], [100, 120]])
        self.assertEqual(file_refs[0]["symbols"], ["run", "validate"])

    def test_repeated_knowledge_refs_merged_and_full_doc_replaced(self) -> None:
        long_doc = "Full architecture specification. " * 40
        kwargs = _full_mandatory_kwargs()
        kwargs["knowledge_refs"] = [
            {
                "entry_id": "KB-042",
                "section": "budgeting",
                "version": "2.1",
                "content": long_doc,
            },
            {"entry_id": "KB-042", "section": "budgeting"},
            "KB-042#budgeting",
            {"entry_id": "KB-099", "section": "security", "body": "Very long policy " * 30},
        ]

        result = compact_recovery_context(**kwargs)

        self.assertEqual(result["status"], "ok")
        self.assertGreaterEqual(result["duplicates_removed"], 2)
        self.assertEqual(result["references_compacted"], 2)
        kb_refs = [r for r in result["source_references"] if r["kind"] == "knowledge"]
        self.assertEqual(len(kb_refs), 2)
        self.assertEqual(kb_refs[0]["entry_id"], "KB-042")
        self.assertEqual(kb_refs[0]["section"], "budgeting")
        self.assertEqual(kb_refs[0]["version"], "2.1")
        serialized = json.dumps(result["compact_package"], ensure_ascii=False)
        self.assertNotIn("Full architecture specification.", serialized)
        self.assertNotIn("Very long policy", serialized)
        self.assertLess(result["output_bytes"], result["input_bytes"])
        self.assertLess(result["compression_ratio"], 0.6)

    def test_full_source_body_replaced_by_symbol_and_range_ref(self) -> None:
        source_body = (
            "def compute_score(items: list[int]) -> int:\n"
            + "    total = sum(items)\n" * 40
            + "    return total\n"
        )
        kwargs = _full_mandatory_kwargs()
        kwargs["file_refs"] = [
            {"path": "integration/scoring.py", "line_range": [12, 55], "content": source_body}
        ]
        kwargs["symbol_refs"] = [
            {
                "path": "integration/scoring.py",
                "symbol": "compute_score",
                "line_range": [12, 55],
                "signature": "def compute_score(items: list[int]) -> int:",
                "body": source_body,
            }
        ]
        kwargs["decisions"] = [
            {
                "id": "D-02",
                "path": "integration/scoring.py",
                "line_range": [12, 55],
                "content": source_body,
            }
        ]

        result = compact_recovery_context(**kwargs)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["references_compacted"], 3)
        serialized = json.dumps(result["compact_package"], ensure_ascii=False)
        self.assertNotIn("total = sum(items)", serialized)
        file_ref = result["compact_package"]["file_refs"][0]
        self.assertEqual(file_ref["path"], "integration/scoring.py")
        self.assertEqual(file_ref["line_range"], [12, 55])
        self.assertEqual(file_ref["symbols"], ["compute_score"])
        self.assertTrue(file_ref["body_compacted"])
        sym_ref = result["compact_package"]["symbol_refs"][0]
        self.assertEqual(sym_ref["symbol"], "compute_score")
        self.assertEqual(sym_ref["line_range"], [12, 55])
        self.assertTrue(sym_ref["body_compacted"])

    def test_all_12_mandatory_fields_retained_and_unresolved_conflicts_kept(self) -> None:
        kwargs = _full_mandatory_kwargs()
        kwargs["conflicts"] = [
            {"id": "C-1", "category": "decision", "status": "unresolved", "detail": "Timeout mismatch"},
            {"id": "C-2", "category": "source-ref", "status": "resolved", "detail": "Already fixed"},
        ]

        result = compact_recovery_context(**kwargs)

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["required_retained"])
        self.assertEqual(result["required_fields_present"], sorted(MANDATORY_COMPACTION_FIELDS))
        self.assertEqual(result["missing_required_fields"], [])
        self.assertEqual(result["compact_package"]["trust"], TRUST_LABEL)
        self.assertEqual(len(result["unresolved_conflicts"]), 1)
        self.assertEqual(result["unresolved_conflicts"][0]["id"], "C-1")
        self.assertEqual(len(result["compact_package"]["conflicts"]), 1)

    def test_missing_mandatory_fields_reported(self) -> None:
        result = compact_recovery_context(objective="Only objective provided")

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["required_fields_present"], ["objective"])
        self.assertIn("snapshot_id", result["missing_required_fields"])
        self.assertIn("next_action", result["missing_required_fields"])
        self.assertIn("active_task", result["missing_required_fields"])

    def test_optional_items_shed_cleanly_under_tight_budget(self) -> None:
        kwargs = _full_mandatory_kwargs()
        kwargs["completed_work"] = ["Step A " + ("x" * 180), "Step B " + ("y" * 180)]
        kwargs["handoff_notes"] = ["Verbose note " + ("z" * 240)]
        kwargs["file_refs"] = [{"path": f"pkg/mod_{i}.py", "line_range": [1, 50]} for i in range(6)]
        kwargs["knowledge_refs"] = [{"entry_id": f"KB-{i:03d}", "section": "overview"} for i in range(5)]

        baseline = compact_recovery_context(**kwargs, budget_amount=8192)
        tight_budget = baseline["required_bytes"] + 80
        tight = compact_recovery_context(**kwargs, budget_amount=tight_budget, budget_unit="bytes")

        self.assertEqual(tight["status"], "partial")
        self.assertTrue(tight["required_retained"])
        self.assertEqual(tight["required_fields_present"], sorted(MANDATORY_COMPACTION_FIELDS))
        self.assertEqual(tight["missing_required_fields"], [])
        self.assertLessEqual(tight["output_bytes"], tight_budget)
        self.assertGreater(len(tight["omitted_items"]), 0)
        self.assertLess(tight["optional_retained_count"], baseline["optional_retained_count"])
        self.assertNotIn("handoff_notes", tight["compact_package"])

    def test_mandatory_overflow_returns_insufficient_budget_without_truncation(self) -> None:
        kwargs = _full_mandatory_kwargs()
        baseline = compact_recovery_context(**kwargs, budget_amount=8192)
        too_small = baseline["required_bytes"] - 10

        result = compact_recovery_context(**kwargs, budget_amount=too_small, budget_unit="bytes")

        self.assertEqual(result["status"], "insufficient-budget")
        self.assertFalse(result["required_retained"])
        self.assertEqual(result["output_bytes"], 0)
        self.assertEqual(result["required_bytes"], baseline["required_bytes"])
        self.assertEqual(result["shortfall_bytes"], 10)
        self.assertEqual(result["compact_package"], {"trust": TRUST_LABEL})
        self.assertEqual(result["required_fields_present"], [])
        self.assertIsInstance(result["recommendation"], str)
        self.assertIn(str(baseline["required_bytes"]), result["recommendation"])
        self.assertGreater(len(result["omitted_items"]), 0)

    def test_negative_headroom_returns_insufficient_budget(self) -> None:
        kwargs = _full_mandatory_kwargs()
        result = compact_recovery_context(
            **kwargs,
            budget_amount=200,
            reserve_output=150,
            safety_margin=100,
            budget_unit="bytes",
        )

        self.assertEqual(result["status"], "insufficient-budget")
        self.assertFalse(result["required_retained"])
        expected_min = 150 + 100 + result["required_bytes"]
        self.assertIn(str(expected_min), result["recommendation"])

    def test_unicode_and_vietnamese_utf8_byte_accuracy(self) -> None:
        vn_objective = "Khôi phục ngữ cảnh xác định với kiểm thử bảo mật và giới hạn bộ nhớ"
        vn_constraint = "Không cắt cụt dữ liệu tiếng Việt — đảm bảo đếm byte UTF-8 chính xác"
        kwargs = _full_mandatory_kwargs()
        kwargs["objective"] = vn_objective
        kwargs["constraints"] = [vn_constraint]

        self.assertGreater(utf8_bytes(vn_objective), len(vn_objective))
        result = compact_recovery_context(**kwargs, budget_amount=8192, budget_unit="bytes")

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["compact_package"]["objective"], vn_objective)
        self.assertEqual(result["compact_package"]["constraints"], [vn_constraint])
        # Exact UTF-8 bytes must strictly exceed character length sum of the mandatory texts.
        expected_min_bytes = utf8_bytes(vn_objective) + utf8_bytes(vn_constraint)
        self.assertGreater(result["output_bytes"], expected_min_bytes)
        # Tight budget measured in UTF-8 bytes (not Python char count) must reject overflow.
        char_count_only = len(vn_objective)
        utf8_only_check = compact_recovery_context(
            objective=vn_objective,
            budget_amount=char_count_only,
            budget_unit="bytes",
        )
        self.assertEqual(utf8_only_check["status"], "insufficient-budget")
        self.assertEqual(utf8_only_check["required_bytes"], utf8_bytes(vn_objective))

    def test_explicit_bytes_vs_tokens_units_and_custom_tokenizer(self) -> None:
        kwargs = _full_mandatory_kwargs()

        by_bytes = compact_recovery_context(**kwargs, budget_amount=1024, budget_unit="bytes")
        by_tokens_est = compact_recovery_context(**kwargs, budget_amount=256, budget_unit="tokens")

        self.assertEqual(by_bytes["budget_unit"], "bytes")
        self.assertEqual(by_bytes["budget_bytes"], 1024)
        self.assertEqual(by_bytes["token_measurement"], "estimated")
        self.assertEqual(by_bytes["token_estimator"], TOKEN_ESTIMATOR_LABEL)

        self.assertEqual(by_tokens_est["budget_unit"], "tokens")
        self.assertEqual(by_tokens_est["budget_bytes"], 1024)
        self.assertEqual(by_tokens_est["token_measurement"], "estimated")
        self.assertEqual(by_tokens_est["token_estimator"], TOKEN_ESTIMATOR_LABEL)

        # Ensure 100 bytes != 100 tokens.
        tiny_bytes = compact_recovery_context(**kwargs, budget_amount=100, budget_unit="bytes")
        hundred_tokens = compact_recovery_context(**kwargs, budget_amount=100, budget_unit="tokens")
        self.assertEqual(tiny_bytes["status"], "insufficient-budget")
        self.assertEqual(hundred_tokens["budget_bytes"], 400)

        def fake_word_tokenizer(text: str) -> int:
            return len(text.split())

        by_tokenizer = compact_recovery_context(
            **kwargs,
            budget_amount=200,
            budget_unit="tokens",
            tokenizer_fn=fake_word_tokenizer,
        )
        self.assertEqual(by_tokenizer["status"], "ok")
        self.assertEqual(by_tokenizer["token_measurement"], "tokenizer")
        self.assertEqual(by_tokenizer["token_estimator"], "tokenizer:fake_word_tokenizer")
        self.assertEqual(by_tokenizer["effective_budget_tokens"], 200)
        self.assertGreater(by_tokenizer["used_tokens"], 0)

        with self.assertRaises(IntegrationError):
            compact_recovery_context(**kwargs, budget_amount=100, budget_unit="chars")

    def test_secret_redaction_and_forbidden_keys_stripped(self) -> None:
        aws_key = "AKIA" + "0123456789ABCDEF"
        gh_tok = "ghp_" + "AbCdEfGhIjKlMnOpQrStUvWx"
        api_key = "sk-" + "proj_1234567890abcdef1234"
        kwargs = _full_mandatory_kwargs()
        kwargs["objective"] = f"Fix auth leak with {aws_key} and Bearer supersecretbearervalue1234"
        kwargs["handoff_notes"] = [
            f"token={gh_tok}",
            f"api={api_key}",
            "client_secret='my_super_secret_value'",
        ]
        kwargs["active_task"] = {
            "id": "T5-2",
            "raw_transcript": "MUST BE DROPPED",
            "hidden_reasoning": "MUST BE DROPPED",
            "auth_token": "very_secret_auth_token_12345",
        }

        result = compact_recovery_context(**kwargs)
        dumped = _canonical(result)

        for leaked in (aws_key, gh_tok, api_key, "supersecretbearervalue1234", "my_super_secret_value", "very_secret_auth_token_12345", "raw_transcript", "hidden_reasoning", "MUST BE DROPPED"):
            self.assertNotIn(leaked, dumped)
        self.assertIn("[REDACTED_AWS_KEY]", dumped)
        self.assertIn("[REDACTED_GH_TOKEN]", dumped)
        self.assertIn("[REDACTED_API_KEY]", dumped)

    def test_contradictory_test_evidence_emits_warning(self) -> None:
        kwargs = _full_mandatory_kwargs()
        kwargs["test_evidence"] = {"status": "passed", "passed": 5, "failed": 2}

        result = compact_recovery_context(**kwargs)

        self.assertEqual(result["status"], "ok")
        self.assertTrue(any("contradictory passed claim" in w for w in result["warnings"]))

    def test_determinism_across_repeated_calls_and_shuffled_refs(self) -> None:
        kwargs_a = _full_mandatory_kwargs()
        kwargs_a["file_refs"] = [
            {"path": "b.py", "line_range": [10, 20]},
            {"path": "a.py", "line_range": [1, 15]},
            {"path": "a.py", "line_range": [10, 30]},
        ]
        kwargs_a["knowledge_refs"] = ["KB-002#beta", "KB-001#alpha"]

        kwargs_b = _full_mandatory_kwargs()
        kwargs_b["file_refs"] = list(reversed(kwargs_a["file_refs"]))
        kwargs_b["knowledge_refs"] = list(reversed(kwargs_a["knowledge_refs"]))

        res_1 = compact_recovery_context(**kwargs_a)
        res_2 = compact_recovery_context(**kwargs_a)
        res_3 = compact_recovery_context(**kwargs_b)

        self.assertEqual(_canonical(res_1), _canonical(res_2))
        self.assertEqual(
            _canonical(res_1["compact_package"]),
            _canonical(res_3["compact_package"]),
        )
        self.assertEqual(
            _canonical({"refs": res_1["source_references"]}),
            _canonical({"refs": res_3["source_references"]}),
        )


if __name__ == "__main__":
    unittest.main()
