"""Unit tests for integration.adapter.AgentixAdapter."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from integration.adapter import AgentixAdapter, _apply_test_evidence_guard
from integration.contracts import (
    INTEGRATION_STATUSES,
    TRUST_LABEL,
    ApprovalPolicy,
)


def _init_temp_repo(base: Path) -> Path:
    repo = base / "repo"
    repo.mkdir()
    (repo / "app").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "core.py").write_text(
        "def compute(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )
    (repo / "app" / "main.py").write_text(
        "from app.core import compute\n\ndef run() -> int:\n    return compute(41)\n",
        encoding="utf-8",
    )
    (repo / ".agentix").mkdir()
    return repo


class TestAgentixAdapterReadOnlyRealRepo(unittest.TestCase):
    """Read-only verification against the real Agentix repository."""

    def setUp(self) -> None:
        self.adapter = AgentixAdapter(REPO_ROOT, use_subprocess=False)

    def test_knowledge_search_and_get(self) -> None:
        res = self.adapter.knowledge_search("agent reliability", domain="llm-agents", top_k=3)
        self.assertIn(res["status"], INTEGRATION_STATUSES)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["trust"], TRUST_LABEL)
        self.assertTrue(res["knowledge_results"])
        self.assertTrue(res["provenance"])
        for row in res["knowledge_results"]:
            self.assertEqual(row["trust"], TRUST_LABEL)

        entry_id = res["knowledge_results"][0]["id"]
        got = self.adapter.knowledge_get(entry_id, mode="summary", budget=8192)
        self.assertEqual(got["status"], "ok")
        self.assertEqual(got["trust"], TRUST_LABEL)
        self.assertEqual(got["data"]["id"], entry_id)

        missing = self.adapter.knowledge_get("does-not-exist-entry-xyz")
        self.assertEqual(missing["status"], "no-results")

        empty = self.adapter.knowledge_search("zzzxyznonexistenttoken12345")
        self.assertEqual(empty["status"], "no-results")

    def test_flowmap_read_only_methods(self) -> None:
        status = self.adapter.flowmap_status()
        self.assertIn(status["status"], INTEGRATION_STATUSES)
        self.assertEqual(status["trust"], TRUST_LABEL)
        self.assertIn("freshness_status", status["flowmap_freshness"])

        changes = self.adapter.flowmap_changes()
        self.assertEqual(changes["status"], "ok")
        self.assertIn("changed_paths", changes["data"])

        syms = self.adapter.flowmap_symbols("integration/contracts.py")
        self.assertEqual(syms["status"], "ok")
        self.assertEqual(syms["candidate_files"], ["integration/contracts.py"])
        self.assertTrue(syms["candidate_symbols"])

        deps = self.adapter.flowmap_dependencies("integration/contracts.py", direction="both")
        self.assertEqual(deps["status"], "ok")
        self.assertEqual(deps["data"]["node"], "integration/contracts.py")

        impact = self.adapter.flowmap_impact()
        self.assertEqual(impact["status"], "ok")
        self.assertIn("changed_files", impact["impact_analysis"])

        drift = self.adapter.flowmap_drift()
        self.assertEqual(drift["status"], "ok")
        self.assertIn("findings", drift["data"])

        ctx = self.adapter.flowmap_context(
            "Inspect contracts",
            explicit_files=("integration/contracts.py",),
            budget_bytes=4096,
            loading_level="signatures",
        )
        self.assertIn(ctx["status"], INTEGRATION_STATUSES)
        self.assertIn("budget_bytes", ctx["context_allocation"])

        state = self.adapter.flowmap_state()
        self.assertIn(state["status"], {"ok", "partial"})
        self.assertIn("test_evidence", state["data"])

        preview = self.adapter.handoff_preview(task_focus="Read-only preview test")
        self.assertEqual(preview["status"], "ok")
        self.assertFalse(preview["data"]["applied"])

    def test_cache_prevents_duplicate_invocations(self) -> None:
        self.adapter.clear_cache()
        start_hits = self.adapter.stats["cache_hits"]
        start_k = self.adapter.stats["knowledge_calls"]
        start_f = self.adapter.stats["flowmap_calls"]

        r1 = self.adapter.knowledge_search("agent reliability", domain="llm-agents", top_k=2)
        r2 = self.adapter.knowledge_search("agent reliability", domain="llm-agents", top_k=2)
        self.assertEqual(r1, r2)
        self.assertEqual(self.adapter.stats["knowledge_calls"], start_k + 1)

        s1 = self.adapter.flowmap_status()
        s2 = self.adapter.flowmap_status()
        self.assertEqual(s1, s2)
        self.assertEqual(self.adapter.stats["flowmap_calls"], start_f + 1)
        self.assertGreaterEqual(self.adapter.stats["cache_hits"], start_hits + 2)

        # Mutating returned copy must not corrupt cache.
        s1["warnings"].append("mutated-by-caller")
        s3 = self.adapter.flowmap_status()
        self.assertNotIn("mutated-by-caller", s3["warnings"])

        # Clearing cache triggers a fresh engine call.
        self.adapter.clear_cache()
        self.adapter.flowmap_status()
        self.assertEqual(self.adapter.stats["flowmap_calls"], start_f + 2)

    def test_subprocess_mode_knowledge_and_flowmap(self) -> None:
        sub = AgentixAdapter(REPO_ROOT, use_subprocess=True, timeout_s=20.0)
        k_res = sub.knowledge_search("agent reliability", domain="llm-agents", top_k=2)
        self.assertEqual(k_res["status"], "ok")
        self.assertEqual(k_res["trust"], TRUST_LABEL)
        self.assertTrue(k_res["knowledge_results"])

        f_res = sub.flowmap_status()
        self.assertIn(f_res["status"], INTEGRATION_STATUSES)
        self.assertIn("freshness_status", f_res["flowmap_freshness"])
        self.assertGreaterEqual(sub.stats["subprocesses_run"], 2)


class TestAgentixAdapterSafetyAndErrors(unittest.TestCase):
    """Isolated temp-repo tests for missing engines, errors, gates, L2 guard, and traversal."""

    def test_missing_engines_return_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = _init_temp_repo(base)
            empty_k = base / "no-knowledge"
            empty_f = base / "no-flowmap"
            for use_sub in (False, True):
                adapter = AgentixAdapter(
                    repo,
                    use_subprocess=use_sub,
                    knowledge_root=empty_k,
                    flowmap_root=empty_f,
                )
                self.assertEqual(adapter.knowledge_search("test")["status"], "unavailable")
                self.assertEqual(adapter.knowledge_get("entry-a")["status"], "unavailable")
                self.assertEqual(adapter.flowmap_status()["status"], "unavailable")
                self.assertEqual(adapter.flowmap_changes()["status"], "unavailable")
                self.assertEqual(adapter.flowmap_symbols()["status"], "unavailable")
                self.assertEqual(adapter.flowmap_dependencies()["status"], "unavailable")
                self.assertEqual(adapter.flowmap_impact()["status"], "unavailable")
                self.assertEqual(adapter.flowmap_drift()["status"], "unavailable")
                self.assertEqual(adapter.flowmap_state()["status"], "unavailable")
                self.assertEqual(adapter.flowmap_context("task")["status"], "unavailable")
                self.assertEqual(adapter.flowmap_sync(mode="dry-run")["status"], "unavailable")
                self.assertEqual(adapter.handoff_preview()["status"], "unavailable")

    def test_malformed_json_and_timeout_return_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = _init_temp_repo(base)
            fake_k = base / "fake-k"
            fake_f = base / "fake-f"
            (fake_k / "scripts").mkdir(parents=True)
            (fake_f / "scripts").mkdir(parents=True)
            (fake_k / "catalog.json").write_text("{}", encoding="utf-8")

            # Malformed JSON output (not valid JSON)
            (fake_k / "scripts" / "search.py").write_text(
                "import sys\nprint('{not-json')\n",
                encoding="utf-8",
            )
            # Strict JSON rejects NaN constants
            (fake_f / "scripts" / "flowmap.py").write_text(
                "import sys\nprint('{\"freshness_status\": NaN}')\n",
                encoding="utf-8",
            )
            adapter = AgentixAdapter(
                repo,
                use_subprocess=True,
                timeout_s=5.0,
                knowledge_root=fake_k,
                flowmap_root=fake_f,
            )
            k_bad = adapter.knowledge_search("test")
            self.assertEqual(k_bad["status"], "error")
            self.assertTrue(k_bad["errors"])

            f_bad = adapter.flowmap_status()
            self.assertEqual(f_bad["status"], "error")
            self.assertTrue(f_bad["errors"])

            # Timeout simulation -> must return status="error", never ok.
            import subprocess as sp

            with mock.patch(
                "integration.adapter.subprocess.run",
                side_effect=sp.TimeoutExpired(cmd=["python3", "search.py"], timeout=0.1),
            ):
                k_to = adapter.knowledge_search("timeout-check")
                self.assertEqual(k_to["status"], "error")
                self.assertIn("timed out", k_to["errors"][0])

                f_to = adapter.flowmap_status()
                self.assertEqual(f_to["status"], "error")
                self.assertIn("timed out", f_to["errors"][0])

    def test_approval_gates_block_unapproved_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_temp_repo(Path(tmp))
            adapter = AgentixAdapter(
                repo,
                approval=ApprovalPolicy(),  # all False by default
                knowledge_root=REPO_ROOT / "skills" / "agentix-knowledge",
                flowmap_root=REPO_ROOT / "skills" / "agentix-flowmap",
            )
            sync_res = adapter.flowmap_sync(mode="apply")
            self.assertEqual(sync_res["status"], "approval-required")
            self.assertIn("allow_map_writes", sync_res["approval_requirements"])
            self.assertFalse((repo / ".agentix" / "snapshots" / "current.json").exists())

            handoff_res = adapter.handoff_write(task_focus="blocked test", apply=True)
            self.assertEqual(handoff_res["status"], "approval-required")
            self.assertIn("allow_handoff_writes", handoff_res["approval_requirements"])
            self.assertFalse((repo / ".agentix" / "generated" / "GENERATED_HANDOFF.md").exists())

            # With explicit approval on isolated temp repo, writes succeed cleanly.
            approved = AgentixAdapter(
                repo,
                approval=ApprovalPolicy(allow_map_writes=True, allow_handoff_writes=True),
                knowledge_root=REPO_ROOT / "skills" / "agentix-knowledge",
                flowmap_root=REPO_ROOT / "skills" / "agentix-flowmap",
            )
            sync_ok = approved.flowmap_sync(mode="apply", full=True)
            self.assertEqual(sync_ok["status"], "ok")
            self.assertTrue((repo / ".agentix" / "snapshots" / "current.json").is_file())

            handoff_ok = approved.handoff_write(task_focus="approved write", apply=True)
            self.assertEqual(handoff_ok["status"], "ok")
            self.assertTrue(handoff_ok["data"]["applied"])
            self.assertTrue((repo / ".agentix" / "generated" / "GENERATED_HANDOFF.md").is_file())

    def test_l2_guard_downgrades_contradictory_test_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_temp_repo(Path(tmp))
            state_path = repo / ".agentix" / "STATE.json"
            state_path.write_text(
                json.dumps(
                    {
                        "project": "TempProj",
                        "phase": "test",
                        "test_evidence": {
                            "command": "pytest",
                            "status": "passed",
                            "passed": 10,
                            "failed": 2,
                            "skipped": 0,
                            "snapshot_id": "abc123",
                        },
                    }
                ),
                encoding="utf-8",
            )
            for use_sub in (False, True):
                adapter = AgentixAdapter(
                    repo,
                    use_subprocess=use_sub,
                    knowledge_root=REPO_ROOT / "skills" / "agentix-knowledge",
                    flowmap_root=REPO_ROOT / "skills" / "agentix-flowmap",
                )
                res = adapter.flowmap_state()
                self.assertEqual(res["status"], "partial")
                ev = res["data"]["test_evidence"]
                self.assertEqual(ev["status"], "invalid")
                self.assertTrue(ev["stale"])
                self.assertTrue(any("invalid" in w for w in res["warnings"]))

        # Also check passed==0 contradiction directly via helper.
        sample = {"test_evidence": {"status": "passed", "passed": 0, "failed": 0, "stale": False}}
        warnings = _apply_test_evidence_guard(sample)
        self.assertEqual(sample["test_evidence"]["status"], "invalid")
        self.assertTrue(sample["test_evidence"]["stale"])
        self.assertTrue(warnings)

    def test_path_traversal_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_temp_repo(Path(tmp))
            adapter = AgentixAdapter(
                repo,
                knowledge_root=REPO_ROOT / "skills" / "agentix-knowledge",
                flowmap_root=REPO_ROOT / "skills" / "agentix-flowmap",
            )
            sym_bad = adapter.flowmap_symbols("../etc/passwd")
            self.assertEqual(sym_bad["status"], "error")
            self.assertTrue(sym_bad["errors"])

            dep_bad = adapter.flowmap_dependencies("../etc/passwd")
            self.assertEqual(dep_bad["status"], "error")
            self.assertTrue(dep_bad["errors"])

            ctx_bad = adapter.flowmap_context("escape", explicit_files=("../etc/passwd",))
            self.assertEqual(ctx_bad["status"], "error")

            k_bad = adapter.knowledge_get("../etc/passwd")
            self.assertEqual(k_bad["status"], "error")

            # Symlink escape rejected
            outside = Path(tmp) / "outside.py"
            outside.write_text("SECRET = 'x'\n", encoding="utf-8")
            link = repo / "app" / "escape.py"
            os.symlink(outside, link)
            sym_link = adapter.flowmap_symbols("app/escape.py")
            self.assertEqual(sym_link["status"], "error")

    def test_secret_redaction_on_engine_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_temp_repo(Path(tmp))
            fake_k = Path(tmp) / "fake-k"
            (fake_k / "scripts").mkdir(parents=True)
            (fake_k / "catalog.json").write_text("{}", encoding="utf-8")
            fake_payload = {
                "status": "ok",
                "results": [
                    {
                        "id": "demo",
                        "path": "references/demo.md",
                        "summary": "token sk-1234567890abcdefghijklmnop",
                        "verification_status": "verified",
                    }
                ],
                "budget_bytes": 4096,
                "output_bytes": 120,
                "estimated_tokens": 30,
            }
            (fake_k / "scripts" / "search.py").write_text(
                f"import json\nprint(json.dumps({fake_payload!r}))\n",
                encoding="utf-8",
            )
            adapter = AgentixAdapter(
                repo,
                use_subprocess=True,
                knowledge_root=fake_k,
                flowmap_root=Path(tmp) / "no-flowmap",
            )
            res = adapter.knowledge_search("demo")
            self.assertEqual(res["status"], "ok")
            summary = res["knowledge_results"][0]["summary"]
            self.assertNotIn("sk-1234567890", summary)
            self.assertIn("[REDACTED_API_KEY]", summary)


if __name__ == "__main__":
    unittest.main()
