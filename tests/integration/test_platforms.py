"""Unit tests for platform capability contracts and local Antigravity probes."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from integration.contracts import IntegrationError, dumps_deterministic
from integration.platforms import (
    CAPABILITY_KEYS,
    CAPABILITY_STATUSES,
    PLATFORM_DESCRIPTORS,
    AntigravityAdapter,
    get_platform_descriptor,
    list_platform_descriptors,
    make_capability,
    probe_executables,
)


EXPECTED_SKILLS = ("agentix-flowmap", "agentix-knowledge", "diminn-workflow")
REPO_ROOT = Path(__file__).resolve().parents[2]


class PlatformBaseTests(unittest.TestCase):
    def test_capability_keys_and_statuses(self) -> None:
        self.assertEqual(
            CAPABILITY_KEYS,
            (
                "skill_loading",
                "tool_invocation",
                "local_command_exec",
                "subagent_exec",
                "structured_outputs",
                "context_budget_visibility",
                "mcp_support",
                "approval_handling",
                "session_recovery",
            ),
        )
        self.assertEqual(CAPABILITY_STATUSES, frozenset({"supported", "unsupported", "unverified"}))

    def test_make_capability_validation(self) -> None:
        self.assertEqual(
            make_capability("unverified", " not tested "),
            {"evidence": "not tested", "status": "unverified"},
        )
        with self.assertRaises(IntegrationError):
            make_capability("assumed", "bad status")
        with self.assertRaises(IntegrationError):
            make_capability("supported", "   ")

    def test_compatibility_descriptors_all_unverified(self) -> None:
        self.assertEqual(sorted(PLATFORM_DESCRIPTORS), ["claude-code", "codex", "gemini-cli"])
        descriptors = list_platform_descriptors()
        self.assertEqual([d["platform_id"] for d in descriptors], ["claude-code", "codex", "gemini-cli"])
        for desc in descriptors:
            self.assertEqual(desc["adapter_type"], "contract-descriptor")
            self.assertFalse(desc["verified_at_runtime"])
            self.assertEqual(set(desc["capabilities"]), set(CAPABILITY_KEYS))
            for key, entry in desc["capabilities"].items():
                with self.subTest(platform=desc["platform_id"], capability=key):
                    self.assertEqual(entry["status"], "unverified")
                    self.assertTrue(entry["evidence"])
            # Strict deterministic JSON check
            parsed = json.loads(dumps_deterministic(desc))
            self.assertEqual(parsed["platform_id"], desc["platform_id"])

    def test_unknown_platform_descriptor_rejected(self) -> None:
        with self.assertRaises(IntegrationError):
            get_platform_descriptor("unknown-agent")

    def test_probe_executables_missing_git_and_python(self) -> None:
        with mock.patch("integration.platforms.base.shutil.which", return_value=None), \
             mock.patch("integration.platforms.base.sys.executable", ""):
            result = probe_executables()
        self.assertFalse(result["git"]["found"])
        self.assertIsNone(result["git"]["path"])
        self.assertFalse(result["python"]["found"])
        self.assertIsNone(result["python"]["path"])

    def test_no_hardcoded_home_paths_in_platform_modules(self) -> None:
        for rel in ("integration/platforms/base.py", "integration/platforms/antigravity.py"):
            content = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("/home/", content, f"hardcoded /home/ path found in {rel}")
            self.assertNotIn("dmin", content, f"hardcoded username found in {rel}")


class AntigravityAdapterTests(unittest.TestCase):
    def _create_skills(self, base: Path, names: tuple[str, ...]) -> None:
        for name in names:
            skill_file = base / name / "SKILL.md"
            skill_file.parent.mkdir(parents=True, exist_ok=True)
            skill_file.write_text(f"---\nname: {name}\ndescription: test\n---\n", encoding="utf-8")

    def test_probe_with_isolated_temp_repo_and_skills_home(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            skills_home = Path(tmp) / "skills_home"
            self._create_skills(root / "skills", EXPECTED_SKILLS)
            self._create_skills(skills_home, EXPECTED_SKILLS[:2])

            with mock.patch("integration.platforms.base.importlib.util.find_spec", return_value=None):
                report = AntigravityAdapter(root, skills_home=skills_home).probe()

        self.assertEqual(report["platform_id"], "antigravity")
        self.assertEqual(report["adapter_type"], "local-probe")
        self.assertFalse(report["verified_at_runtime"])
        self.assertEqual(set(report["capabilities"]), set(CAPABILITY_KEYS))
        self.assertEqual(report["capabilities"]["skill_loading"]["status"], "supported")
        self.assertEqual(report["capabilities"]["structured_outputs"]["status"], "supported")
        self.assertEqual(report["capabilities"]["context_budget_visibility"]["status"], "unsupported")
        self.assertEqual(report["capabilities"]["mcp_support"]["status"], "unsupported")
        self.assertEqual(report["capabilities"]["tool_invocation"]["status"], "unverified")
        self.assertEqual(report["capabilities"]["subagent_exec"]["status"], "unverified")
        self.assertEqual(report["capabilities"]["approval_handling"]["status"], "unverified")
        self.assertEqual(report["capabilities"]["session_recovery"]["status"], "unverified")
        self.assertTrue(report["skills_home"]["exists"])
        self.assertTrue(report["skills_home"]["is_override"])
        self.assertEqual(report["skills_home"]["found_skills"], ["agentix-flowmap", "agentix-knowledge"])
        self.assertEqual(report["skills_home"]["missing_skills"], ["diminn-workflow"])

    def test_probe_partial_and_empty_repo_skills(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_root = Path(tmp) / "empty"
            partial_root = Path(tmp) / "partial"
            missing_home = Path(tmp) / "no_such_home"
            empty_root.mkdir()
            self._create_skills(partial_root / "skills", ("agentix-knowledge",))

            empty_report = AntigravityAdapter(empty_root, skills_home=missing_home).probe()
            partial_report = AntigravityAdapter(partial_root, skills_home=missing_home).probe()

        self.assertEqual(empty_report["capabilities"]["skill_loading"]["status"], "unsupported")
        self.assertFalse(empty_report["skills_home"]["exists"])
        self.assertEqual(partial_report["capabilities"]["skill_loading"]["status"], "unverified")

    def test_probe_missing_executables_mocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            skills_home = Path(tmp) / "skills_home"

            with mock.patch("integration.platforms.base.shutil.which", return_value=None):
                no_git = AntigravityAdapter(root, skills_home=skills_home).probe()
            self.assertEqual(no_git["capabilities"]["local_command_exec"]["status"], "unverified")

            with mock.patch("integration.platforms.base.sys.executable", ""), \
                 mock.patch("integration.platforms.base.shutil.which", return_value=None):
                no_both = AntigravityAdapter(root, skills_home=skills_home).probe()
            self.assertEqual(no_both["capabilities"]["local_command_exec"]["status"], "unsupported")

    def test_probe_mcp_sdk_present_remains_unverified(self) -> None:
        fake_spec = mock.Mock(origin="/virtual/site-packages/mcp/__init__.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            with mock.patch("integration.platforms.base.importlib.util.find_spec", return_value=fake_spec):
                report = AntigravityAdapter(root, skills_home=Path(tmp) / "home").probe()
        self.assertTrue(report["runtime"]["mcp_sdk"]["installed"])
        self.assertEqual(report["capabilities"]["mcp_support"]["status"], "unverified")
        self.assertIn("not verified at runtime", report["capabilities"]["mcp_support"]["evidence"])

    def test_real_repo_probe_is_read_only_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = AntigravityAdapter(REPO_ROOT, skills_home=Path(tmp) / "skills_home")
            first = adapter.probe()
            second = adapter.probe()
        self.assertEqual(dumps_deterministic(first), dumps_deterministic(second))
        self.assertEqual(first["capabilities"]["skill_loading"]["status"], "supported")
        self.assertEqual(len(first["repo_skills"]["found"]), 3)


if __name__ == "__main__":
    unittest.main()
