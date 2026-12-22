"""Local Antigravity platform capability probe (read-only, OS-portable)."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

from integration.contracts import IntegrationError, SCHEMA_VERSION, safe_repo_path
from integration.platforms.base import (
    PlatformAdapter,
    make_capability,
    probe_executables,
    probe_mcp_sdk,
    validate_capabilities,
)


EXPECTED_SKILLS: tuple[str, ...] = (
    "agentix-flowmap",
    "agentix-knowledge",
    "diminn-workflow",
)


class AntigravityAdapter(PlatformAdapter):
    """Read-only probe for local Antigravity environment capabilities.

    Only checks observed local filesystem/runtime facts. Does not claim live
    MCP attachment, provider-level context-budget visibility, subagent runtime
    guarantees, or host approval enforcement unless actually verified.
    """

    platform_id = "antigravity"
    display_name = "Antigravity"

    def __init__(self, repo_root: Path, *, skills_home: Path | None = None) -> None:
        self.repo_root = Path(repo_root).resolve()
        self._skills_home_override = skills_home is not None
        self.skills_home = (
            Path(skills_home).expanduser().resolve()
            if skills_home is not None
            else (Path.home() / ".gemini" / "config" / "skills")
        )

    def _probe_repo_skills(self) -> dict[str, Any]:
        found: list[str] = []
        missing: list[str] = []
        for skill in EXPECTED_SKILLS:
            rel = f"skills/{skill}/SKILL.md"
            try:
                _, path = safe_repo_path(self.repo_root, rel, must_exist=True)
                if path.is_file():
                    found.append(rel)
                else:
                    missing.append(rel)
            except IntegrationError:
                missing.append(rel)
        return {
            "expected": [f"skills/{skill}/SKILL.md" for skill in EXPECTED_SKILLS],
            "found": sorted(found),
            "missing": sorted(missing),
        }

    def _probe_skills_home(self) -> dict[str, Any]:
        home_exists = self.skills_home.is_dir()
        found: list[str] = []
        missing: list[str] = []
        for skill in EXPECTED_SKILLS:
            candidate = self.skills_home / skill / "SKILL.md"
            if home_exists and candidate.is_file():
                found.append(skill)
            else:
                missing.append(skill)
        return {
            "exists": home_exists,
            "found_skills": sorted(found),
            "is_override": self._skills_home_override,
            "missing_skills": sorted(missing),
            "path": str(self.skills_home),
        }

    def probe(self) -> dict[str, Any]:
        executables = probe_executables()
        mcp_sdk = probe_mcp_sdk()
        repo_skills = self._probe_repo_skills()
        home_skills = self._probe_skills_home()

        py_ok = bool(executables["python"]["found"])
        git_ok = bool(executables["git"]["found"])
        n_repo_found = len(repo_skills["found"])
        n_expected = len(EXPECTED_SKILLS)

        if n_repo_found == n_expected:
            skill_status = "supported"
            skill_evidence = (
                f"found {n_repo_found}/{n_expected} repository SKILL.md files; "
                f"skills_home exists={home_skills['exists']} "
                f"({len(home_skills['found_skills'])}/{n_expected} mirrored)"
            )
        elif n_repo_found == 0:
            skill_status = "unsupported"
            skill_evidence = (
                f"found 0/{n_expected} repository SKILL.md files under {self.repo_root}; "
                f"skills_home exists={home_skills['exists']} "
                f"({len(home_skills['found_skills'])}/{n_expected} mirrored)"
            )
        else:
            skill_status = "unverified"
            skill_evidence = (
                f"partial repository skills: found {n_repo_found}/{n_expected} "
                f"(missing={repo_skills['missing']}); "
                f"skills_home exists={home_skills['exists']}"
            )

        if py_ok and git_ok:
            cmd_status = "supported"
            cmd_evidence = (
                f"python={executables['python']['path']} ({executables['python']['version']}); "
                f"git={executables['git']['path']}"
            )
        elif not py_ok:
            cmd_status = "unsupported"
            cmd_evidence = (
                f"python executable not found (sys.executable={executables['python']['path']}); "
                f"git_found={git_ok}"
            )
        else:
            cmd_status = "unverified"
            cmd_evidence = (
                f"python={executables['python']['path']} ({executables['python']['version']}); "
                "git executable not found on PATH"
            )

        if mcp_sdk["installed"]:
            mcp_status = "unverified"
            mcp_evidence = (
                f"mcp Python SDK importable ({mcp_sdk['origin']}); "
                "live Antigravity MCP attachment not verified at runtime"
            )
        else:
            mcp_status = "unsupported"
            mcp_evidence = (
                "mcp Python SDK not installed; stdlib-stdio-prototype exists in "
                "integration/mcp/server.py; live Antigravity MCP attachment unverified"
            )

        caps = {
            "approval_handling": make_capability(
                "unverified",
                "local ApprovalPolicy defaults deny-all in integration/contracts.py; "
                "live host approval UI enforcement not verified at runtime",
            ),
            "context_budget_visibility": make_capability(
                "unsupported",
                "provider-level context window and exact tokenizer budget are not exposed "
                "to local adapters; local tools use approximate byte-based estimates",
            ),
            "local_command_exec": make_capability(cmd_status, cmd_evidence),
            "mcp_support": make_capability(mcp_status, mcp_evidence),
            "session_recovery": make_capability(
                "unverified",
                "local FlowMap snapshot and handoff artifacts exist when generated; "
                "live host session-recovery flow not verified at runtime",
            ),
            "skill_loading": make_capability(skill_status, skill_evidence),
            "structured_outputs": make_capability(
                "supported",
                "deterministic strict JSON output supported via stdlib json.dumps(allow_nan=False)",
            ),
            "subagent_exec": make_capability(
                "unverified",
                "host subagent orchestration is not probed by this local read-only adapter",
            ),
            "tool_invocation": make_capability(
                "unverified",
                "protocol-independent read-only tool contracts and stdlib-stdio-prototype "
                "exist locally; live host tool invocation loop not verified at runtime",
            ),
        }

        notes = [
            "Read-only local environment probe; no files mutated and no external calls made.",
            "mcp Python SDK is optional and absent unless explicitly installed; "
            "integration/mcp/server.py provides a stdlib-stdio-prototype only.",
            "Live Antigravity MCP attachment and provider context-budget visibility are not verified.",
        ]

        return {
            "adapter_type": "local-probe",
            "capabilities": validate_capabilities(caps),
            "display_name": self.display_name,
            "notes": notes,
            "os_name": platform.system().lower(),
            "platform_id": self.platform_id,
            "repo_root": str(self.repo_root),
            "repo_skills": repo_skills,
            "runtime": {
                "git": executables["git"],
                "mcp_sdk": mcp_sdk,
                "python": executables["python"],
            },
            "schema_version": SCHEMA_VERSION,
            "skills_home": home_skills,
            "verified_at_runtime": False,
        }
