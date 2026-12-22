"""Minimal platform adapter contract and unverified compatibility descriptors."""

from __future__ import annotations

import importlib.util
import platform
import shutil
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from integration.contracts import IntegrationError, SCHEMA_VERSION


CAPABILITY_KEYS: tuple[str, ...] = (
    "skill_loading",
    "tool_invocation",
    "local_command_exec",
    "subagent_exec",
    "structured_outputs",
    "context_budget_visibility",
    "mcp_support",
    "approval_handling",
    "session_recovery",
)

CAPABILITY_STATUSES: frozenset[str] = frozenset({
    "supported",
    "unsupported",
    "unverified",
})


def make_capability(status: str, evidence: str) -> dict[str, str]:
    """Validate and construct a single capability entry."""
    if status not in CAPABILITY_STATUSES:
        raise IntegrationError(
            f"invalid capability status {status!r}; expected one of {sorted(CAPABILITY_STATUSES)}"
        )
    if not isinstance(evidence, str) or not evidence.strip():
        raise IntegrationError("capability evidence must be a nonempty string")
    return {
        "evidence": evidence.strip(),
        "status": status,
    }


def validate_capabilities(capabilities: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    """Ensure a capability mapping covers exactly CAPABILITY_KEYS with valid statuses."""
    expected = set(CAPABILITY_KEYS)
    actual = set(capabilities)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise IntegrationError(
            f"capability keys mismatch; missing={missing}, extra={extra}"
        )
    return {
        key: make_capability(capabilities[key]["status"], capabilities[key]["evidence"])
        for key in sorted(CAPABILITY_KEYS)
    }


def probe_executables() -> dict[str, dict[str, Any]]:
    """OS-portable local discovery for Python and Git executables."""
    py_raw = sys.executable or ""
    py_path = Path(py_raw) if py_raw else None
    py_found = bool(py_path is not None and py_path.is_file())
    py_resolved = str(py_path.resolve()) if py_found and py_path is not None else None

    git_raw = shutil.which("git")
    git_found = bool(git_raw)
    git_resolved = str(Path(git_raw).resolve()) if git_found and git_raw is not None else None

    return {
        "git": {
            "found": git_found,
            "path": git_resolved,
        },
        "python": {
            "found": py_found,
            "path": py_resolved,
            "version": platform.python_version(),
        },
    }


def probe_mcp_sdk() -> dict[str, Any]:
    """Detect whether the optional third-party 'mcp' Python SDK is installed."""
    try:
        spec = importlib.util.find_spec("mcp")
    except (ImportError, ValueError):
        spec = None
    installed = spec is not None
    return {
        "installed": installed,
        "module": "mcp",
        "origin": spec.origin if installed and spec is not None else None,
        "prototype_fallback": "stdlib-stdio-prototype",
    }


class PlatformAdapter(ABC):
    """Minimal platform-independent adapter interface."""

    platform_id: str
    display_name: str

    @abstractmethod
    def probe(self) -> dict[str, Any]:
        """Return a deterministic capability and environment report."""

    def capabilities(self) -> dict[str, dict[str, str]]:
        """Convenience accessor returning only the validated capability map."""
        return dict(self.probe()["capabilities"])


class CompatibilityDescriptor(PlatformAdapter):
    """Contract-only descriptor for platforms not live-tested in this environment.

    Every unverified runtime capability is honestly marked ``"unverified"``.
    """

    def __init__(
        self,
        platform_id: str,
        display_name: str,
        *,
        notes: tuple[str, ...] = (),
        capability_evidence: dict[str, str] | None = None,
    ) -> None:
        self.platform_id = platform_id
        self.display_name = display_name
        self._notes = tuple(notes)
        self._capability_evidence = dict(capability_evidence or {})

    def probe(self) -> dict[str, Any]:
        executables = probe_executables()
        mcp_sdk = probe_mcp_sdk()
        default_evidence = (
            f"contract descriptor only; live {self.display_name} runtime was not verified "
            "in this environment"
        )
        caps = {
            key: make_capability(
                "unverified",
                self._capability_evidence.get(key, default_evidence),
            )
            for key in CAPABILITY_KEYS
        }
        return {
            "adapter_type": "contract-descriptor",
            "capabilities": validate_capabilities(caps),
            "display_name": self.display_name,
            "notes": list(self._notes),
            "os_name": platform.system().lower(),
            "platform_id": self.platform_id,
            "runtime": {
                "git": executables["git"],
                "mcp_sdk": mcp_sdk,
                "python": executables["python"],
            },
            "schema_version": SCHEMA_VERSION,
            "verified_at_runtime": False,
        }


PLATFORM_DESCRIPTORS: dict[str, CompatibilityDescriptor] = {
    "claude-code": CompatibilityDescriptor(
        "claude-code",
        "Claude Code",
        notes=(
            "Compatibility contract only; no live Claude Code session was tested.",
            "All runtime capabilities remain unverified until probed inside Claude Code.",
        ),
    ),
    "codex": CompatibilityDescriptor(
        "codex",
        "Codex",
        notes=(
            "Compatibility contract only; no live Codex session was tested.",
            "All runtime capabilities remain unverified until probed inside Codex.",
        ),
    ),
    "gemini-cli": CompatibilityDescriptor(
        "gemini-cli",
        "Gemini CLI",
        notes=(
            "Compatibility contract only; no live Gemini CLI session was tested.",
            "All runtime capabilities remain unverified until probed inside Gemini CLI.",
        ),
    ),
}


def get_platform_descriptor(platform_id: str) -> CompatibilityDescriptor:
    """Look up a registered compatibility descriptor by platform id."""
    if platform_id not in PLATFORM_DESCRIPTORS:
        raise IntegrationError(
            f"unknown platform descriptor {platform_id!r}; expected one of {sorted(PLATFORM_DESCRIPTORS)}"
        )
    return PLATFORM_DESCRIPTORS[platform_id]


def list_platform_descriptors() -> list[dict[str, Any]]:
    """Return all compatibility descriptors sorted by platform_id."""
    return [PLATFORM_DESCRIPTORS[key].probe() for key in sorted(PLATFORM_DESCRIPTORS)]
