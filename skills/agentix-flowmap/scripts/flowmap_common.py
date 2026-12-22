"""Shared stdlib-only contracts, safety checks, limits, and atomic IO for FlowMap."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


SCHEMA_VERSION = 1
GENERATOR_VERSION = "0.3.0"

GENERATED_PREFIXES = (
    ".agentix/snapshots/",
    ".agentix/generated/",
)

SNAPSHOT_REL_PATH = ".agentix/snapshots/current.json"
RECOVERY_MARKER_REL_PATH = ".agentix/snapshots/.sync-in-progress.json"
SYMBOL_MAP_REL_PATH = ".agentix/generated/SYMBOL_MAP.json"
DEPENDENCY_GRAPH_REL_PATH = ".agentix/generated/DEPENDENCY_GRAPH.json"
OBSERVED_ARCH_REL_PATH = ".agentix/generated/OBSERVED_ARCHITECTURE.mmd"
GENERATED_HANDOFF_REL_PATH = ".agentix/generated/GENERATED_HANDOFF.md"

DEFAULT_EXCLUDE_DIRS = frozenset({
    ".git",
    ".hg",
    ".svn",
    ".venv",
    ".venv-ml",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
    ".tox",
    ".eggs",
    ".idea",
    ".vscode",
    "htmlcov",
})

DEFAULT_EXCLUDE_SUFFIXES = frozenset({
    ".pyc",
    ".pyo",
    ".so",
    ".dylib",
    ".dll",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".onnx",
    ".bin",
    ".parquet",
    ".feather",
    ".zip",
    ".tar",
    ".gz",
    ".xz",
    ".7z",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".pdf",
    ".mp4",
    ".mp3",
    ".wav",
    ".sqlite",
    ".db",
})

SECRET_FILENAME_PATTERNS = (
    re.compile(r"(?:^|/)\.env(?:\.[^/]+)?$", re.IGNORECASE),
    re.compile(r"\.(?:pem|key|p12|pfx|keystore)$", re.IGNORECASE),
    re.compile(r"(?:^|/)(?:id_rsa|id_ed25519|id_ecdsa|credentials\.json|secrets?\.(?:json|ya?ml|toml))$", re.IGNORECASE),
)

SECRET_CONTENT_PATTERNS = (
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    re.compile(r"(?i)(?:password|passwd|api_key|apikey|secret_key|access_token)\s*[:=]\s*['\"][^'\"\s]{8,}['\"]"),
)

# Lines clearly referencing synthetic test placeholders are redacted conservatively too.
_REDACT_PATTERNS = (
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{16,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"sk-[A-Za-z0-9_-]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{16,}"), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"(?i)((?:password|passwd|api_key|apikey|secret_key|access_token)\s*[:=]\s*)(['\"])[^'\"\n]{4,}\2"), r"\1\2[REDACTED]\2"),
    (re.compile(r"(?i)\b((?:password|passwd|api_key|apikey|secret_key|access_token)\s*=\s*)[^\s'\"#;]{8,}"), r"\1[REDACTED]"),
)


class FlowMapError(Exception):
    """Structured error for FlowMap operations."""


@dataclass(frozen=True)
class FlowMapLimits:
    """Configurable resource safety limits."""

    max_file_bytes: int = 2 * 1024 * 1024  # 2 MiB
    max_files: int = 10_000
    max_ast_bytes: int = 1 * 1024 * 1024  # 1 MiB
    max_graph_depth: int = 8
    max_graph_nodes: int = 5_000
    max_mermaid_nodes: int = 40
    max_output_bytes: int = 16 * 1024 * 1024  # 16 MiB
    git_timeout_s: float = 15.0
    max_sync_retries: int = 2


DEFAULT_LIMITS = FlowMapLimits()


def utc_now_iso() -> str:
    """Return deterministic UTC ISO-8601 timestamp (seconds precision)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def approx_tokens(n_bytes: int) -> int:
    """Byte-based approximate token count; clearly labeled as an estimate."""
    if n_bytes <= 0:
        return 0
    return int(math.ceil(n_bytes / 4))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def normalize_rel_path(rel_path: str) -> str:
    """Normalize a repository-relative POSIX path and reject traversal."""
    if not isinstance(rel_path, str) or not rel_path:
        raise FlowMapError("path must be a nonempty string")
    if "\x00" in rel_path:
        raise FlowMapError("path contains NUL byte")
    if "\\" in rel_path:
        raise FlowMapError(f"backslash not allowed in repo-relative path: {rel_path}")
    if rel_path.startswith("/") or PurePosixPath(rel_path).is_absolute():
        raise FlowMapError(f"absolute path rejected: {rel_path}")
    parts = [p for p in rel_path.split("/") if p and p != "."]
    if not parts:
        raise FlowMapError(f"empty normalized path: {rel_path}")
    if any(p == ".." for p in parts):
        raise FlowMapError(f"path traversal rejected: {rel_path}")
    return "/".join(parts)


def safe_rel_path(root: Path, rel_path: str, *, must_exist: bool = False) -> tuple[str, Path]:
    """Validate rel_path stays strictly inside resolved root (blocks symlink escapes)."""
    norm = normalize_rel_path(rel_path)
    root_resolved = Path(root).resolve()
    candidate = root_resolved / norm
    if candidate.is_symlink():
        target = candidate.resolve()
        if not target.is_relative_to(root_resolved):
            raise FlowMapError(f"symlink escape rejected: {norm}")
    else:
        resolved = candidate.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise FlowMapError(f"path escapes repository root: {norm}")
    if must_exist and not candidate.exists():
        raise FlowMapError(f"path does not exist: {norm}")
    return norm, candidate


def is_generated_path(rel_path: str) -> bool:
    """Return True if path lives inside FlowMap-generated artifact prefixes."""
    try:
        norm = normalize_rel_path(rel_path)
    except FlowMapError:
        return False
    return any(norm == p.rstrip("/") or norm.startswith(p) for p in GENERATED_PREFIXES)


def is_secret_filename(rel_path: str) -> bool:
    """Return True if filename matches sensitive credential file patterns."""
    return any(pat.search(rel_path) for pat in SECRET_FILENAME_PATTERNS)


def is_binary_bytes(sample: bytes) -> bool:
    """Conservative binary detection via NUL byte check."""
    return b"\x00" in sample[:8192]


def redact_secrets(text: str) -> str:
    """Conservatively mask common secret patterns before storing metadata/summaries."""
    out = text
    for pat, repl in _REDACT_PATTERNS:
        out = pat.sub(repl, out)
    return out


def detect_secret_lines(text: str) -> list[int]:
    """Return 1-indexed line numbers matching sensitive secret patterns."""
    lines: list[int] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        if any(pat.search(line) for pat in SECRET_CONTENT_PATTERNS):
            lines.append(idx)
    return lines


def _strict_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise FlowMapError(f"duplicate JSON key: {k}")
        out[k] = v
    return out


def _reject_json_constant(value: str) -> None:
    raise FlowMapError(f"nonstandard JSON constant rejected: {value}")


def read_json_strict(path: Path) -> Any:
    """Load strict JSON rejecting duplicate keys and NaN/Infinity."""
    try:
        text = path.read_text(encoding="utf-8")
        return json.loads(
            text,
            object_pairs_hook=_strict_object_pairs,
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FlowMapError(f"invalid JSON in {path.name}: {exc}") from exc


def dumps_deterministic(data: Any) -> str:
    """Serialize JSON deterministically with sorted keys and a single trailing newline."""
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def validate_write_target(root: Path, rel_path: str, allowed_prefixes: Iterable[str] = GENERATED_PREFIXES) -> tuple[str, Path]:
    """Ensure write targets reside strictly inside allowed generated prefixes."""
    norm, dest = safe_rel_path(root, rel_path)
    prefixes = tuple(allowed_prefixes)
    if not any(norm.startswith(p) for p in prefixes):
        raise FlowMapError(f"unauthorized write target outside {prefixes}: {norm}")
    # Also ensure no parent directory inside root is a symlink escaping root.
    root_resolved = Path(root).resolve()
    parent = dest.parent
    if not parent.resolve().is_relative_to(root_resolved):
        raise FlowMapError(f"parent directory escapes repository root: {norm}")
    return norm, dest


def atomic_write_text(
    root: Path,
    rel_path: str,
    content: str,
    allowed_prefixes: Iterable[str] = GENERATED_PREFIXES,
) -> dict[str, Any]:
    """Safely write a single generated file using same-directory tempfile + os.replace."""
    norm, dest = validate_write_target(root, rel_path, allowed_prefixes=allowed_prefixes)
    if content and not content.endswith("\n"):
        content += "\n"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".flowmap-tmp-", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    raw = content.encode("utf-8")
    return {"path": norm, "sha256": sha256_bytes(raw), "bytes": len(raw)}


def repository_id(root: Path) -> str:
    """Stable portable repository identifier based on directory name (no machine absolute paths)."""
    return Path(root).resolve().name or "repository"


def sanitize_mermaid_label(text: str) -> str:
    """Strip brackets/newlines/pipes so labels stay compliant with validate_scaffold.py."""
    cleaned = re.sub(r"[\[\]\r\n|]+", " ", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:80] if cleaned else "node"


def classify_language(rel_path: str) -> str:
    """Classify file language/kind from extension."""
    suffix = Path(rel_path).suffix.lower()
    mapping = {
        ".py": "python",
        ".pyi": "python",
        ".js": "javascript",
        ".jsx": "javascript",
        ".mjs": "javascript",
        ".cjs": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".sql": "sql",
        ".json": "json",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".toml": "toml",
        ".md": "markdown",
        ".mmd": "mermaid",
        ".sh": "shell",
        ".txt": "text",
        ".cfg": "config",
        ".ini": "config",
    }
    return mapping.get(suffix, "other")


def is_test_path(rel_path: str) -> bool:
    """Heuristic identification of test files."""
    parts = rel_path.split("/")
    name = parts[-1]
    return (
        "tests" in parts
        or "test" in parts
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


def is_config_path(rel_path: str) -> bool:
    """Identify configuration/schema files whose changes can affect downstream behavior."""
    lang = classify_language(rel_path)
    name = Path(rel_path).name
    return lang in {"json", "yaml", "toml", "config"} or name in {".gitignore", "Makefile", "Dockerfile"}
