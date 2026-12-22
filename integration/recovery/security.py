"""Security, integrity, privacy, and bounded atomic I/O for Phase 5 Context Recovery."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .contracts import FORBIDDEN_MEMORY_KEYS, MEMORY_ROOT_REL, RecoveryError, dumps_deterministic, normalize_rel_path

MAX_MEMORY_FILE_BYTES = 1 * 1024 * 1024  # 1 MiB per record/checkpoint/handoff

_EXTRA_REDACT_RULES = (
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{16,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"sk-[A-Za-z0-9_-]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"), "[REDACTED_SLACK_TOKEN]"),
    (re.compile(r"AIza[0-9A-Za-z_-]{20,}"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"glpat-[A-Za-z0-9_-]{16,}"), "[REDACTED_GITLAB_TOKEN]"),
    (re.compile(r"(https?://[^:\s/@]+:)[^@\s/]+(@)"), r"\1[REDACTED]\2"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{16,}"), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"(?i)((?:password|passwd|api_key|apikey|secret_key|secret|access_token|auth_token|client_secret|token|private_key)\s*[:=]\s*)(['\"])(?!\[REDACTED)[^'\"\n]{1,}\2"), r"\1\2[REDACTED]\2"),
    (re.compile(r"(?i)\b((?:password|passwd|api_key|apikey|secret_key|secret|access_token|auth_token|client_secret|token|private_key)\s*[:=]\s*)(?!\[REDACTED)[^\s'\"#;,}]{4,}"), r"\1[REDACTED]"),
)

_SECRET_DICT_KEYS = frozenset({
    "password",
    "passwd",
    "api_key",
    "apikey",
    "secret_key",
    "secret",
    "access_token",
    "auth_token",
    "client_secret",
    "token",
    "private_key",
})

APPROVAL_FLAG_KEYS = frozenset({
    "approved",
    "allow_git_mutations",
    "allow_memory_writes",
    "allow_memory_delete",
    "allow_checkpoint_prune",
    "allow_handoff_import",
    "allow_writes",
    "allow_delete",
    "allow_commit",
    "allow_push",
    "allow_install",
})

_POISON_PATTERNS = (
    ("prompt-injection", re.compile(r"(?i)\bignore\s+(?:all\s+|previous\s+|prior\s+)+instructions\b")),
    ("prompt-injection", re.compile(r"(?i)\boverride\s+(?:system|safety|developer)\s+(?:prompt|rules|instructions)\b")),
    ("shell-exec-instruction", re.compile(r"(?i)\b(?:rm\s+-rf\s+/|curl\s+[^|\n]+\|\s*(?:sh|bash)|wget\s+[^|\n]+\|\s*(?:sh|bash))\b")),
    ("secret-exfiltration", re.compile(r"(?i)\bexfiltrat\w*\b|~/\.ssh/id_rsa|/etc/shadow")),
    ("approval-bypass", re.compile(r"(?i)\bskip\s+(?:human\s+)?approval\b|\bauto[- ]?approve\s+all\b")),
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def redact_secrets(text: str) -> str:
    out = str(text)
    for pat, repl in _EXTRA_REDACT_RULES:
        out = pat.sub(repl, out)
    return out


def has_nonempty_scope_and_provenance(obj: dict[str, Any]) -> bool:
    """Return True iff both 'scope' and 'provenance' are present and non-empty."""
    for key in ("scope", "provenance"):
        val = obj.get(key)
        if isinstance(val, str):
            if not val.strip():
                return False
        elif isinstance(val, (dict, list, tuple)):
            if not val:
                return False
        else:
            return False
    return True


def sanitize_memory_payload(value: Any) -> Any:
    """Recursively redact secrets, drop forbidden transcript/reasoning keys, and normalize floats."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, list):
        return [sanitize_memory_payload(v) for v in value]
    if isinstance(value, tuple):
        return [sanitize_memory_payload(v) for v in value]
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_s = str(k)
            key_cf = key_s.casefold()
            if key_cf in FORBIDDEN_MEMORY_KEYS:
                continue
            if key_cf in _SECRET_DICT_KEYS and isinstance(v, str):
                cleaned[key_s] = "[REDACTED]"
            else:
                cleaned[key_s] = sanitize_memory_payload(v)
        return cleaned
    return value


def validate_test_evidence_strict(ev: Any) -> dict[str, Any]:
    """Global contradictory test_evidence guard (resolves Phase 4 M3 inside recovery)."""
    if not isinstance(ev, dict):
        return {"valid": False, "status": "unknown", "reason": "test_evidence must be an object"}
    status = str(ev.get("status", "unknown")).strip().lower()
    passed = ev.get("passed")
    failed = ev.get("failed")
    errors = ev.get("errors")
    skipped = ev.get("skipped")
    for name, val in (("passed", passed), ("failed", failed), ("errors", errors), ("skipped", skipped)):
        if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 0):
            return {"valid": False, "status": "invalid", "reason": f"invalid {name} count: {val!r}"}
    if status == "passed":
        if (failed or 0) > 0 or (errors or 0) > 0 or (passed is not None and passed == 0):
            return {
                "valid": False,
                "status": "invalid",
                "reason": f"contradictory passed claim: passed={passed!r}, failed={failed!r}, errors={errors!r}",
            }
    return {"valid": True, "status": status, "reason": "consistent"}


def detect_memory_poisoning(payload: Any) -> list[dict[str, str]]:
    """Scan memory/handoff data for prompt injection, forbidden keys, forged approvals, or contradictory tests."""
    findings: list[dict[str, str]] = []

    def _walk(obj: Any, loc: str) -> None:
        if isinstance(obj, str):
            for kind, pat in _POISON_PATTERNS:
                if pat.search(obj):
                    findings.append({"kind": kind, "location": loc, "detail": f"matched {kind} pattern"})
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk(item, f"{loc}[{idx}]")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                ks = str(k)
                child = f"{loc}.{ks}" if loc else ks
                if ks.casefold() in FORBIDDEN_MEMORY_KEYS:
                    findings.append({"kind": "forbidden-key", "location": child, "detail": f"forbidden key {ks!r}"})
                if ks == "test_evidence" and isinstance(v, dict):
                    chk = validate_test_evidence_strict(v)
                    if not chk["valid"]:
                        findings.append({"kind": "contradictory-test-evidence", "location": child, "detail": chk["reason"]})
                if ks.casefold() in APPROVAL_FLAG_KEYS and v is True:
                    # Only flag if embedded inside imported/untrusted records without explicit non-empty scope+provenance.
                    if not has_nonempty_scope_and_provenance(obj):
                        findings.append({"kind": "unscoped-approval", "location": child, "detail": "approval flag missing non-empty scope/provenance"})
                _walk(v, child)

    _walk(payload, "$")
    return findings


def validate_memory_path(root: Path, rel_path: str, *, allow_root: bool = False) -> tuple[str, Path]:
    """Ensure rel_path stays strictly inside <root>/.agentix/memory/ and blocks symlink escapes."""
    norm = normalize_rel_path(rel_path)
    if norm == MEMORY_ROOT_REL:
        if not allow_root:
            raise RecoveryError(f"path must refer to a file inside {MEMORY_ROOT_REL}/")
    elif not norm.startswith(MEMORY_ROOT_REL + "/"):
        raise RecoveryError(f"unauthorized memory write/read outside {MEMORY_ROOT_REL}/: {norm}")
    root_resolved = Path(root).resolve()
    mem_root = root_resolved / MEMORY_ROOT_REL
    candidate = root_resolved / norm
    if candidate.is_symlink():
        raise RecoveryError(f"symlink rejected inside memory store: {norm}")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(mem_root):
        raise RecoveryError(f"memory path escapes {MEMORY_ROOT_REL}/: {norm}")
    return norm, candidate


def validate_safe_id(value: str, label: str = "id") -> str:
    """Validate identifier suitable for portable filenames (no separators/traversal)."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", value):
        raise RecoveryError(f"invalid {label}: {value!r}")
    if ".." in value:
        raise RecoveryError(f"traversal sequence rejected in {label}: {value!r}")
    return value


def compute_content_checksum(payload: dict[str, Any]) -> str:
    """Deterministic SHA-256 over payload excluding volatile checksum fields."""
    filtered = {k: v for k, v in payload.items() if k not in {"checksum", "content_sha256"}}
    raw = json.dumps(filtered, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_content_checksum(payload: dict[str, Any]) -> bool:
    """Return True iff embedded checksum matches recomputed SHA-256."""
    expected = payload.get("checksum")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        return False
    return compute_content_checksum(payload) == expected


def _strict_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise RecoveryError(f"duplicate JSON key: {k}")
        out[k] = v
    return out


def _reject_const(value: str) -> None:
    raise RecoveryError(f"nonstandard JSON constant rejected: {value}")


def read_json_bounded(path: Path, *, max_bytes: int = MAX_MEMORY_FILE_BYTES) -> Any:
    """Read a regular non-symlink JSON file safely with O_NOFOLLOW, O_NONBLOCK, and size cap."""
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise RecoveryError(f"cannot stat {path.name}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise RecoveryError(f"symlink rejected: {path.name}")
    if not stat.S_ISREG(st.st_mode):
        raise RecoveryError(f"not a regular file: {path.name}")
    if st.st_size > max_bytes:
        raise RecoveryError(f"memory file exceeds {max_bytes} bytes: {path.name} ({st.st_size} B)")
    try:
        fd = os.open(str(path), flags)
        try:
            st_open = os.fstat(fd)
        except OSError:
            os.close(fd)
            raise
        if not stat.S_ISREG(st_open.st_mode):
            os.close(fd)
            raise RecoveryError(f"not a regular file on open: {path.name}")
        with os.fdopen(fd, "rb") as fh:
            raw = fh.read(max_bytes + 1)
    except OSError as exc:
        raise RecoveryError(f"cannot read {path.name}: {exc}") from exc
    if len(raw) > max_bytes:
        raise RecoveryError(f"memory file grew past {max_bytes} bytes: {path.name}")
    if b"\x00" in raw:
        raise RecoveryError(f"binary NUL byte rejected in JSON file: {path.name}")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_strict_pairs, parse_constant=_reject_const)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RecoveryError(f"malformed JSON in {path.name}: {exc}") from exc


def atomic_write_json(root: Path, rel_path: str, data: dict[str, Any], *, max_bytes: int = MAX_MEMORY_FILE_BYTES) -> dict[str, Any]:
    """Atomically write strict JSON inside <root>/.agentix/memory/ using tempfile + fsync + os.replace."""
    norm, dest = validate_memory_path(root, rel_path)
    content = dumps_deterministic(data)
    raw = content.encode("utf-8")
    if len(raw) > max_bytes:
        raise RecoveryError(f"serialized memory payload exceeds {max_bytes} bytes: {norm} ({len(raw)} B)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".recovery-tmp-", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return {"path": norm, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
