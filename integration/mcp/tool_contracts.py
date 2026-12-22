"""Strict read-only tool contracts and pure-stdlib argument validation.

These contracts are protocol-independent and enforce an explicit allowlist of
exactly 9 read-only tools. Write, shell, Git mutation, sync-apply, deploy,
install, network, and unrestricted filesystem tools are explicitly blocked.
"""

from __future__ import annotations

import re
from typing import Any

from integration.contracts import IntegrationError, normalize_rel_path


ALLOWED_TOOL_NAMES: tuple[str, ...] = (
    "flowmap_changes",
    "flowmap_context",
    "flowmap_dependencies",
    "flowmap_impact",
    "flowmap_status",
    "flowmap_symbols",
    "knowledge_get",
    "knowledge_search",
    "project_handoff_preview",
)

FORBIDDEN_TOOL_NAMES: frozenset[str] = frozenset({
    "apply_patch",
    "bash",
    "chmod",
    "chown",
    "curl",
    "delete_file",
    "deploy",
    "edit_file",
    "eval",
    "exec",
    "exec_command",
    "flowmap_handoff_apply",
    "flowmap_sync",
    "flowmap_sync_apply",
    "fs_read",
    "fs_read_unrestricted",
    "fs_write",
    "git_add",
    "git_checkout",
    "git_commit",
    "git_merge",
    "git_push",
    "git_rebase",
    "git_reset",
    "handoff_apply",
    "http_fetch",
    "http_request",
    "install_package",
    "mkdir",
    "npm_install",
    "pip_install",
    "publish",
    "read_any_file",
    "read_file",
    "remove_file",
    "rm",
    "run_command",
    "run_shell",
    "shell",
    "shell_exec",
    "subprocess",
    "sync_apply",
    "terminal",
    "write_file",
})

FORBIDDEN_TOOL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|_)(?:write|edit|patch|delete|remove|rm|mkdir|rmdir|chmod|chown|unlink|rename|move|copy|truncate)(?:_|$)", re.IGNORECASE),
    re.compile(r"(?:^|_)(?:shell|bash|sh|zsh|cmd|command|exec|eval|subprocess|terminal|powershell)(?:_|$)", re.IGNORECASE),
    re.compile(r"(?:^|_)git_(?:add|commit|push|pull|reset|checkout|switch|branch|merge|rebase|cherry|tag|stash|clean|restore)(?:_|$)", re.IGNORECASE),
    re.compile(r"(?:^|_)(?:sync_apply|handoff_apply|apply|mutate|mutation)(?:_|$)", re.IGNORECASE),
    re.compile(r"(?:^|_)(?:deploy|publish|release|install|uninstall|pip|npm|apt|brew|cargo)(?:_|$)", re.IGNORECASE),
    re.compile(r"(?:^|_)(?:http|https|fetch|curl|wget|network|socket|download|upload|ssh|scp)(?:_|$)", re.IGNORECASE),
    re.compile(r"(?:^|_)(?:unrestricted|raw_file|read_any|fs_read|fs_write|arbitrary_file)(?:_|$)", re.IGNORECASE),
)

KNOWLEDGE_STATUSES: tuple[str, ...] = (
    "deprecated",
    "draft",
    "outdated",
    "planned",
    "verified",
)

KNOWLEDGE_MODES: tuple[str, ...] = (
    "full",
    "metadata",
    "section",
    "summary",
)

KNOWLEDGE_GET_MODES: tuple[str, ...] = (
    "full",
    "section",
    "summary",
)

CONTEXT_LEVELS: tuple[str, ...] = (
    "dependencies",
    "full",
    "metadata",
    "overview",
    "ranges",
    "signatures",
)

DEPENDENCY_DIRECTIONS: tuple[str, ...] = (
    "both",
    "forward",
    "reverse",
)

_SLUG_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

TOOL_SPECS: dict[str, dict[str, Any]] = {
    "flowmap_changes": {
        "description": "Read-only detection of repository changes relative to the latest snapshot.",
        "name": "flowmap_changes",
        "properties": {
            "max_paths": {
                "default": 100,
                "description": "Maximum number of paths returned per category.",
                "maximum": 500,
                "minimum": 1,
                "type": "integer",
            },
        },
        "readOnly": True,
        "required": (),
    },
    "flowmap_context": {
        "description": "Read-only bounded, provenance-tagged task context selection.",
        "name": "flowmap_context",
        "properties": {
            "budget": {
                "default": 8192,
                "description": "Maximum context budget in UTF-8 bytes (512..65536).",
                "maximum": 65536,
                "minimum": 512,
                "type": "integer",
            },
            "constraints": {
                "description": "Optional task constraints.",
                "itemMaxLength": 512,
                "items": {"type": "string"},
                "maxItems": 20,
                "type": "array",
            },
            "files": {
                "description": "Optional repo-relative candidate file paths.",
                "itemMaxLength": 512,
                "itemPath": True,
                "items": {"type": "string"},
                "maxItems": 50,
                "type": "array",
            },
            "knowledge_query": {
                "description": "Optional local knowledge query.",
                "maxLength": 512,
                "minLength": 1,
                "type": "string",
            },
            "level": {
                "default": "signatures",
                "description": "Context loading granularity.",
                "enum": list(CONTEXT_LEVELS),
                "type": "string",
            },
            "require_fresh": {
                "default": False,
                "description": "Whether stale FlowMap state should be flagged strictly.",
                "type": "boolean",
            },
            "reserve_output": {
                "default": 0,
                "description": "Bytes reserved for downstream output.",
                "maximum": 32768,
                "minimum": 0,
                "type": "integer",
            },
            "symbols": {
                "description": "Optional symbol names to prioritize.",
                "itemMaxLength": 256,
                "items": {"type": "string"},
                "maxItems": 50,
                "type": "array",
            },
            "task": {
                "description": "Short task description for context selection.",
                "maxLength": 1024,
                "minLength": 1,
                "type": "string",
            },
        },
        "readOnly": True,
        "required": ("task",),
    },
    "flowmap_dependencies": {
        "description": "Read-only inspection of the repository dependency graph.",
        "name": "flowmap_dependencies",
        "properties": {
            "direction": {
                "default": "both",
                "description": "Dependency traversal direction.",
                "enum": list(DEPENDENCY_DIRECTIONS),
                "type": "string",
            },
            "file": {
                "description": "Optional repo-relative file path to inspect.",
                "maxLength": 512,
                "minLength": 1,
                "path": True,
                "type": "string",
            },
            "max_nodes": {
                "default": 100,
                "description": "Maximum nodes returned when summarizing the full graph.",
                "maximum": 500,
                "minimum": 1,
                "type": "integer",
            },
        },
        "readOnly": True,
        "required": (),
    },
    "flowmap_impact": {
        "description": "Read-only change impact analysis and candidate test selection.",
        "name": "flowmap_impact",
        "properties": {
            "file": {
                "description": "Optional repo-relative file path to focus impact inspection.",
                "maxLength": 512,
                "minLength": 1,
                "path": True,
                "type": "string",
            },
        },
        "readOnly": True,
        "required": (),
    },
    "flowmap_status": {
        "description": "Read-only FlowMap freshness and artifact integrity check.",
        "name": "flowmap_status",
        "properties": {
            "include_details": {
                "default": False,
                "description": "Include detailed check fields when available.",
                "type": "boolean",
            },
        },
        "readOnly": True,
        "required": (),
    },
    "flowmap_symbols": {
        "description": "Read-only symbol extraction via static Python AST / lexical adapters.",
        "name": "flowmap_symbols",
        "properties": {
            "file": {
                "description": "Optional repo-relative file path to analyze.",
                "maxLength": 512,
                "minLength": 1,
                "path": True,
                "type": "string",
            },
            "max_files": {
                "default": 50,
                "description": "Maximum files summarized when no file filter is given.",
                "maximum": 500,
                "minimum": 1,
                "type": "integer",
            },
        },
        "readOnly": True,
        "required": (),
    },
    "knowledge_get": {
        "description": "Read-only retrieval of a single local knowledge reference entry.",
        "name": "knowledge_get",
        "properties": {
            "budget": {
                "default": 8192,
                "description": "Maximum returned content budget in UTF-8 bytes (512..65536).",
                "maximum": 65536,
                "minimum": 512,
                "type": "integer",
            },
            "mode": {
                "default": "summary",
                "description": "Portion of the knowledge entry to retrieve.",
                "enum": list(KNOWLEDGE_GET_MODES),
                "type": "string",
            },
            "path": {
                "description": "Repo-relative path to a markdown file under skills/agentix-knowledge/references/.",
                "maxLength": 512,
                "minLength": 1,
                "path": True,
                "type": "string",
            },
            "section": {
                "description": "Lowercase heading slug when mode is 'section'.",
                "maxLength": 128,
                "minLength": 1,
                "pattern": _SLUG_PATTERN.pattern,
                "type": "string",
            },
        },
        "readOnly": True,
        "required": ("path",),
    },
    "knowledge_search": {
        "description": "Read-only deterministic search over the local Agentix knowledge catalog.",
        "name": "knowledge_search",
        "properties": {
            "budget": {
                "default": 8192,
                "description": "Maximum rendered UTF-8 bytes (512..65536).",
                "maximum": 65536,
                "minimum": 512,
                "type": "integer",
            },
            "domain": {
                "description": "Optional taxonomy domain identifier.",
                "maxLength": 128,
                "minLength": 1,
                "type": "string",
            },
            "mode": {
                "default": "summary",
                "description": "Retrieval verbosity mode.",
                "enum": list(KNOWLEDGE_MODES),
                "type": "string",
            },
            "query": {
                "description": "Keyword search query.",
                "maxLength": 512,
                "minLength": 1,
                "type": "string",
            },
            "section": {
                "description": "Lowercase heading slug when mode is 'section'.",
                "maxLength": 128,
                "minLength": 1,
                "pattern": _SLUG_PATTERN.pattern,
                "type": "string",
            },
            "statuses": {
                "description": "Optional verification statuses filter.",
                "itemEnum": list(KNOWLEDGE_STATUSES),
                "itemMaxLength": 32,
                "items": {"type": "string"},
                "maxItems": 5,
                "type": "array",
            },
            "tags": {
                "description": "Optional tags filter.",
                "itemMaxLength": 64,
                "items": {"type": "string"},
                "maxItems": 20,
                "type": "array",
            },
            "top_k": {
                "default": 5,
                "description": "Maximum number of matched entries (1..20).",
                "maximum": 20,
                "minimum": 1,
                "type": "integer",
            },
        },
        "readOnly": True,
        "required": ("query",),
    },
    "project_handoff_preview": {
        "description": "Read-only preview of a compact generated project handoff (never writes files).",
        "name": "project_handoff_preview",
        "properties": {
            "budget": {
                "default": 8192,
                "description": "Maximum preview budget in UTF-8 bytes (512..65536).",
                "maximum": 65536,
                "minimum": 512,
                "type": "integer",
            },
            "task_focus": {
                "description": "Optional task focus string included in the preview.",
                "maxLength": 512,
                "minLength": 1,
                "type": "string",
            },
        },
        "readOnly": True,
        "required": (),
    },
}


class ToolValidationError(Exception):
    """Structured error raised when a tool call is blocked or has invalid params."""

    def __init__(self, message: str, *, code: int = -32602, status: str = "error") -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status


def is_forbidden_tool(tool_name: str) -> bool:
    """Return True if tool_name matches explicit forbidden names or mutating patterns."""
    if not isinstance(tool_name, str) or not tool_name:
        return True
    lowered = tool_name.strip().lower()
    if lowered in ALLOWED_TOOL_NAMES:
        return False
    if lowered in FORBIDDEN_TOOL_NAMES:
        return True
    return any(pat.search(lowered) for pat in FORBIDDEN_TOOL_PATTERNS)


def classify_tool_name(tool_name: str) -> tuple[str, str]:
    """Classify a tool name as ('allowed', 'allowlisted') or ('blocked', reason)."""
    if not isinstance(tool_name, str) or not tool_name.strip():
        return "blocked", "tool name must be a nonempty string"
    if tool_name in TOOL_SPECS:
        return "allowed", "allowlisted-read-only"
    if is_forbidden_tool(tool_name):
        return "blocked", f"forbidden mutating or unrestricted tool: {tool_name}"
    return "blocked", f"tool is not in the read-only allowlist: {tool_name}"


def get_tool_spec(tool_name: str) -> dict[str, Any]:
    """Return the public MCP-style schema specification for an allowlisted tool."""
    decision, reason = classify_tool_name(tool_name)
    if decision != "allowed":
        raise ToolValidationError(reason, code=-32001, status="blocked")
    raw = TOOL_SPECS[tool_name]
    public_props: dict[str, dict[str, Any]] = {}
    for prop_name in sorted(raw["properties"]):
        meta = raw["properties"][prop_name]
        prop: dict[str, Any] = {
            key: value
            for key, value in meta.items()
            if key not in {"itemEnum", "itemMaxLength", "itemPath", "path"}
        }
        if meta.get("type") == "array":
            item_schema: dict[str, Any] = dict(meta.get("items", {"type": "string"}))
            if "itemEnum" in meta:
                item_schema["enum"] = list(meta["itemEnum"])
            if "itemMaxLength" in meta:
                item_schema["maxLength"] = meta["itemMaxLength"]
            prop["items"] = item_schema
        public_props[prop_name] = prop
    return {
        "description": raw["description"],
        "inputSchema": {
            "additionalProperties": False,
            "properties": public_props,
            "required": list(raw["required"]),
            "type": "object",
        },
        "name": raw["name"],
        "readOnly": True,
    }


def list_tool_specs() -> list[dict[str, Any]]:
    """Return sorted specs for all 9 allowlisted read-only tools."""
    return [get_tool_spec(name) for name in sorted(ALLOWED_TOOL_NAMES)]


def _validate_string(name: str, value: Any, spec: dict[str, Any]) -> str:
    if not isinstance(value, str):
        raise ToolValidationError(f"argument '{name}' must be a string", code=-32602, status="error")
    if "\x00" in value:
        raise ToolValidationError(f"argument '{name}' contains NUL byte", code=-32602, status="blocked")
    min_len = spec.get("minLength")
    max_len = spec.get("maxLength")
    if min_len is not None and len(value) < min_len:
        raise ToolValidationError(
            f"argument '{name}' must have length >= {min_len}", code=-32602, status="error"
        )
    if max_len is not None and len(value) > max_len:
        raise ToolValidationError(
            f"argument '{name}' exceeds maxLength {max_len}", code=-32602, status="error"
        )
    if min_len is not None and min_len > 0 and not value.strip():
        raise ToolValidationError(
            f"argument '{name}' must not be blank", code=-32602, status="error"
        )
    if "enum" in spec and value not in spec["enum"]:
        raise ToolValidationError(
            f"argument '{name}' must be one of {spec['enum']}", code=-32602, status="error"
        )
    if "pattern" in spec and not re.fullmatch(spec["pattern"], value):
        raise ToolValidationError(
            f"argument '{name}' does not match required pattern", code=-32602, status="error"
        )
    if spec.get("path"):
        try:
            return normalize_rel_path(value)
        except IntegrationError as exc:
            raise ToolValidationError(str(exc), code=-32602, status="blocked") from exc
    return value


def _validate_integer(name: str, value: Any, spec: dict[str, Any]) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolValidationError(f"argument '{name}' must be an integer", code=-32602, status="error")
    minimum = spec.get("minimum")
    maximum = spec.get("maximum")
    if minimum is not None and value < minimum:
        raise ToolValidationError(
            f"argument '{name}' must be >= {minimum}, got {value}", code=-32602, status="error"
        )
    if maximum is not None and value > maximum:
        raise ToolValidationError(
            f"argument '{name}' must be <= {maximum}, got {value}", code=-32602, status="error"
        )
    return value


def _validate_boolean(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ToolValidationError(f"argument '{name}' must be a boolean", code=-32602, status="error")
    return value


def _validate_array(name: str, value: Any, spec: dict[str, Any]) -> list[Any]:
    if not isinstance(value, list):
        raise ToolValidationError(f"argument '{name}' must be an array", code=-32602, status="error")
    max_items = spec.get("maxItems")
    if max_items is not None and len(value) > max_items:
        raise ToolValidationError(
            f"argument '{name}' exceeds maxItems {max_items}", code=-32602, status="error"
        )
    item_spec = dict(spec.get("items", {}))
    item_type = item_spec.get("type", "string")
    item_max_len = spec.get("itemMaxLength")
    item_enum = spec.get("itemEnum")
    item_path = bool(spec.get("itemPath"))
    normalized: list[Any] = []
    for idx, item in enumerate(value):
        label = f"{name}[{idx}]"
        if item_type == "string":
            sub_spec: dict[str, Any] = {"minLength": 1}
            if item_max_len is not None:
                sub_spec["maxLength"] = item_max_len
            if item_enum is not None:
                sub_spec["enum"] = item_enum
            if item_path:
                sub_spec["path"] = True
            normalized.append(_validate_string(label, item, sub_spec))
        elif item_type == "integer":
            normalized.append(_validate_integer(label, item, item_spec))
        elif item_type == "boolean":
            normalized.append(_validate_boolean(label, item))
        else:
            raise ToolValidationError(
                f"unsupported array item type for '{name}': {item_type!r}",
                code=-32602,
                status="error",
            )
    return normalized


def validate_arguments(tool_name: str, arguments: Any) -> dict[str, Any]:
    """Validate and normalize arguments for an allowlisted tool."""
    decision, reason = classify_tool_name(tool_name)
    if decision != "allowed":
        raise ToolValidationError(reason, code=-32001, status="blocked")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise ToolValidationError("tool arguments must be a JSON object", code=-32602, status="error")

    spec = TOOL_SPECS[tool_name]
    props = spec["properties"]
    unknown = sorted(set(arguments) - set(props))
    if unknown:
        raise ToolValidationError(
            f"unexpected argument(s) for '{tool_name}': {', '.join(unknown)}",
            code=-32602,
            status="error",
        )
    missing = [key for key in spec["required"] if key not in arguments]
    if missing:
        raise ToolValidationError(
            f"missing required argument(s) for '{tool_name}': {', '.join(missing)}",
            code=-32602,
            status="error",
        )

    cleaned: dict[str, Any] = {}
    for key in sorted(arguments):
        val = arguments[key]
        prop_spec = props[key]
        kind = prop_spec["type"]
        if kind == "string":
            cleaned[key] = _validate_string(key, val, prop_spec)
        elif kind == "integer":
            cleaned[key] = _validate_integer(key, val, prop_spec)
        elif kind == "boolean":
            cleaned[key] = _validate_boolean(key, val)
        elif kind == "array":
            cleaned[key] = _validate_array(key, val, prop_spec)
        else:
            raise ToolValidationError(
                f"unsupported schema type '{kind}' for argument '{key}'",
                code=-32602,
                status="error",
            )

    if tool_name in {"knowledge_search", "knowledge_get"} and cleaned.get("mode") == "section":
        if not cleaned.get("section"):
            raise ToolValidationError(
                "argument 'section' is required when mode='section'",
                code=-32602,
                status="error",
            )

    return cleaned


def validate_tool_call(tool_name: str, arguments: Any) -> dict[str, Any]:
    """Validate both tool allowlist policy and arguments."""
    return validate_arguments(tool_name, arguments)
