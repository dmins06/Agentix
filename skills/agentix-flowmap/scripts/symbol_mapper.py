"""Static symbol and import extraction for Agentix FlowMap (stdlib-only, no code execution)."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import re
import sys
import tomllib
from pathlib import Path, PurePosixPath
from typing import Any

try:
    from . import flowmap_common as common
except ImportError:
    _SCRIPTS_DIR = str(Path(__file__).resolve().parent)
    if _SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, _SCRIPTS_DIR)
    import flowmap_common as common


DEFAULT_LIMITS = common.DEFAULT_LIMITS
FlowMapLimits = common.FlowMapLimits

_STDLIB_MODULES: frozenset[str] = frozenset(getattr(sys, "stdlib_module_names", ()))

_HONEST_LIMITATIONS: tuple[str, ...] = (
    "Dynamic imports (importlib.import_module, __import__, dynamic JS/TS import()) are not statically resolved.",
    "Reflection (getattr, setattr, globals, locals) and runtime decorators modifying signatures are not modeled.",
    "Monkey patching and runtime attribute injection are invisible to static analysis.",
    "Dependency injection containers, metaclasses, registries, and ORM descriptors are not evaluated.",
    "Generated code or artifacts absent from the analyzed repository tree are not covered.",
    "Plugin discovery via entry points or dynamic filesystem scanning is not resolved.",
    "Conditional imports (if/try/TYPE_CHECKING branches) are recorded statically without branch evaluation.",
    "Non-Python adapters use conservative lexical/regex or key-only parsing rather than full language ASTs.",
    "Sensitive credential filenames are skipped unread; config adapters extract keys and types only, never raw values.",
)

_SECRET_KEY_RE = re.compile(
    r"(?i)(?:password|passwd|secret|token|api[_-]?key|private[_-]?key|access[_-]?key|credential|auth[_-]?key)"
)

_JS_IMPORT_FROM_RE = re.compile(
    r"""^\s*(?:import|export)\s+(?:type\s+)?(?:(?:[^{};=]*\{[^{};]*\}[^{};=]*|[^{};=]+)\s+from\s+)?['"]([^'"]+)['"]""",
    re.MULTILINE,
)
_JS_REQUIRE_RE = re.compile(r"""\brequire\(\s*['"]([^'"]+)['"]\s*\)""")
_JS_DYNAMIC_IMPORT_RE = re.compile(r"""\bimport\(\s*['"]([^'"]+)['"]\s*\)""")
_JS_EXPORT_DECL_RE = re.compile(
    r"""^\s*export\s+(?:default\s+)?(?:async\s+)?(?:function\*?|class|const|let|var|interface|type|enum)\s+([^\s(<{=:;]+)""",
    re.MULTILINE,
)
_JS_EXPORT_LIST_RE = re.compile(r"""^\s*export\s*\{([^}]+)\}""", re.MULTILINE)
_JS_DEF_RE = re.compile(
    r"""^(?:export\s+(?:default\s+)?)?(async\s+)?(function\*?|class)\s+([A-Za-z_$][\w$]*)""",
    re.MULTILINE,
)

_SQL_TABLE_RE = re.compile(
    r"""(?ix)
    \b(CREATE\s+(?:TEMP(?:ORARY)?\s+)?TABLE(?:\s+IF\s+NOT\s+EXISTS)?
      |ALTER\s+TABLE(?:\s+IF\s+EXISTS)?
      |DROP\s+TABLE(?:\s+IF\s+EXISTS)?
      |INSERT\s+(?:OR\s+\w+\s+)?INTO
      |DELETE\s+FROM
      |UPDATE(?:\s+OR\s+\w+)?
      |FROM
      |JOIN)
    \s+([`"']?[A-Za-z_][\w.$]*[`"']?)
    """
)
_SQL_KEYWORDS = frozenset({
    "select", "where", "group", "order", "having", "limit", "offset",
    "union", "values", "set", "into", "lateral", "unnest", "dual",
    "only", "each", "row", "rows", "stdin", "stdout",
})

_YAML_TOP_KEY_RE = re.compile(r"""^(['"]?)([A-Za-z0-9_.\-/]+)\1\s*:(?:\s|$)""")

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_LINK_RE = re.compile(r"""!?\[([^\]]*)\]\(([^)\s]+)(?:\s+["'][^"']*["'])?\)""")
_MD_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")

_MERMAID_EDGE_RE = re.compile(
    r"""^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:--+>|==+>|\.\.+>|-\.+->|---+)(?:\|([^|]*)\|)?\s*([A-Za-z_][A-Za-z0-9_]*)"""
)
_MERMAID_NODE_PATTERNS = (
    re.compile(r"""\b([A-Za-z_][A-Za-z0-9_]*)\[\s*"([^"]+)"\s*\]"""),
    re.compile(r"""\b([A-Za-z_][A-Za-z0-9_]*)\[\s*([^\[\]\n]+?)\s*\]"""),
    re.compile(r"""\b([A-Za-z_][A-Za-z0-9_]*)\(\(\s*([^\(\)\n]+?)\s*\)\)"""),
    re.compile(r"""\b([A-Za-z_][A-Za-z0-9_]*)\(\s*([^\(\)\n]+?)\s*\)"""),
    re.compile(r"""\b([A-Za-z_][A-Za-z0-9_]*)\{\s*([^\{\}\n]+?)\s*\}"""),
)
_MERMAID_HEADER_KEYWORDS = frozenset({
    "flowchart", "graph", "subgraph", "end", "classDef", "class",
    "style", "linkStyle", "click", "direction", "sequenceDiagram",
    "stateDiagram", "classDiagram", "erDiagram",
})


def _meta_sha256(*parts: Any) -> str:
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return common.sha256_text(payload)


def _visibility(name: str) -> str:
    if name.startswith("__") and name.endswith("__") and len(name) > 4:
        return "dunder"
    if name.startswith("__"):
        return "private"
    if name.startswith("_"):
        return "protected"
    return "public"


def _is_python_path(rel_path: str) -> bool:
    return rel_path.endswith(".py") or rel_path.endswith(".pyi")


def _safe_unparse(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return type(node).__name__


def _redact_default_expr(node: ast.AST | None) -> str:
    if node is None:
        return ""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        redacted = common.redact_secrets(node.value)
        if redacted != node.value:
            return "'[REDACTED]'"
        if len(node.value) > 24:
            return "'...'"
    text = _safe_unparse(node)
    text = common.redact_secrets(text)
    if len(text) > 40:
        return text[:37] + "..."
    return text


def _is_secret_key(key: str) -> bool:
    return bool(_SECRET_KEY_RE.search(key))


def _make_symbol(
    *,
    rel_path: str,
    qualified_name: str,
    name: str,
    kind: str,
    parent: str | None,
    start_line: int,
    end_line: int,
    signature: str,
    decorators: list[str] | None = None,
    bases: list[str] | None = None,
    visibility: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    s_line = max(1, int(start_line))
    e_line = max(s_line, int(end_line))
    decs = list(decorators or [])
    base_list = list(bases or [])
    vis = visibility if visibility is not None else _visibility(name)
    sig = common.redact_secrets(signature)
    record: dict[str, Any] = {
        "symbol_id": f"{rel_path}::{qualified_name}",
        "qualified_name": qualified_name,
        "name": name,
        "kind": kind,
        "path": rel_path,
        "parent": parent,
        "start_line": s_line,
        "end_line": e_line,
        "signature": sig,
        "decorators": decs,
        "bases": base_list,
        "visibility": vis,
        "source_sha256": _meta_sha256(
            rel_path,
            qualified_name,
            kind,
            parent,
            s_line,
            e_line,
            sig,
            decs,
            base_list,
            vis,
        ),
    }
    if extra:
        record.update(extra)
    return record


def _empty_file_entry(
    *,
    rel_path: str,
    language: str,
    adapter: str,
    analysis_depth: str,
    module_name: str | None = None,
    file_sha256: str | None = None,
    errors: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "path": rel_path,
        "language": language,
        "adapter": adapter,
        "analysis_depth": analysis_depth,
        "module_name": module_name,
        "file_sha256": file_sha256,
        "symbols": [],
        "imports": [],
        "exports": [],
        "references": [],
        "errors": list(errors or []),
    }


def _path_to_module_info(norm_path: str) -> tuple[str, str, list[str]]:
    """Return (canonical_module_name, source_root, all_lookup_keys) for a Python path."""
    pure = PurePosixPath(norm_path)
    parts = list(pure.parts)
    if not parts:
        return "", "", []
    filename = parts[-1]
    stem = filename[:-4] if filename.endswith(".pyi") else filename[:-3]
    dir_parts = parts[:-1]

    def _module_from(d_parts: list[str]) -> str:
        if stem == "__init__":
            return ".".join(d_parts) if d_parts else "__init__"
        return ".".join([*d_parts, stem]) if d_parts else stem

    full_mod = _module_from(dir_parts)
    if dir_parts and dir_parts[0] == "src":
        src_mod = _module_from(dir_parts[1:])
        keys = sorted({k for k in (src_mod, full_mod) if k})
        return src_mod, "src", keys
    return full_mod, "", [full_mod] if full_mod else []


def build_module_index(paths: list[str]) -> dict[str, Any]:
    """Index Python modules across root and src/ layouts, flagging duplicate/ambiguous names."""
    norm_py_paths: set[str] = set()
    for raw in paths:
        try:
            norm = common.normalize_rel_path(raw)
        except common.FlowMapError:
            continue
        if _is_python_path(norm):
            norm_py_paths.add(norm)

    # Prefer .py over matching .pyi stubs so a stub beside its implementation is not ambiguous.
    py_stems = {p[:-3] for p in norm_py_paths if p.endswith(".py")}
    index_paths = sorted(
        p for p in norm_py_paths if not (p.endswith(".pyi") and p[:-4] in py_stems)
    )

    canonical_map: dict[str, set[str]] = {}
    alias_map: dict[str, set[str]] = {}
    path_to_module: dict[str, str] = {}
    path_to_source_root: dict[str, str] = {}
    packages: set[str] = set()

    for rel_path in index_paths:
        canonical, source_root, lookup_keys = _path_to_module_info(rel_path)
        if not canonical:
            continue
        path_to_module[rel_path] = canonical
        path_to_source_root[rel_path] = source_root
        canonical_map.setdefault(canonical, set()).add(rel_path)
        for key in lookup_keys:
            if key != canonical:
                alias_map.setdefault(key, set()).add(rel_path)

        # Register package names for __init__.py and ancestor directories.
        mod_parts = canonical.split(".")
        if rel_path.endswith("/__init__.py") or rel_path.endswith("/__init__.pyi"):
            for i in range(1, len(mod_parts) + 1):
                packages.add(".".join(mod_parts[:i]))
        elif len(mod_parts) > 1:
            for i in range(1, len(mod_parts)):
                packages.add(".".join(mod_parts[:i]))

    # Include .pyi paths that shadowed a .py file in path_to_module for metadata lookup.
    for rel_path in sorted(norm_py_paths):
        if rel_path not in path_to_module:
            canonical, source_root, _ = _path_to_module_info(rel_path)
            if canonical:
                path_to_module[rel_path] = canonical
                path_to_source_root[rel_path] = source_root

    modules: dict[str, list[str]] = {}
    for mod, cands in canonical_map.items():
        modules[mod] = sorted(cands)
    for mod, cands in alias_map.items():
        if mod not in modules:
            modules[mod] = sorted(cands)

    ambiguous = {
        mod: cands for mod, cands in sorted(modules.items()) if len(cands) > 1
    }
    return {
        "modules": dict(sorted(modules.items())),
        "ambiguous": ambiguous,
        "path_to_module": dict(sorted(path_to_module.items())),
        "path_to_source_root": dict(sorted(path_to_source_root.items())),
        "packages": sorted(packages),
    }


def _top_level_local_roots(module_index: dict[str, Any]) -> set[str]:
    roots: set[str] = set()
    for mod in module_index.get("modules", {}):
        roots.add(mod.split(".")[0])
    for pkg in module_index.get("packages", []):
        roots.add(pkg.split(".")[0])
    return roots


def _current_package_parts(rel_path: str, module_index: dict[str, Any]) -> list[str]:
    canonical = module_index.get("path_to_module", {}).get(rel_path)
    if not canonical:
        canonical, _, _ = _path_to_module_info(rel_path)
    if not canonical:
        return []
    is_init = rel_path.endswith("/__init__.py") or rel_path.endswith("/__init__.pyi") or rel_path in {"__init__.py", "__init__.pyi"}
    if is_init:
        return [] if canonical == "__init__" else canonical.split(".")
    parts = canonical.split(".")
    return parts[:-1]


def _resolve_python_import(
    *,
    rel_path: str,
    module: str | None,
    names: list[str],
    level: int,
    module_index: dict[str, Any],
) -> tuple[str, list[str]]:
    modules: dict[str, list[str]] = module_index.get("modules", {})
    packages: set[str] = set(module_index.get("packages", []))
    local_roots = _top_level_local_roots(module_index)

    if level > 0:
        pkg_parts = _current_package_parts(rel_path, module_index)
        pops = level - 1
        if pops >= len(pkg_parts):
            return "unresolved", []
        base_parts = pkg_parts[: len(pkg_parts) - pops]
        if module:
            base_mod = ".".join([*base_parts, *module.split(".")])
        else:
            base_mod = ".".join(base_parts)

        if not base_mod:
            return "unresolved", []

        targets: set[str] = set()
        ambiguous = False
        explicit_names = [n for n in names if n != "*"]

        if module is None:
            # e.g. from . import x, y
            for name in explicit_names:
                sub_mod = f"{base_mod}.{name}"
                sub_cands = modules.get(sub_mod, [])
                if sub_cands:
                    targets.update(sub_cands)
                    if len(sub_cands) > 1:
                        ambiguous = True
                elif base_mod in modules:
                    base_cands = modules[base_mod]
                    targets.update(base_cands)
                    if len(base_cands) > 1:
                        ambiguous = True
            if not explicit_names and base_mod in modules:
                base_cands = modules[base_mod]
                targets.update(base_cands)
                if len(base_cands) > 1:
                    ambiguous = True
        else:
            # e.g. from .sub import x, y  or  from ..pkg import y
            base_cands = modules.get(base_mod, [])
            if base_cands:
                targets.update(base_cands)
                if len(base_cands) > 1:
                    ambiguous = True
            for name in explicit_names:
                sub_mod = f"{base_mod}.{name}"
                sub_cands = modules.get(sub_mod, [])
                if sub_cands:
                    targets.update(sub_cands)
                    if len(sub_cands) > 1:
                        ambiguous = True

        if targets:
            return ("ambiguous" if ambiguous else "resolved-local"), sorted(targets)
        return "unresolved", []

    # Absolute import (level == 0)
    if not module:
        return "unresolved", []

    top = module.split(".")[0]
    direct_cands = modules.get(module, [])
    explicit_names = [n for n in names if n != "*"]

    # Check if explicit imported names resolve to submodules (e.g. from pkg import sub)
    sub_targets: set[str] = set()
    sub_ambiguous = False
    for name in explicit_names:
        sub_mod = f"{module}.{name}"
        cands = modules.get(sub_mod, [])
        if cands:
            sub_targets.update(cands)
            if len(cands) > 1:
                sub_ambiguous = True

    if sub_targets and not direct_cands:
        return ("ambiguous" if sub_ambiguous else "resolved-local"), sorted(sub_targets)
    if direct_cands:
        merged = set(direct_cands) | sub_targets
        is_amb = len(direct_cands) > 1 or sub_ambiguous
        return ("ambiguous" if is_amb else "resolved-local"), sorted(merged)

    if top in _STDLIB_MODULES:
        return "external", []
    if top in local_roots or module in packages:
        return "unresolved", []
    return "external", []


def _format_arg(arg: ast.arg) -> str:
    if arg.annotation is not None:
        return f"{arg.arg}: {_redact_default_expr(arg.annotation)}"
    return arg.arg


def _format_function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = node.args
    parts: list[str] = []

    pos_all = list(args.posonlyargs) + list(args.args)
    defaults = list(args.defaults)
    default_offset = len(pos_all) - len(defaults)

    for idx, arg in enumerate(args.posonlyargs):
        piece = _format_arg(arg)
        if idx >= default_offset:
            piece += f"={_redact_default_expr(defaults[idx - default_offset])}"
        parts.append(piece)
    if args.posonlyargs:
        parts.append("/")

    for idx, arg in enumerate(args.args, start=len(args.posonlyargs)):
        piece = _format_arg(arg)
        if idx >= default_offset:
            piece += f"={_redact_default_expr(defaults[idx - default_offset])}"
        parts.append(piece)

    if args.vararg is not None:
        parts.append(f"*{_format_arg(args.vararg)}")
    elif args.kwonlyargs:
        parts.append("*")

    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        piece = _format_arg(arg)
        if default is not None:
            piece += f"={_redact_default_expr(default)}"
        parts.append(piece)

    if args.kwarg is not None:
        parts.append(f"**{_format_arg(args.kwarg)}")

    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    ret = f" -> {_redact_default_expr(node.returns)}" if node.returns is not None else ""
    return common.redact_secrets(f"{prefix} {node.name}({', '.join(parts)}){ret}")


def _extract_all_strings(node: ast.AST | None) -> list[str]:
    if not isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return []
    out: list[str] = []
    for elt in node.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            out.append(elt.value)
    return out


def _is_constant_name(name: str) -> bool:
    return any(ch.isalpha() for ch in name) and name.isupper()


class LanguageAdapter:
    """Base interface for FlowMap static analysis adapters."""

    name: str = "UNSUPPORTED"
    analysis_depth: str = "unsupported"
    languages: frozenset[str] = frozenset()

    def supports(self, language: str, rel_path: str) -> bool:
        return language in self.languages

    def analyze(
        self,
        *,
        rel_path: str,
        language: str,
        text: str,
        file_sha256: str | None,
        module_index: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError


class _PythonSymbolVisitor(ast.NodeVisitor):
    def __init__(
        self,
        *,
        rel_path: str,
        module_name: str,
        module_index: dict[str, Any],
    ) -> None:
        self.rel_path = rel_path
        self.module_name = module_name
        self.module_index = module_index
        self.symbols: list[dict[str, Any]] = []
        self.imports: list[dict[str, Any]] = []
        self.references: list[dict[str, Any]] = []
        self.all_exports: list[str] = []
        self.has_dunder_all = False
        self.public_defs: list[str] = []
        self.reexports: list[str] = []
        self._scope_stack: list[tuple[str, str]] = []  # (qualified_name, scope_kind)
        self._seen_assigns: set[str] = set()
        self._branch_depth = 0

    def _current_parent(self) -> str:
        return self._scope_stack[-1][0] if self._scope_stack else self.module_name

    def _current_scope_kind(self) -> str:
        return self._scope_stack[-1][1] if self._scope_stack else "module"

    def _qualify(self, name: str) -> str:
        if not self._scope_stack:
            return name
        return f"{self._scope_stack[-1][0]}.{name}"

    def _node_end(self, node: ast.AST) -> int:
        start = int(getattr(node, "lineno", 1) or 1)
        end = getattr(node, "end_lineno", None)
        return max(start, int(end) if end is not None else start)

    def _record_module_assign(
        self,
        target: ast.AST,
        *,
        line: int,
        end_line: int,
        annotation: str | None = None,
        value: ast.AST | None = None,
    ) -> None:
        if not isinstance(target, ast.Name):
            return
        name = target.id
        if name == "__all__":
            self.has_dunder_all = True
            self.all_exports.extend(_extract_all_strings(value))
        if name in self._seen_assigns:
            return
        self._seen_assigns.add(name)
        kind = "constant" if _is_constant_name(name) else "assignment"
        sig = f"{name}: {annotation}" if annotation else f"{name} = ..."
        self.symbols.append(
            _make_symbol(
                rel_path=self.rel_path,
                qualified_name=name,
                name=name,
                kind=kind,
                parent=self.module_name,
                start_line=line,
                end_line=end_line,
                signature=sig,
            )
        )
        if not name.startswith("_"):
            self.public_defs.append(name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qname = self._qualify(node.name)
        parent = self._current_parent()
        bases = [common.redact_secrets(_safe_unparse(b)) for b in node.bases]
        kw_bases = [
            f"{kw.arg}={_redact_default_expr(kw.value)}"
            for kw in node.keywords
            if kw.arg
        ]
        decs = [common.redact_secrets(_safe_unparse(d)) for d in node.decorator_list]
        sig_args = [*bases, *kw_bases]
        sig = f"class {node.name}({', '.join(sig_args)})" if sig_args else f"class {node.name}"
        self.symbols.append(
            _make_symbol(
                rel_path=self.rel_path,
                qualified_name=qname,
                name=node.name,
                kind="class",
                parent=parent,
                start_line=node.lineno,
                end_line=self._node_end(node),
                signature=sig,
                decorators=decs,
                bases=bases,
            )
        )
        if not self._scope_stack and not node.name.startswith("_"):
            self.public_defs.append(node.name)
        self._scope_stack.append((qname, "class"))
        for stmt in node.body:
            self.visit(stmt)
        self._scope_stack.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        qname = self._qualify(node.name)
        parent = self._current_parent()
        scope_kind = self._current_scope_kind()
        is_method = scope_kind == "class"
        is_async = isinstance(node, ast.AsyncFunctionDef)
        if is_method:
            kind = "async-method" if is_async else "method"
        else:
            kind = "async-function" if is_async else "function"
        decs = [common.redact_secrets(_safe_unparse(d)) for d in node.decorator_list]
        sig = _format_function_signature(node)
        self.symbols.append(
            _make_symbol(
                rel_path=self.rel_path,
                qualified_name=qname,
                name=node.name,
                kind=kind,
                parent=parent,
                start_line=node.lineno,
                end_line=self._node_end(node),
                signature=sig,
                decorators=decs,
            )
        )
        if not self._scope_stack and not node.name.startswith("_"):
            self.public_defs.append(node.name)
        self._scope_stack.append((qname, "function"))
        for stmt in node.body:
            self.visit(stmt)
        self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if not self._scope_stack:
            end_line = self._node_end(node)
            for target in node.targets:
                self._record_module_assign(
                    target,
                    line=node.lineno,
                    end_line=end_line,
                    value=node.value,
                )
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if not self._scope_stack:
            ann = _redact_default_expr(node.annotation)
            self._record_module_assign(
                node.target,
                line=node.lineno,
                end_line=self._node_end(node),
                annotation=ann,
                value=node.value,
            )
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if not self._scope_stack and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            if isinstance(node.op, ast.Add):
                self.has_dunder_all = True
                self.all_exports.extend(_extract_all_strings(node.value))
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            raw = f"import {alias.name} as {alias.asname}" if alias.asname else f"import {alias.name}"
            resolution, targets = _resolve_python_import(
                rel_path=self.rel_path,
                module=alias.name,
                names=[alias.name],
                level=0,
                module_index=self.module_index,
            )
            aliases = [{"name": alias.name, "asname": alias.asname}] if alias.asname else []
            self.imports.append({
                "raw": raw,
                "module": alias.name,
                "names": [alias.name],
                "aliases": aliases,
                "level": 0,
                "line": node.lineno,
                "resolution": resolution,
                "targets": targets,
                "conditional": bool(self._scope_stack or self._branch_depth > 0),
            })
            if not self._scope_stack and alias.asname == alias.name and not alias.name.startswith("_"):
                self.reexports.append(alias.asname)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        level = int(node.level or 0)
        module = node.module
        names = sorted(a.name for a in node.names)
        aliases = sorted(
            ({"name": a.name, "asname": a.asname} for a in node.names if a.asname),
            key=lambda item: (item["name"], item["asname"] or ""),
        )
        raw_names = ", ".join(
            f"{a.name} as {a.asname}" if a.asname else a.name for a in node.names
        )
        raw = f"from {'.' * level}{module or ''} import {raw_names}"
        resolution, targets = _resolve_python_import(
            rel_path=self.rel_path,
            module=module,
            names=names,
            level=level,
            module_index=self.module_index,
        )
        self.imports.append({
            "raw": raw,
            "module": module,
            "names": names,
            "aliases": aliases,
            "level": level,
            "line": node.lineno,
            "resolution": resolution,
            "targets": targets,
            "conditional": bool(self._scope_stack or self._branch_depth > 0),
        })
        if not self._scope_stack:
            for a in node.names:
                if a.name != "*" and a.asname == a.name and not a.name.startswith("_"):
                    self.reexports.append(a.asname)

    def visit_Call(self, node: ast.Call) -> None:
        func_name = _safe_unparse(node.func)
        if func_name in {"importlib.import_module", "import_module", "__import__"}:
            self.references.append({
                "kind": "dynamic-import",
                "line": node.lineno,
                "target": func_name,
            })
        self.generic_visit(node)

    def _visit_branch(self, node: ast.AST) -> None:
        self._branch_depth += 1
        self.generic_visit(node)
        self._branch_depth -= 1

    def visit_If(self, node: ast.If) -> None:
        self._visit_branch(node)

    def visit_Try(self, node: ast.Try) -> None:
        self._visit_branch(node)

    def visit_TryStar(self, node: ast.TryStar) -> None:
        self._visit_branch(node)


class PythonASTAdapter(LanguageAdapter):
    """Full Python AST static extraction via stdlib ast.parse (never executes code)."""

    name = "PYTHON_AST"
    analysis_depth = "python-ast"
    languages = frozenset({"python"})

    def analyze(
        self,
        *,
        rel_path: str,
        language: str,
        text: str,
        file_sha256: str | None,
        module_index: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        idx = module_index if module_index is not None else build_module_index([rel_path])
        module_name = idx.get("path_to_module", {}).get(rel_path)
        if not module_name:
            module_name, _, _ = _path_to_module_info(rel_path)
        if not module_name:
            module_name = PurePosixPath(rel_path).stem

        entry = _empty_file_entry(
            rel_path=rel_path,
            language=language,
            adapter=self.name,
            analysis_depth=self.analysis_depth,
            module_name=module_name,
            file_sha256=file_sha256,
        )

        try:
            tree = ast.parse(text, filename=rel_path)
        except SyntaxError as exc:
            lineno = exc.lineno or 0
            msg = f"SyntaxError at line {lineno}: {exc.msg}" if lineno else f"SyntaxError: {exc.msg}"
            entry["errors"].append(msg)
            return entry
        except (ValueError, RecursionError) as exc:
            entry["errors"].append(f"{type(exc).__name__}: {exc}")
            return entry

        total_lines = max(1, len(text.splitlines()))
        module_symbol = _make_symbol(
            rel_path=rel_path,
            qualified_name=module_name,
            name=module_name.split(".")[-1],
            kind="module",
            parent=None,
            start_line=1,
            end_line=total_lines,
            signature=f"module {module_name}",
            visibility="public",
        )

        visitor = _PythonSymbolVisitor(
            rel_path=rel_path,
            module_name=module_name,
            module_index=idx,
        )
        visitor.visit(tree)

        symbols = [module_symbol, *visitor.symbols]
        symbols.sort(
            key=lambda s: (
                0 if s["kind"] == "module" else 1,
                s["start_line"],
                s["end_line"],
                s["qualified_name"],
                s["kind"],
            )
        )
        imports = sorted(
            visitor.imports,
            key=lambda item: (item["line"], item["raw"], item["module"] or ""),
        )
        references = sorted(
            visitor.references,
            key=lambda item: (item.get("line", 0), item.get("kind", ""), str(item.get("target", ""))),
        )
        if visitor.has_dunder_all:
            exports = sorted(set(visitor.all_exports))
        else:
            exports = sorted(set(visitor.public_defs) | set(visitor.reexports))

        entry["symbols"] = symbols
        entry["imports"] = imports
        entry["exports"] = exports
        entry["references"] = references
        return entry


class JavaScriptTypeScriptLexicalAdapter(LanguageAdapter):
    """Conservative regex-based JS/TS import, export, and top-level declaration extraction."""

    name = "JS_TS_LEXICAL"
    analysis_depth = "lightweight-lexical"
    languages = frozenset({"javascript", "typescript"})

    @staticmethod
    def _line_of(text: str, offset: int) -> int:
        return text.count("\n", 0, offset) + 1

    def analyze(
        self,
        *,
        rel_path: str,
        language: str,
        text: str,
        file_sha256: str | None,
        module_index: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = _empty_file_entry(
            rel_path=rel_path,
            language=language,
            adapter=self.name,
            analysis_depth=self.analysis_depth,
            file_sha256=file_sha256,
        )
        imports: list[dict[str, Any]] = []
        exports: set[str] = set()
        symbols: list[dict[str, Any]] = []
        references: list[dict[str, Any]] = []

        for match in _JS_IMPORT_FROM_RE.finditer(text):
            spec = match.group(1)
            line = self._line_of(text, match.start())
            resolution = "unresolved" if spec.startswith(".") else "external"
            imports.append({
                "raw": common.redact_secrets(match.group(0).strip().splitlines()[0]),
                "module": spec,
                "names": [spec],
                "level": 1 if spec.startswith("./") else (2 if spec.startswith("../") else 0),
                "line": line,
                "resolution": resolution,
                "targets": [],
            })

        for match in _JS_REQUIRE_RE.finditer(text):
            spec = match.group(1)
            line = self._line_of(text, match.start())
            resolution = "unresolved" if spec.startswith(".") else "external"
            imports.append({
                "raw": f"require({spec!r})",
                "module": spec,
                "names": [spec],
                "level": 1 if spec.startswith("./") else (2 if spec.startswith("../") else 0),
                "line": line,
                "resolution": resolution,
                "targets": [],
            })

        for match in _JS_DYNAMIC_IMPORT_RE.finditer(text):
            references.append({
                "kind": "dynamic-import",
                "line": self._line_of(text, match.start()),
                "target": common.redact_secrets(match.group(1)),
            })

        for match in _JS_EXPORT_DECL_RE.finditer(text):
            exports.add(match.group(1))
        for match in _JS_EXPORT_LIST_RE.finditer(text):
            for part in match.group(1).split(","):
                token = part.strip()
                if not token:
                    continue
                if " as " in token:
                    token = token.split(" as ", 1)[1].strip()
                if token:
                    exports.add(token)

        seen_syms: set[str] = set()
        for match in _JS_DEF_RE.finditer(text):
            is_async = bool(match.group(1))
            kw = match.group(2)
            name = match.group(3)
            if name in seen_syms:
                continue
            seen_syms.add(name)
            line = self._line_of(text, match.start())
            if kw == "class":
                kind = "class"
                sig = f"class {name}"
            else:
                kind = "async-function" if is_async else "function"
                sig = f"{'async ' if is_async else ''}function {name}()"
            symbols.append(
                _make_symbol(
                    rel_path=rel_path,
                    qualified_name=name,
                    name=name,
                    kind=kind,
                    parent=None,
                    start_line=line,
                    end_line=line,
                    signature=sig,
                    visibility="public",
                )
            )

        entry["symbols"] = sorted(symbols, key=lambda s: (s["start_line"], s["qualified_name"]))
        entry["imports"] = sorted(imports, key=lambda i: (i["line"], i["raw"], i["module"] or ""))
        entry["exports"] = sorted(exports)
        entry["references"] = sorted(references, key=lambda r: (r.get("line", 0), r.get("target", "")))
        return entry


class SQLLexicalAdapter(LanguageAdapter):
    """Conservative SQL table reference extractor."""

    name = "SQL_LEXICAL"
    analysis_depth = "lightweight-lexical"
    languages = frozenset({"sql"})

    def analyze(
        self,
        *,
        rel_path: str,
        language: str,
        text: str,
        file_sha256: str | None,
        module_index: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = _empty_file_entry(
            rel_path=rel_path,
            language=language,
            adapter=self.name,
            analysis_depth=self.analysis_depth,
            file_sha256=file_sha256,
        )
        # Strip SQL comments conservatively while preserving newlines for line numbers.
        cleaned = re.sub(r"--[^\n]*", "", text)
        cleaned = re.sub(r"/\*[\s\S]*?\*/", lambda m: "\n" * m.group(0).count("\n"), cleaned)

        seen_tables: dict[str, int] = {}
        refs: list[dict[str, Any]] = []
        for match in _SQL_TABLE_RE.finditer(cleaned):
            op_raw = " ".join(match.group(1).upper().split())
            table = match.group(2).strip("`\"'")
            if table.lower() in _SQL_KEYWORDS:
                continue
            line = cleaned.count("\n", 0, match.start()) + 1
            if op_raw.startswith("CREATE"):
                op = "create"
            elif op_raw.startswith("ALTER"):
                op = "alter"
            elif op_raw.startswith("DROP"):
                op = "drop"
            elif op_raw.startswith(("INSERT", "UPDATE", "DELETE")):
                op = "write"
            else:
                op = "read"
            refs.append({"kind": "table-ref", "table": table, "operation": op, "line": line})
            seen_tables.setdefault(table, line)

        symbols = [
            _make_symbol(
                rel_path=rel_path,
                qualified_name=f"table:{table}",
                name=table,
                kind="table-ref",
                parent=None,
                start_line=line,
                end_line=line,
                signature=f"table {table}",
                visibility="public",
            )
            for table, line in sorted(seen_tables.items(), key=lambda kv: (kv[1], kv[0]))
        ]
        entry["symbols"] = symbols
        entry["references"] = sorted(refs, key=lambda r: (r["line"], r["table"], r["operation"]))
        return entry


class ConfigLexicalAdapter(LanguageAdapter):
    """Top-level configuration key extractor for JSON/TOML/YAML with strict value omission."""

    name = "CONFIG_LEXICAL"
    analysis_depth = "lightweight-lexical"
    languages = frozenset({"json", "yaml", "toml"})

    @staticmethod
    def _value_type(value: Any) -> str:
        if value is None:
            return "null"
        if isinstance(value, bool):
            return "boolean"
        if isinstance(value, (int, float)):
            return "number"
        if isinstance(value, str):
            return "string"
        if isinstance(value, list):
            return "array"
        if isinstance(value, dict):
            return "object"
        return type(value).__name__

    def analyze(
        self,
        *,
        rel_path: str,
        language: str,
        text: str,
        file_sha256: str | None,
        module_index: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = _empty_file_entry(
            rel_path=rel_path,
            language=language,
            adapter=self.name,
            analysis_depth=self.analysis_depth,
            file_sha256=file_sha256,
        )
        symbols: list[dict[str, Any]] = []
        lines = text.splitlines()

        def _find_key_line(key: str) -> int:
            needle = f'"{key}"'
            for idx, line in enumerate(lines, start=1):
                if needle in line or re.match(rf"^\s*{re.escape(key)}\s*[:=]", line):
                    return idx
            return 1

        if language == "json":
            try:
                data = json.loads(
                    text,
                    object_pairs_hook=common._strict_object_pairs,
                    parse_constant=common._reject_json_constant,
                )
            except (ValueError, common.FlowMapError) as exc:
                entry["errors"].append(f"JSON parse error: {exc}")
                return entry
            if isinstance(data, dict):
                for key in sorted(data.keys()):
                    val_type = self._value_type(data[key])
                    secret_like = _is_secret_key(key)
                    sig = f"{key}: [REDACTED]" if secret_like else f"{key}: {val_type}"
                    line = _find_key_line(key)
                    symbols.append(
                        _make_symbol(
                            rel_path=rel_path,
                            qualified_name=key,
                            name=key,
                            kind="config-key",
                            parent=None,
                            start_line=line,
                            end_line=line,
                            signature=sig,
                            visibility="public",
                            extra={"secret_like": secret_like, "value_type": val_type},
                        )
                    )
        elif language == "toml":
            try:
                data = tomllib.loads(text)
            except tomllib.TOMLDecodeError as exc:
                entry["errors"].append(f"TOML parse error: {exc}")
                return entry
            for key in sorted(data.keys()):
                val_type = self._value_type(data[key])
                secret_like = _is_secret_key(key)
                sig = f"{key}: [REDACTED]" if secret_like else f"{key}: {val_type}"
                line = _find_key_line(key)
                symbols.append(
                    _make_symbol(
                        rel_path=rel_path,
                        qualified_name=key,
                        name=key,
                        kind="config-key",
                        parent=None,
                        start_line=line,
                        end_line=line,
                        signature=sig,
                        visibility="public",
                        extra={"secret_like": secret_like, "value_type": val_type},
                    )
                )
        elif language == "yaml":
            seen_keys: set[str] = set()
            for idx, line in enumerate(lines, start=1):
                if not line or line[0].isspace() or line.startswith(("#", "---", "...")):
                    continue
                match = _YAML_TOP_KEY_RE.match(line)
                if not match:
                    continue
                key = match.group(2)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                secret_like = _is_secret_key(key)
                sig = f"{key}: [REDACTED]" if secret_like else f"{key}: yaml-key"
                symbols.append(
                    _make_symbol(
                        rel_path=rel_path,
                        qualified_name=key,
                        name=key,
                        kind="config-key",
                        parent=None,
                        start_line=idx,
                        end_line=idx,
                        signature=sig,
                        visibility="public",
                        extra={"secret_like": secret_like, "value_type": "unknown"},
                    )
                )

        entry["symbols"] = sorted(symbols, key=lambda s: (s["qualified_name"], s["start_line"]))
        return entry


class MarkdownLexicalAdapter(LanguageAdapter):
    """Conservative Markdown heading and link extractor (skips fenced code blocks)."""

    name = "MARKDOWN_LEXICAL"
    analysis_depth = "lightweight-lexical"
    languages = frozenset({"markdown"})

    def analyze(
        self,
        *,
        rel_path: str,
        language: str,
        text: str,
        file_sha256: str | None,
        module_index: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = _empty_file_entry(
            rel_path=rel_path,
            language=language,
            adapter=self.name,
            analysis_depth=self.analysis_depth,
            file_sha256=file_sha256,
        )
        symbols: list[dict[str, Any]] = []
        references: list[dict[str, Any]] = []
        in_fence = False
        seen_headings: dict[str, int] = {}

        for idx, line in enumerate(text.splitlines(), start=1):
            if _MD_FENCE_RE.match(line):
                in_fence = not in_fence
                continue
            if in_fence:
                continue

            h_match = _MD_HEADING_RE.match(line)
            if h_match:
                level = len(h_match.group(1))
                title = common.redact_secrets(h_match.group(2).strip())
                count = seen_headings.get(title, 0) + 1
                seen_headings[title] = count
                qname = title if count == 1 else f"{title}#{count}"
                symbols.append(
                    _make_symbol(
                        rel_path=rel_path,
                        qualified_name=qname,
                        name=title,
                        kind="heading",
                        parent=None,
                        start_line=idx,
                        end_line=idx,
                        signature=f"h{level} {title}",
                        visibility="public",
                        extra={"heading_level": level},
                    )
                )

            for l_match in _MD_LINK_RE.finditer(line):
                label = common.redact_secrets(l_match.group(1).strip())
                target = common.redact_secrets(l_match.group(2).strip())
                if target.startswith(("http://", "https://", "mailto:")):
                    link_kind = "external-url"
                elif target.startswith("#"):
                    link_kind = "anchor"
                else:
                    link_kind = "local-link"
                references.append({
                    "kind": link_kind,
                    "label": label,
                    "target": target,
                    "line": idx,
                })

        entry["symbols"] = sorted(symbols, key=lambda s: (s["start_line"], s["qualified_name"]))
        entry["references"] = sorted(references, key=lambda r: (r["line"], r["target"], r["kind"]))
        return entry


class MermaidLexicalAdapter(LanguageAdapter):
    """Conservative Mermaid flowchart node and edge extractor."""

    name = "MERMAID_LEXICAL"
    analysis_depth = "lightweight-lexical"
    languages = frozenset({"mermaid"})

    def analyze(
        self,
        *,
        rel_path: str,
        language: str,
        text: str,
        file_sha256: str | None,
        module_index: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = _empty_file_entry(
            rel_path=rel_path,
            language=language,
            adapter=self.name,
            analysis_depth=self.analysis_depth,
            file_sha256=file_sha256,
        )
        nodes: dict[str, tuple[int, str]] = {}
        edges: list[dict[str, Any]] = []

        for idx, raw_line in enumerate(text.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("%%"):
                continue
            first_token = stripped.split()[0]
            if first_token in _MERMAID_HEADER_KEYWORDS:
                continue

            for pat in _MERMAID_NODE_PATTERNS:
                for match in pat.finditer(stripped):
                    node_id = match.group(1)
                    if node_id in _MERMAID_HEADER_KEYWORDS:
                        continue
                    label = common.sanitize_mermaid_label(common.redact_secrets(match.group(2)))
                    nodes.setdefault(node_id, (idx, label))

            e_match = _MERMAID_EDGE_RE.match(stripped)
            if e_match:
                src, edge_label, dst = e_match.group(1), e_match.group(2), e_match.group(3)
                edges.append({
                    "kind": "mermaid-edge",
                    "source": src,
                    "target": dst,
                    "label": common.sanitize_mermaid_label(common.redact_secrets(edge_label)) if edge_label else "",
                    "line": idx,
                })
                nodes.setdefault(src, (idx, src))
                nodes.setdefault(dst, (idx, dst))

        entry["symbols"] = [
            _make_symbol(
                rel_path=rel_path,
                qualified_name=node_id,
                name=label,
                kind="diagram-node",
                parent=None,
                start_line=line,
                end_line=line,
                signature=f"{node_id}[{label}]",
                visibility="public",
            )
            for node_id, (line, label) in sorted(nodes.items(), key=lambda kv: (kv[1][0], kv[0]))
        ]
        entry["references"] = sorted(
            edges,
            key=lambda e: (e["line"], e["source"], e["target"], e["label"]),
        )
        return entry


class UnsupportedAdapter(LanguageAdapter):
    """Explicit unsupported fallback adapter."""

    name = "UNSUPPORTED"
    analysis_depth = "unsupported"
    languages = frozenset()

    def supports(self, language: str, rel_path: str) -> bool:
        return True

    def analyze(
        self,
        *,
        rel_path: str,
        language: str,
        text: str,
        file_sha256: str | None,
        module_index: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return _empty_file_entry(
            rel_path=rel_path,
            language=language,
            adapter=self.name,
            analysis_depth=self.analysis_depth,
            file_sha256=file_sha256,
        )


PYTHON_AST = PythonASTAdapter()
JS_TS_LEXICAL = JavaScriptTypeScriptLexicalAdapter()
SQL_LEXICAL = SQLLexicalAdapter()
CONFIG_LEXICAL = ConfigLexicalAdapter()
MARKDOWN_LEXICAL = MarkdownLexicalAdapter()
MERMAID_LEXICAL = MermaidLexicalAdapter()
UNSUPPORTED = UnsupportedAdapter()

ADAPTER_REGISTRY: tuple[LanguageAdapter, ...] = (
    PYTHON_AST,
    JS_TS_LEXICAL,
    SQL_LEXICAL,
    CONFIG_LEXICAL,
    MARKDOWN_LEXICAL,
    MERMAID_LEXICAL,
    UNSUPPORTED,
)


def get_adapter(language: str, rel_path: str) -> LanguageAdapter:
    for adapter in ADAPTER_REGISTRY:
        if adapter.supports(language, rel_path):
            return adapter
    return UNSUPPORTED


def _analyze_file_with_stats(
    root: Path,
    rel_path: str,
    *,
    module_index: dict[str, Any] | None = None,
    limits: FlowMapLimits = DEFAULT_LIMITS,
) -> tuple[dict[str, Any], int, list[dict[str, Any]]]:
    try:
        norm, target = common.safe_rel_path(root, rel_path)
    except common.FlowMapError as exc:
        safe_label = str(rel_path).replace("\\", "/")
        err_msg = str(exc)
        entry = _empty_file_entry(
            rel_path=safe_label or "<invalid>",
            language="other",
            adapter=UNSUPPORTED.name,
            analysis_depth="metadata-only",
            errors=[err_msg],
        )
        return entry, 0, [{"path": entry["path"], "kind": "security", "line": None, "message": err_msg}]

    language = common.classify_language(norm)
    adapter = get_adapter(language, norm)

    if common.is_secret_filename(norm):
        msg = "skipped sensitive filename"
        entry = _empty_file_entry(
            rel_path=norm,
            language=language,
            adapter=adapter.name,
            analysis_depth="metadata-only",
            errors=[msg],
        )
        return entry, 0, [{"path": norm, "kind": "security", "line": None, "message": msg}]

    # Check parent directories inside root don't escape via symlink, and block symlink-to-secret.
    root_resolved = Path(root).resolve()
    if not target.parent.resolve().is_relative_to(root_resolved):
        msg = f"parent directory symlink escape rejected: {norm}"
        entry = _empty_file_entry(
            rel_path=norm,
            language=language,
            adapter=adapter.name,
            analysis_depth="metadata-only",
            errors=[msg],
        )
        return entry, 0, [{"path": norm, "kind": "security", "line": None, "message": msg}]
    if target.is_symlink():
        resolved_target = target.resolve()
        if resolved_target.is_relative_to(root_resolved):
            target_rel = resolved_target.relative_to(root_resolved).as_posix()
            if common.is_secret_filename(target_rel):
                msg = "skipped symlink pointing to sensitive filename"
                entry = _empty_file_entry(
                    rel_path=norm,
                    language=language,
                    adapter=adapter.name,
                    analysis_depth="metadata-only",
                    errors=[msg],
                )
                return entry, 0, [{"path": norm, "kind": "security", "line": None, "message": msg}]

    if not target.exists() or not target.is_file():
        msg = f"file does not exist or is not a regular file: {norm}"
        entry = _empty_file_entry(
            rel_path=norm,
            language=language,
            adapter=adapter.name,
            analysis_depth="metadata-only",
            errors=[msg],
        )
        return entry, 0, [{"path": norm, "kind": "io", "line": None, "message": msg}]

    try:
        st = target.stat()
    except OSError as exc:
        msg = f"stat failed: {exc}"
        entry = _empty_file_entry(
            rel_path=norm,
            language=language,
            adapter=adapter.name,
            analysis_depth="metadata-only",
            errors=[msg],
        )
        return entry, 0, [{"path": norm, "kind": "io", "line": None, "message": msg}]

    if st.st_size > limits.max_ast_bytes:
        msg = f"file exceeds max_ast_bytes ({st.st_size} > {limits.max_ast_bytes})"
        entry = _empty_file_entry(
            rel_path=norm,
            language=language,
            adapter=adapter.name,
            analysis_depth="metadata-only",
            errors=[msg],
        )
        return entry, 0, [{"path": norm, "kind": "limit", "line": None, "message": msg}]

    if adapter is UNSUPPORTED:
        return (
            _empty_file_entry(
                rel_path=norm,
                language=language,
                adapter=adapter.name,
                analysis_depth=adapter.analysis_depth,
            ),
            0,
            [],
        )

    try:
        raw = target.read_bytes()
    except OSError as exc:
        msg = f"read failed: {exc}"
        entry = _empty_file_entry(
            rel_path=norm,
            language=language,
            adapter=adapter.name,
            analysis_depth="metadata-only",
            errors=[msg],
        )
        return entry, 0, [{"path": norm, "kind": "io", "line": None, "message": msg}]

    bytes_read = len(raw)
    if common.is_binary_bytes(raw):
        msg = "binary file skipped"
        entry = _empty_file_entry(
            rel_path=norm,
            language=language,
            adapter=UNSUPPORTED.name,
            analysis_depth="unsupported",
            file_sha256=common.sha256_bytes(raw),
            errors=[msg],
        )
        return entry, bytes_read, []

    file_sha = common.sha256_bytes(raw)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        msg = f"UnicodeDecodeError: {exc}"
        entry = _empty_file_entry(
            rel_path=norm,
            language=language,
            adapter=adapter.name,
            analysis_depth=adapter.analysis_depth,
            file_sha256=file_sha,
            errors=[msg],
        )
        return entry, bytes_read, [{"path": norm, "kind": "encoding", "line": None, "message": msg}]

    entry = adapter.analyze(
        rel_path=norm,
        language=language,
        text=text,
        file_sha256=file_sha,
        module_index=module_index,
    )
    parse_errors: list[dict[str, Any]] = []
    for err in entry.get("errors", []):
        line_match = re.search(r"\bline\s+(\d+)\b", err)
        parse_errors.append({
            "path": norm,
            "kind": "parse",
            "line": int(line_match.group(1)) if line_match else None,
            "message": err,
        })
    return entry, bytes_read, parse_errors


def analyze_file(
    root: Path,
    rel_path: str,
    *,
    module_index: dict[str, Any] | None = None,
    limits: FlowMapLimits = DEFAULT_LIMITS,
) -> dict[str, Any]:
    """Analyze a single repository-relative file strictly without executing code."""
    entry, _, _ = _analyze_file_with_stats(
        root,
        rel_path,
        module_index=module_index,
        limits=limits,
    )
    return entry


def _affected_modules_for_paths(
    paths: set[str],
    *indexes: dict[str, Any],
) -> tuple[set[str], set[str], set[str]]:
    """Return (full_module_names, leaf_names, top_level_names) for affected Python paths."""
    full_mods: set[str] = set()
    leaves: set[str] = set()
    tops: set[str] = set()
    for p in paths:
        if not _is_python_path(p):
            continue
        canonical, _, lookup_keys = _path_to_module_info(p)
        for key in lookup_keys:
            full_mods.add(key)
            tops.add(key.split(".")[0])
            leaves.add(key.split(".")[-1])
        if canonical:
            full_mods.add(canonical)
            tops.add(canonical.split(".")[0])
            leaves.add(canonical.split(".")[-1])
        for idx in indexes:
            mapped = idx.get("path_to_module", {}).get(p)
            if mapped:
                full_mods.add(mapped)
                tops.add(mapped.split(".")[0])
                leaves.add(mapped.split(".")[-1])
    return full_mods, leaves, tops


def _imports_could_be_affected(
    entry: dict[str, Any],
    *,
    structural_py_paths: set[str],
    affected_mods: set[str],
    affected_leaves: set[str],
    affected_tops: set[str],
) -> bool:
    if entry.get("language") != "python":
        return False
    for imp in entry.get("imports", []):
        targets = set(imp.get("targets") or [])
        if targets & structural_py_paths:
            return True
        mod = imp.get("module") or ""
        level = int(imp.get("level") or 0)
        names = imp.get("names") or []
        if level > 0:
            if mod and (mod in affected_mods or mod in affected_leaves or any(m.endswith(f".{mod}") for m in affected_mods)):
                return True
            if any(n in affected_leaves for n in names):
                return True
            if imp.get("resolution") in {"unresolved", "ambiguous"}:
                return True
        else:
            if mod in affected_mods:
                return True
            if any(f"{mod}.{n}" in affected_mods for n in names if n != "*"):
                return True
            if mod and mod.split(".")[0] in affected_tops and imp.get("resolution") in {"unresolved", "ambiguous", "external"}:
                return True
    return False


def map_symbols(
    root: Path,
    fingerprints: dict[str, Any],
    *,
    source_snapshot_id: str | None = None,
    previous_symbol_map: dict[str, Any] | None = None,
    changed_paths: list[str] | None = None,
    deleted_paths: list[str] | None = None,
    limits: FlowMapLimits = DEFAULT_LIMITS,
) -> dict[str, Any]:
    """Build or incrementally update a schema-compliant Symbol Map for a repository."""
    norm_fps: dict[str, dict[str, Any]] = {}
    parse_errors: list[dict[str, Any]] = []

    for raw_path, meta in sorted(fingerprints.items()):
        try:
            norm = common.normalize_rel_path(raw_path)
        except common.FlowMapError as exc:
            parse_errors.append({
                "path": str(raw_path).replace("\\", "/"),
                "kind": "security",
                "line": None,
                "message": str(exc),
            })
            continue
        norm_fps[norm] = dict(meta) if isinstance(meta, dict) else {}

    current_paths = sorted(norm_fps.keys())
    module_index = build_module_index(current_paths)

    can_incremental = (
        isinstance(previous_symbol_map, dict)
        and previous_symbol_map.get("schema_version") == common.SCHEMA_VERSION
        and isinstance(previous_symbol_map.get("files"), dict)
        and (changed_paths is not None or deleted_paths is not None)
    )

    files: dict[str, dict[str, Any]] = {}
    files_parsed = 0
    files_reused = 0
    files_deleted = 0
    bytes_read = 0

    if can_incremental:
        analysis_mode = "incremental"
        prev_files: dict[str, Any] = previous_symbol_map["files"]  # type: ignore[index]
        prev_paths = sorted(prev_files.keys())
        prev_module_index = build_module_index(prev_paths)

        changed_set: set[str] = set()
        for p in changed_paths or []:
            try:
                changed_set.add(common.normalize_rel_path(p))
            except common.FlowMapError:
                continue

        deleted_set: set[str] = set()
        for p in deleted_paths or []:
            try:
                deleted_set.add(common.normalize_rel_path(p))
            except common.FlowMapError:
                continue

        current_set = set(current_paths)
        prev_set = set(prev_paths)
        added_paths = current_set - prev_set
        implicitly_deleted = prev_set - current_set
        dropped_paths = (deleted_set & prev_set) | implicitly_deleted
        files_deleted = len(dropped_paths)

        structural_py_paths = {p for p in (added_paths | dropped_paths) if _is_python_path(p)}
        reparse_set = (changed_set & current_set) | added_paths

        if structural_py_paths:
            affected_mods, affected_leaves, affected_tops = _affected_modules_for_paths(
                structural_py_paths,
                module_index,
                prev_module_index,
            )
            for rel_path in current_paths:
                if rel_path in reparse_set or rel_path not in prev_files:
                    continue
                if _imports_could_be_affected(
                    prev_files[rel_path],
                    structural_py_paths=structural_py_paths,
                    affected_mods=affected_mods,
                    affected_leaves=affected_leaves,
                    affected_tops=affected_tops,
                ):
                    reparse_set.add(rel_path)

        prev_errors_by_path: dict[str, list[dict[str, Any]]] = {}
        for err in previous_symbol_map.get("parse_errors", []):  # type: ignore[union-attr]
            if isinstance(err, dict) and isinstance(err.get("path"), str):
                prev_errors_by_path.setdefault(err["path"], []).append(copy.deepcopy(err))
    else:
        analysis_mode = "full"
        reparse_set = set(current_paths)
        prev_files = {}
        prev_errors_by_path = {}

    for rel_path in current_paths:
        meta = norm_fps[rel_path]
        file_type = meta.get("file_type")
        language = str(meta.get("language") or common.classify_language(rel_path))

        if can_incremental and rel_path not in reparse_set and rel_path in prev_files:
            files[rel_path] = copy.deepcopy(prev_files[rel_path])
            parse_errors.extend(prev_errors_by_path.get(rel_path, []))
            files_reused += 1
            continue

        if file_type == "binary":
            files[rel_path] = _empty_file_entry(
                rel_path=rel_path,
                language=language,
                adapter=UNSUPPORTED.name,
                analysis_depth="unsupported",
                file_sha256=meta.get("sha256"),
                errors=["binary file skipped"],
            )
            continue
        if file_type == "oversized":
            msg = "oversized file skipped"
            files[rel_path] = _empty_file_entry(
                rel_path=rel_path,
                language=language,
                adapter=get_adapter(language, rel_path).name,
                analysis_depth="metadata-only",
                file_sha256=meta.get("sha256"),
                errors=[msg],
            )
            parse_errors.append({"path": rel_path, "kind": "limit", "line": None, "message": msg})
            continue
        if file_type == "unreadable":
            msg = "unreadable file skipped"
            files[rel_path] = _empty_file_entry(
                rel_path=rel_path,
                language=language,
                adapter=get_adapter(language, rel_path).name,
                analysis_depth="metadata-only",
                file_sha256=meta.get("sha256"),
                errors=[msg],
            )
            parse_errors.append({"path": rel_path, "kind": "io", "line": None, "message": msg})
            continue

        entry, n_bytes, entry_errors = _analyze_file_with_stats(
            root,
            rel_path,
            module_index=module_index,
            limits=limits,
        )
        files[rel_path] = entry
        parse_errors.extend(entry_errors)
        bytes_read += n_bytes
        files_parsed += 1

    sorted_files = dict(sorted(files.items()))
    sorted_errors = sorted(
        parse_errors,
        key=lambda e: (
            str(e.get("path", "")),
            str(e.get("kind", "")),
            int(e["line"]) if isinstance(e.get("line"), int) else 0,
            str(e.get("message", "")),
        ),
    )

    symbols_extracted = sum(len(entry.get("symbols", [])) for entry in sorted_files.values())
    imports_extracted = sum(len(entry.get("imports", [])) for entry in sorted_files.values())
    python_files = sum(1 for entry in sorted_files.values() if entry.get("analysis_depth") == "python-ast")
    lexical_files = sum(1 for entry in sorted_files.values() if entry.get("analysis_depth") == "lightweight-lexical")
    unsupported_files = sum(1 for entry in sorted_files.values() if entry.get("analysis_depth") == "unsupported")

    return {
        "schema_version": common.SCHEMA_VERSION,
        "generator_version": common.GENERATOR_VERSION,
        "source_snapshot_id": source_snapshot_id,
        "analysis_mode": analysis_mode,
        "files": sorted_files,
        "parse_errors": sorted_errors,
        "stats": {
            "bytes_read": bytes_read,
            "files_deleted": files_deleted,
            "files_parsed": files_parsed,
            "files_reused": files_reused,
            "files_total": len(sorted_files),
            "imports_extracted": imports_extracted,
            "lexical_files": lexical_files,
            "parse_errors": len(sorted_errors),
            "python_files": python_files,
            "symbols_extracted": symbols_extracted,
            "unsupported_files": unsupported_files,
        },
        "limitations": list(_HONEST_LIMITATIONS),
    }


def _scan_repo_fingerprints(root: Path, limits: FlowMapLimits = DEFAULT_LIMITS) -> dict[str, dict[str, Any]]:
    root_resolved = root.resolve()
    fps: dict[str, dict[str, Any]] = {}
    for dirpath, dirnames, filenames in os.walk(root_resolved):
        dirnames[:] = sorted(d for d in dirnames if d not in common.DEFAULT_EXCLUDE_DIRS)
        for fname in sorted(filenames):
            full = Path(dirpath) / fname
            rel = full.relative_to(root_resolved).as_posix()
            if common.is_generated_path(rel):
                continue
            if full.suffix.lower() in common.DEFAULT_EXCLUDE_SUFFIXES:
                continue
            try:
                st = full.lstat()
            except OSError:
                continue
            fps[rel] = {
                "path": rel,
                "size": st.st_size,
                "sha256": None,
                "file_type": "symlink" if full.is_symlink() else "text",
                "language": common.classify_language(rel),
                "mtime_ns": st.st_mtime_ns,
            }
            if len(fps) >= limits.max_files:
                return dict(sorted(fps.items()))
    return dict(sorted(fps.items()))


def _format_text_summary(symbol_map: dict[str, Any]) -> str:
    stats = symbol_map["stats"]
    lines = [
        f"mode: {symbol_map['analysis_mode']}",
        f"files: {stats['files_total']} (parsed={stats['files_parsed']}, reused={stats['files_reused']}, deleted={stats['files_deleted']})",
        f"symbols: {stats['symbols_extracted']}, imports: {stats['imports_extracted']}, parse_errors: {stats['parse_errors']}",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FlowMap static symbol and import mapper")
    parser.add_argument("--root", default=".", help="Repository root directory")
    parser.add_argument("--file", dest="rel_file", default=None, help="Single repo-relative file to analyze")
    parser.add_argument("--format", dest="fmt", choices=("json", "text"), default="json", help="Output format")
    args = parser.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        sys.stderr.write(f"error: root directory not found: {args.root}\n")
        return 2

    if args.rel_file is not None:
        fps = _scan_repo_fingerprints(root)
        module_index = build_module_index(list(fps.keys()))
        entry = analyze_file(root, args.rel_file, module_index=module_index)
        if args.fmt == "json":
            sys.stdout.write(common.dumps_deterministic(entry))
        else:
            sys.stdout.write(
                f"{entry['path']} [{entry['adapter']}/{entry['analysis_depth']}]: "
                f"{len(entry['symbols'])} symbols, {len(entry['imports'])} imports, "
                f"{len(entry['errors'])} errors\n"
            )
        return 0 if not entry["errors"] else 1

    fps = _scan_repo_fingerprints(root)
    result = map_symbols(root, fps)
    if args.fmt == "json":
        sys.stdout.write(common.dumps_deterministic(result))
    else:
        sys.stdout.write(_format_text_summary(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
