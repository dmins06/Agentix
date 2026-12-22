# Static Analysis Limitations

Documents what `symbol_mapper.py`, `dependency_graph.py`, `impact_analyzer.py`, and `detect_drift.py` can and cannot infer without executing repository code.

## 1. Analysis Depth by Language

| Format / Language | Adapter | `analysis_depth` | Capabilities |
| --- | --- | --- | --- |
| Python (`.py`, `.pyi`) | `PYTHON_AST` | `python-ast` | Modules, classes, bases, functions, async defs, methods, nested defs, decorators, signatures, constants, imports, relative imports, `__all__` |
| JavaScript / TypeScript | `JS_TS_LEXICAL` | `lightweight-lexical` | Conservative `import`/`require` discovery only (not full AST) |
| SQL | `SQL_LEXICAL` | `lightweight-lexical` | Conservative table reference extraction only |
| JSON / YAML / TOML | `CONFIG_LEXICAL` | `lightweight-lexical` | Top-level keys and value types only (values omitted; secret-like keys flagged) |
| Markdown | `MARKDOWN_LEXICAL` | `lightweight-lexical` | Headings and relative file links |
| Mermaid | `MERMAID_LEXICAL` | `lightweight-lexical` | Declared node IDs and edges |
| Other / Binary | `UNSUPPORTED` | `unsupported` | Metadata/fingerprint only |

## 2. Dynamic Python Blind Spots

Static `ast.parse` cannot resolve:

- Dynamic imports (`importlib.import_module`, `__import__`, variable module names).
- Reflection (`getattr`, `setattr`, `globals()`, metaclasses).
- Monkey patching and runtime decorator mutation.
- Dependency injection containers and plugin discovery registries.
- Code generated at build time or runtime.
- Conditional imports depending on environment variables, OS, or runtime flags.

Dynamic import call sites are flagged conservatively in `references` where recognized, never presented as confirmed dependency edges.

## 3. Impact & Drift Interpretation

- **Test selection is advisory:** `candidate_tests` ranks direct test imports (`confirmed`), reverse-transitive imports (`likely`), and naming matches (`possible`). Final quality gates must still run the full relevant regression suite.
- **Signature checks ≠ semantic compatibility:** Preserving a function signature does not prove unchanged runtime behavior.
- **Designed vs. observed architecture:** Human-authored `.agentix/ARCHITECTURE.mmd` and `.agentix/DECISIONS.md` capture intent and are never overwritten by static drift checks.
- **Deleted local module ambiguity:** If a local module is deleted while another file still imports its bare name, static repo-only analysis cannot distinguish a deleted local module from an uninstalled third-party package and labels it `external`.
