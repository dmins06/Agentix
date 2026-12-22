# FlowMap Automation Engine Architecture

Design overview for the Phase 3 local-first mapping, impact, sync, drift, and context-recovery engine in `skills/agentix-flowmap/`.

```mermaid
flowchart TD
    G[Git CLI NUL-Delimited and File Fingerprints]
    F[Freshness Checker Read-Only]
    S[Python AST and Lexical Symbol Mapper]
    D[Adjacency-List Dependency Graph]
    I[Change Impact Analyzer]
    Y[Incremental Sync Engine]
    R[Architecture Drift Detector]
    C[Context Selector and Handoff Builder]
    U[Unified CLI flowmap.py]
    G --> F
    G --> S
    S --> D
    D --> I
    S --> I
    D --> Y
    F --> Y
    D --> R
    F --> C
    D --> C
    U --> F
    U --> Y
    U --> R
    U --> C
```

## Module Layout

- `flowmap_common.py`: shared constants, resource limits, `safe_rel_path`, secret detection/redaction, strict JSON, `atomic_write_text` restricted to `.agentix/snapshots/` and `.agentix/generated/`.
- `file_fingerprint.py`, `change_detector.py`, `check_freshness.py`: SHA-256 source snapshot hashing (excluding generated paths), NUL-delimited Git porcelain/diff parsing with non-Git fallback, and read-only freshness classification.
- `symbol_mapper.py`: non-executing Python `ast` symbol/import extractor with incremental mode plus conservative lexical adapters for JS/TS, SQL, JSON/YAML/TOML, Markdown, and Mermaid.
- `dependency_graph.py`, `impact_analyzer.py`: pure-Python adjacency-list graph, bounded cycle detection, `validate_scaffold.py`-compliant Mermaid rendering, and evidence-backed change impact + advisory test selection.
- `state_manager.py`, `handoff_builder.py`, `context_selector.py`: evidence-gated recovery state, compact generated handoff Markdown, and 9-tier deterministic byte-budgeted context selection.
- `sync_flowmap.py`, `detect_drift.py`, `flowmap.py`: incremental-vs-full synchronization with recovery marker and concurrent-modification checks, human-preserving drift detection, and unified CLI.

## Schemas

- [snapshot.schema.json](../../skills/agentix-flowmap/schemas/snapshot.schema.json)
- [symbol-map.schema.json](../../skills/agentix-flowmap/schemas/symbol-map.schema.json)
- [dependency-graph.schema.json](../../skills/agentix-flowmap/schemas/dependency-graph.schema.json)
