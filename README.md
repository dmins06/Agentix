# Agentix

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="Agentix" src="assets/logo.svg" width="560">
  </picture>
</p>

<h3 align="center">Less Context. Smarter Agents.</h3>

<p align="center">
  Local-first, knowledge-augmented development for AI coding agents: adaptive workflows, source-grounded technical references, project mapping and structured context recovery.
</p>

## Status

**Release candidate: `v1.0.0-rc.1`.**

This repository is source-available under the PolyForm Noncommercial License 1.0.0. Phase 6.4 remains incomplete; publication and a stable release have not been approved.

## Quick navigation

- [Getting started](docs/getting-started.md)
- [Architecture](docs/architecture.md)
- [Usage](docs/usage.md)
- [Platform guides](docs/platforms/)
- [Benchmarks and limitations](docs/benchmark.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Contributing](CONTRIBUTING.md)
- [Security](SECURITY.md)

## Why Agentix?

Agentix keeps project work grounded and bounded: it retrieves only relevant local knowledge, maps Python and Git-aware project context, applies adaptive execution profiles, and preserves recoverable checkpoints. It does not require a cloud service, vector database, GPU or paid API.

## Core features

- **Preserved workflow:** diminn-workflow v1.2 defines lifecycle and approval gates.
- **Knowledge Engine:** 187 verified local reference entries with deterministic validation and retrieval.
- **FlowMap:** Python AST/lexical analysis, dependency graphs, change impact and snapshot synchronization.
- **Integration Engine:** FAST, STANDARD, DEEP and RECOVERY profiles with context-budget assembly.
- **Context Recovery:** local checkpoints, compaction, conflict detection and portable handoffs.
- **Cross-platform installer:** preview-first install, upgrade, backup, restore, status, validation and uninstall.

## Architecture

```mermaid
flowchart TD
W[diminn-workflow]
I[Integration Engine]
K[Knowledge Engine]
F[FlowMap Engine]
R[Context Recovery]
O[Selective context]
A[AI coding agent]
W --> I
I --> K
I --> F
I --> R
K --> O
F --> O
R --> O
O --> A
```

See [the detailed architecture](docs/architecture.md) for retrieval, adaptation and recovery flows.

## Supported platforms

| Agent | Project/user install paths | Verification status |
|---|---|---|
| Google Antigravity | Describes `.agents/skills` and `.gemini/config/skills` targets | Experimental adapter; live activation not tested |
| OpenAI Codex | Describes `.agents/skills` targets | Compatibility contract; live activation not tested |
| Claude Code | Describes `.claude/skills` targets | Compatibility contract; live activation not tested |
| Gemini CLI | Describes `.gemini/skills` targets | Compatibility contract; live activation not tested |

Actual native agent activation is unverified. The compatibility matrix is documented in [platform guides](docs/platforms/).

Operating-system execution: Linux is the only OS with current live validation. Windows and macOS are not yet claimed as executed compatibility.

## Quick start

Requirements:

- Python 3.10 or newer
- Git for repository-aware FlowMap operations

Preview a project-level installation:

```sh
python3 install.py --platform antigravity --scope project --action install
```

Add `--apply` only after reviewing the preview:

```sh
python3 install.py --platform antigravity --scope project --action install --apply
```

Check the bundled CLI:

```sh
python3 agentix.py --version
python3 agentix.py knowledge-validate
python3 agentix.py knowledge "retry-safe ETL" --metadata-only
python3 agentix.py flowmap status --root .
python3 agentix.py integration status --root .
```

Installer usage and platform-specific alternatives are in [Getting started](docs/getting-started.md).

## Usage examples

```sh
# Verify the knowledge catalog
python3 agentix.py knowledge-validate

# Search local references
python3 agentix.py knowledge "idempotent ETL retries" --metadata-only

# Inspect project freshness and context
python3 agentix.py flowmap status --root .
python3 agentix.py flowmap context --root . --task "Fix a regression" --budget 4096

# Inspect integration status
python3 agentix.py integration status --root .
```

See [Usage](docs/usage.md) for simple, knowledge-intensive, multi-file and recovery examples.

## Experimental benchmark

An exploratory paired benchmark of 24 trials across four development tasks reported that optimized Agentix used 22.84% fewer platform-reported tokens than the baseline and 29.06% fewer than the original full Agentix condition, with 24/24 paired successes. The Holm-adjusted p-value was 0.375.

This is not evidence of statistical significance, universal token savings, cost reduction or correctness improvement. Held-out evaluation remains incomplete at 6/50 scored trials. See [the benchmark report](docs/benchmark.md) and [the research limitations](docs/evaluation/agentix-research-report.md).

## Documentation

- [Getting started](docs/getting-started.md)
- [Architecture](docs/architecture.md)
- [Usage](docs/usage.md)
- [Benchmark](docs/benchmark.md)
- [Troubleshooting](docs/troubleshooting.md)
- Platform guides: [Antigravity](docs/platforms/antigravity.md), [Codex](docs/platforms/codex.md), [Claude Code](docs/platforms/claude-code.md), [Gemini CLI](docs/platforms/gemini-cli.md)

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) and preserve the workflow, evidence and existing user changes. Commits, tags and publication require explicit approval.

## Security

Report vulnerabilities through the repository's verified reporting channel before public disclosure. The private reporting gate is currently unresolved; see [SECURITY.md](SECURITY.md).

## License

Agentix is source-available software under [PolyForm Noncommercial License 1.0.0](LICENSE) (SPDX: `PolyForm-Noncommercial-1.0.0`). Commercial use requires separate permission from the copyright holder. This license is not described as OSI-approved open-source software.

Third-party and external-source attribution is tracked in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Copyright © 2026 Lê Hoàng Duy Minh (Diminn). Repository: [dmins06/Agentix](https://github.com/dmins06/Agentix).
