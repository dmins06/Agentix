
<div align="center">

# AGENTIX

### Less Context. Smarter Agents.

**Local-first AI Agent Engineering Framework**

Adaptive workflows · Knowledge retrieval · Project intelligence · Context recovery

![Version](https://img.shields.io/badge/Version-1.0.0--rc.1-24292f?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Architecture](https://img.shields.io/badge/Architecture-Local_First-821F2D?style=flat-square)
![Status](https://img.shields.io/badge/Status-Release_Candidate-orange?style=flat-square)

[Getting Started](#getting-started) ·
[Architecture](#system-architecture) ·
[Skills](#core-skills) ·
[Benchmarks](#benchmark-results) ·
[Documentation](#documentation)

</div>

---

## Overview

**Agentix** is a modular, local-first engineering framework designed to improve how AI coding agents understand, develop, maintain, and recover software projects.

Instead of loading entire codebases or repeatedly reconstructing project context, Agentix provides task-specific knowledge retrieval, structured development workflows, project intelligence, adaptive execution profiles, and persistent context recovery.

It acts as an engineering layer around AI coding agents rather than replacing the underlying language model.

### Design principles

- Local-first and privacy-conscious.
- Evidence-driven development.
- Selective context retrieval.
- Reproducible engineering workflows.
- Minimal dependencies and infrastructure.
- Human-controlled approval and execution.

Agentix does not require a dedicated database, GPU, cloud infrastructure, or paid API for its core functionality.

> Agentix is currently a release candidate. Stable release validation and native agent compatibility testing remain in progress.

---

## Key Features

| Feature | Description |
| :--- | :--- |
| Adaptive workflows | Structured development, debugging, testing, and review |
| Knowledge retrieval | Deterministic retrieval from 187 verified technical references |
| Project intelligence | Git-aware project mapping and source-code analysis |
| Dependency analysis | Symbol discovery, dependency mapping, and change-impact analysis |
| Context optimization | Selective assembly of task-relevant project context |
| Session recovery | Local checkpoints, compacted memory, and portable handoffs |
| Cross-agent portability | Installation adapters for multiple AI coding agents |
| Safe installation | Preview-first operations, conflict detection, backup, validation, and restoration |

---

## Core Skills

Agentix provides three complementary skills, coordinated by its integration and recovery engines.

### 1. diminn-workflow

**Structured Software Engineering**

Defines a consistent development lifecycle for AI-assisted engineering.

- Requirement clarification and acceptance criteria.
- Architecture and implementation planning.
- MVP-first development.
- Minimum sufficient testing.
- Evidence-based debugging.
- Refactoring and regression validation.
- Code review and Conventional Commits.
- Documentation synchronization.

Development principles:

`KISS` · `DRY` · `YAGNI` · `Never Assume`

### 2. agentix-knowledge

**Selective Technical Knowledge Retrieval**

A local knowledge engine that retrieves relevant technical references without loading the entire knowledge library.

- 187 verified knowledge entries.
- 405 associated source records.
- Deterministic ranked retrieval.
- Technology and version filtering.
- Source provenance and metadata validation.
- Section-level knowledge retrieval.
- Configurable context budgets.

The knowledge engine supports mathematical, statistical, data engineering, machine learning, deep learning, and software engineering references.

### 3. agentix-flowmap

**Project Intelligence & Context Mapping**

A Git-aware project analysis engine that maintains structured representations of software projects.

- Python AST analysis and lightweight lexical analysis.
- Symbol and dependency discovery.
- Repository freshness detection.
- Change-impact analysis.
- Architecture drift detection.
- Incremental snapshot synchronization.
- Project maps and handoff documentation.

Static analysis is advisory and does not fully capture dynamic imports, reflection, or runtime behavior.

---

## System Architecture

```mermaid
flowchart TD
    A[AI Coding Agent] --> B[Integration Engine]

    B --> C[Diminn Workflow]
    B --> D[Knowledge Engine]
    B --> E[FlowMap Engine]
    B --> F[Context Recovery Engine]

    C --> G[Development Plan]
    D --> H[Relevant Technical Knowledge]
    E --> I[Project Context and Dependencies]
    F --> J[Checkpoints and Session State]

    G --> K[Budgeted Context Assembly]
    H --> K
    I --> K
    J --> K

    K --> A
```

### Architecture components

| Component | Responsibility |
| :--- | :--- |
| Workflow Engine | Development lifecycle and approval gates |
| Knowledge Engine | Local reference retrieval and validation |
| FlowMap Engine | Project mapping and impact analysis |
| Integration Engine | Adaptive profiles and context coordination |
| Recovery Engine | Checkpoints, compaction, conflict detection, and handoffs |
| Installer | Skill deployment, upgrades, backups, and restoration |

---

## Execution Workflow

```mermaid
flowchart TD
    A[User Task] --> B[Inspect Project State]
    B --> C[Select Execution Profile]
    C --> D[Retrieve Relevant Knowledge]
    D --> E[Assemble Bounded Context]
    E --> F[Plan Implementation]
    F --> G[Execute Approved Changes]
    G --> H[Test and Validate]
    H --> I[Review Evidence]
    I --> J[Update Project Context]
    J --> K[Checkpoint or Handoff]
```

### Adaptive execution profiles

| Profile | Purpose |
| :--- | :--- |
| FAST | Small, narrowly scoped tasks |
| STANDARD | Typical implementation and debugging tasks |
| DEEP | Complex tasks requiring broader project analysis |
| RECOVERY | Interrupted sessions requiring context reconstruction |

The integration engine selects an execution profile and assembles a bounded context appropriate to the task.

### Development lifecycle

```mermaid
flowchart TD
    A[Define] --> B[Design]
    B --> C[Breakdown]
    C --> D[Build MVP]
    D --> E[Implement]
    E --> F[Test]
    F --> G[Refactor]
    G --> H[Validate]
    H --> I[Review]
    I --> J[Commit]
    J --> K[Document]
```

Relevant documentation is also synchronized before the final commit. Commit and push operations require explicit user approval.

---

## Technology Stack

<div align="center">

<img src="https://skillicons.dev/icons?i=python,git,github,linux,pytorch,md&theme=dark" alt="Agentix technology stack"/>

</div>

| Layer | Technologies |
| :--- | :--- |
| Core language | Python 3.10+ |
| Project analysis | Python AST, lexical analysis, Git CLI |
| Knowledge retrieval | Deterministic ranked retrieval, taxonomy metadata |
| Data serialization | JSON, Markdown |
| Integrity validation | SHA-256, schema validation |
| Context management | Adaptive profiles, context budgets, session checkpoints |
| Testing | Python unittest, automated validation |
| Optional numerical libraries | NumPy, SciPy, Scikit-learn, PyTorch |
| Architecture documentation | Mermaid, Markdown |
| Version control | Git and GitHub |

Optional numerical and ML dependencies are not necessary for core installation or knowledge retrieval.

---

## Supported Platforms

| Platform | Installer Adapter | Verification |
| :--- | :---: | :--- |
| Google Antigravity | Available | Native activation pending |
| OpenAI Codex | Available | Native activation pending |
| Claude Code | Available | Native activation pending |
| Gemini CLI | Available | Native activation pending |

Agentix currently has live operating-system validation on Linux.

Windows and macOS compatibility, along with native activation in each AI agent, require additional verification.

See the [platform documentation](docs/platforms/) for installation paths and compatibility details.

---

## Getting Started

### Prerequisites

- Python 3.10 or later.
- Git.
- An existing software project.
- A supported AI coding agent for native skill integration.

### 1. Clone the Repository

```bash
git clone https://github.com/dmins06/Agentix.git
cd Agentix
```

### 2. Verify the Installation Source

```bash
python3 agentix.py --version
python3 agentix.py knowledge-validate
```

### 3. Preview Project-Level Installation

For Google Antigravity:

```bash
python3 install.py \
  --platform antigravity \
  --scope project \
  --project /path/to/your/project \
  --action install
```

The installer previews affected files and reports potential conflicts before applying any changes.

### 4. Apply Installation

After reviewing the preview:

```bash
python3 install.py \
  --platform antigravity \
  --scope project \
  --project /path/to/your/project \
  --action install \
  --apply
```

### 5. Install for Other AI Agents

Replace the platform argument with the desired adapter:

```bash
--platform codex
--platform claude-code
--platform gemini-cli
```

### 6. User-Level Installation

To install skills at user scope rather than inside a single project, preview the operation first:

```bash
python3 install.py \
  --platform antigravity \
  --scope user \
  --action install
```

Add `--apply` after reviewing the proposed changes.

### 7. Install Individual Skills

```bash
python3 install.py \
  --platform antigravity \
  --scope project \
  --project /path/to/your/project \
  --skills agentix-knowledge \
  --apply
```

Available skills:

- `diminn-workflow`
- `agentix-knowledge`
- `agentix-flowmap`

---

## Usage Examples

Run the following commands from the Agentix repository, replacing the project path as needed.

### Search technical knowledge

```bash
python3 agentix.py knowledge \
  "retry-safe idempotent ETL" \
  --metadata-only
```

### Retrieve a relevant implementation section

```bash
python3 agentix.py knowledge \
  "retry-safe idempotent ETL" \
  --section implementation \
  --budget 4096
```

### Inspect project status

```bash
python3 agentix.py flowmap status \
  --root /path/to/your/project
```

### Retrieve task-specific project context

```bash
python3 agentix.py flowmap context \
  --root /path/to/your/project \
  --task "Fix a database validation regression" \
  --budget 4096
```

### Inspect integration status

```bash
python3 agentix.py integration status \
  --root /path/to/your/project
```

### Preview session recovery

```bash
python3 agentix.py integration recovery \
  --root /path/to/your/project \
  --dry-run
```

---

## Installation Management

| Action | Description |
| :--- | :--- |
| `install` | Deploy selected skills and runtime |
| `status` | Inspect installed components |
| `validate` | Verify installed file integrity |
| `upgrade` | Upgrade an existing installation |
| `backup` | Create an installation backup |
| `restore` | Restore from a backup identifier |
| `uninstall` | Remove installer-owned files |

For example:

```bash
python3 install.py \
  --scope project \
  --project /path/to/your/project \
  --action validate
```

See the [installation guide](docs/getting-started.md) for backup, restoration, and uninstall commands.

---

## Benchmark Results

An exploratory paired benchmark evaluated Agentix across four software development tasks and 24 scored trials.

### Context efficiency

| Configuration | Mean Reported Tokens |
| :--- | ---: |
| Baseline (A) | 201,592.6 |
| Original Agentix (E) | 219,263.4 |
| Optimized Agentix (E2) | 155,554.9 |

### Observed results

| Metric | Result |
| :--- | ---: |
| Token reduction vs. baseline | 22.84% |
| Token reduction vs. original Agentix | 29.06% |
| Successful paired trials | 24/24 |
| Transcript event-span reduction | 18.36% |
| Holm-adjusted p-value | 0.375 |

These results are exploratory. They do not establish statistical significance, universal token savings, monetary cost reduction, or improved correctness.

Held-out evaluation remains incomplete at 6/50 scored trials.

Full methodology and evidence are available in the [benchmark documentation](docs/benchmark.md).

---

## Repository Structure

```text
Agentix/
├── agentix.py
├── install.py
├── VERSION
├── skills/
│   ├── diminn-workflow/
│   ├── agentix-knowledge/
│   └── agentix-flowmap/
├── integration/
├── scripts/
├── tests/
├── docs/
├── assets/
├── CONTRIBUTING.md
├── SECURITY.md
├── THIRD_PARTY_NOTICES.md
├── LICENSE
└── README.md
```

---

## Testing & Validation

Run the core repository validation checks:

```bash
python3 scripts/validate_scaffold.py
python3 agentix.py knowledge-validate
python3 -m unittest discover -s tests/knowledge -v
python3 -m unittest discover -s tests/integration -v

git diff --check
```

Additional validation procedures are documented in the [validation guide](docs/guides/validation.md).

---

## Security & Privacy

- Core operations execute locally.
- Knowledge retrieval does not require a cloud service.
- Installer changes are preview-first and manifest-tracked.
- Existing unrelated skill files are preserved.
- Credentials and private session memory must not be published.
- Static analysis does not execute analyzed project code.

Please review the [Security Policy](SECURITY.md) before reporting vulnerabilities or publishing local session data.

---

## Documentation

| Document | Description |
| :--- | :--- |
| [Getting Started](docs/getting-started.md) | Installation and management |
| [Architecture](docs/architecture.md) | Components and internal architecture |
| [Usage Guide](docs/usage.md) | Practical engineering examples |
| [Benchmark](docs/benchmark.md) | Evaluation methodology and results |
| [Platform Guides](docs/platforms/) | Agent-specific configuration |
| [Troubleshooting](docs/troubleshooting.md) | Common issues and solutions |
| [Contributing](CONTRIBUTING.md) | Contribution and development guidelines |
| [Security](SECURITY.md) | Security and privacy boundaries |

---

## Roadmap

- [ ] Complete held-out benchmark evaluation.
- [ ] Validate native activation across supported AI agents.
- [ ] Expand Windows and macOS validation.
- [ ] Expand verified technical knowledge coverage.
- [ ] Complete licensing and third-party source review.
- [ ] Prepare the stable v1.0.0 release.

---

## Contributing

Contributions should follow the existing engineering workflow, preserve source provenance, include appropriate tests, and avoid introducing unnecessary dependencies.

See [CONTRIBUTING.md](CONTRIBUTING.md) for details.

---

## License

Agentix is licensed under the [MIT License](LICENSE).

Copyright © 2026 Le Hoang Duy Minh (Diminn).

Third-party materials and dependencies retain their respective licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution information.

---

<div align="center">

### Built by Le Hoang Duy Minh

Data Engineering · Artificial Intelligence · Agent Engineering

[![GitHub](https://img.shields.io/badge/GitHub-dmins06-181717?style=flat-square&logo=github)](https://github.com/dmins06)
[![Portfolio](https://img.shields.io/badge/Portfolio-DIMINN.-821F2D?style=flat-square&logo=vercel)](https://my-portfolio-six-blond-38.vercel.app/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat-square&logo=linkedin)](https://www.linkedin.com/in/dmins06/)

**Less Context. Smarter Agents.**

</div>
