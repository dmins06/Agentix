# Usage

## Simple task

Use only the workflow and local project context for a small fix:

```sh
python3 agentix.py flowmap status --root .
python3 agentix.py flowmap context --root . --task "Fix the reported validation bug" --budget 4096
```

Live example status: repository command smoke-tested only; no external coding-agent session is part of this example.

## Knowledge-intensive task

Search for retry-safe ETL guidance before implementation:

```sh
python3 agentix.py knowledge "retry-safe idempotent ETL checkpoint" --metadata-only
python3 agentix.py knowledge "retry-safe idempotent ETL checkpoint" --section implementation --budget 4096
```

The returned source metadata and applicable version labels must be reviewed. Simulated example: use synthetic service and CSV data, not private production records.

## Multi-file task

Inspect dependencies before changing a public interface:

```sh
python3 agentix.py flowmap dependencies --root . --file integration/adapter.py
python3 agentix.py flowmap impact --root . --target integration/adapter.py --compact
```

Assign separate file ownership for parallel changes and exchange concise handoff summaries rather than full session transcripts.

## Context recovery

Create an explicit checkpoint through the integration CLI only with project approval. Then inspect status and use recovery in read-only/dry-run mode before applying changes.

```sh
python3 agentix.py integration status --root .
python3 agentix.py integration recovery --root . --dry-run
```

This example is not a claim that any live checkpoint exists in a new checkout.

## Cross-platform handoff

A portable handoff must use relative project scope and portable path representations. Validate before sharing:

```sh
python3 agentix.py integration handoff --root . --dry-run
```

Do not include credentials or private memory. Shared handoffs should contain task intent, approval state, file references and verified evidence only.
