# Usage

## Start or resume a session

Activate the core workflow, then read the target project's `.agentix/INDEX.md`. In this repository, start [here](../../.agentix/INDEX.md). Recover context, state and the handoff; check Git freshness using the [manual procedure](../architecture/lifecycle.md). Choose the relevant feature flow and file-map entries before opening source files.

For example, to add a knowledge reference, inspect the knowledge index and contribution contract, then only the chosen domain. To change map metadata, read the FlowMap map contract, affected template, validator and validator tests. Do not load all domains or all project files.

## Retrieve knowledge

Read [the knowledge index](../../skills/agentix-knowledge/INDEX.md), match the task to a domain, and use the [search CLI](knowledge-search.md) for metadata, summaries or selected sections. Six verified seeds cover representative domains; the [coverage tracker](../../skills/agentix-knowledge/COVERAGE.md) records the much larger unpopulated taxonomy. Establish versions from the target project's manifests or tooling; consult official documentation when local knowledge is absent or stale. Follow the knowledge skill's provenance and promotion rules when adding a reusable note.

## Maintain the map

At a feature checkpoint, compare changed paths with relevant map entries and diagrams. Read sources to resolve discrepancies. Update only affected relationships, record decisions and distinguish implemented work from planned work. At pre-commit review, validate paths, synchronize documentation and update state and handoff. See the [session flow](../../.agentix/flows/session-lifecycle.mmd).

## End the session

Run [validation](validation.md), review changes and record actual outcomes and limitations. Leave a handoff with the next concrete implementation slice and files to read. Prepare an atomic Conventional Commit; commit or push only when explicitly approved. The initial suggested commit is `chore: initialize Agentix framework architecture`.
