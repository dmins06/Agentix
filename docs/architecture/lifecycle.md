# Skill integration lifecycle

The [core workflow](../../skills/diminn-workflow/SKILL.md) remains the orchestrator. This contract adds explicit coordination checkpoints without changing its imported content. The agent performs each checkpoint; no independent background execution is assumed.

| Checkpoint | Core workflow | Knowledge | FlowMap |
| --- | --- | --- | --- |
| Session start / Define | Establish task and constraints | Retrieve only task-relevant references after file selection | Read index, context, state and handoff; inspect Git freshness; select feature flow and files |
| Design / Breakdown | Decide minimal design and tasks | Check relevant versions and evidence | Record architectural decisions and affected modules |
| Build MVP / Implement | Build the authorized scope | Consult focused references as needed | Track changed paths and relationships |
| Feature checkpoint / Test / Refactor | Run minimum sufficient tests | Correct references if new evidence warrants it | Update affected diagrams and mappings from source changes |
| Validate / Review / Before commit | Review source and Git diff, synchronize docs, prepare Conventional Commit | Ensure added references have provenance | Validate paths and diagrams; update state and handoff |
| Next session | Resume from recorded state | Load only needed topics | Recover via index, relevant flow and handoff before broad source exploration |

## Manual freshness procedure

1. Inspect `git status --short --branch`, `git diff --name-status`, `git diff --cached --name-status` and `git ls-files --others --exclude-standard`. Untracked files matter: ordinary Git diffs omit them.
2. Read `.agentix/STATE.json`. If `git_baseline` is a commit hash, verify that it exists and inspect `git diff --name-status <git_baseline> HEAD` for committed changes since that baseline, then include staged, unstaged and untracked changes from step 1. Baselines are reviewed source commits, not a claim that all later commits are mapped.
3. If `HEAD` does not exist, the baseline is null, or the baseline cannot be resolved, freshness is **unverified**. Inspect relevant files manually. Do not fabricate a revision or call the map automatically fresh.
4. Compare the union of affected paths with the file map and relevant flows. Include renames, removals and new files. Update only affected relationships, documenting what was reviewed.
5. Record the review date, scope and remaining uncertainty in state and handoff. A manual review of the current working tree does not establish automatic freshness. Before the first commit, keep the baseline null; a later session can record a reviewed existing commit.

The [map contract](../../skills/agentix-flowmap/references/map-contract.md) defines the metadata. Automation for this procedure is planned, not delivered.
