# Contributing

Start with [.agentix/INDEX.md](.agentix/INDEX.md), the current handoff, and the [core workflow](skills/diminn-workflow/SKILL.md). Follow Define → Design → Breakdown → Build MVP → Implement → Test → Refactor → Validate → Review → Commit → Document, with documentation synchronized before a final commit.

Keep changes small and evidence-based. Use Markdown, Mermaid, JSON and Python standard-library automation unless a future requirement justifies more. Do not add placeholder implementations, credentials, or unverified claims of completed features.

At session start and feature boundaries, apply the [lifecycle checkpoints](docs/architecture/lifecycle.md). Update affected maps, decisions, state, handoff, README, changelog and AI usage records when their facts change. Read relevant sources to resolve any inconsistency with a map.

Before a proposed commit, run the commands in the [validation guide](docs/guides/validation.md), inspect the Git status and diff, and review untracked files separately. Record actual results and any skipped checks. Use atomic Conventional Commits. The imported workflow requires explicit user approval to commit or push; a suggested commit message is not approval.

The imported workflow is a preserved upstream copy. Record its provenance and review any future replacement deliberately; never modify a global installation as part of repository work.

Knowledge additions need the structured metadata contract, exact applicable version labels, primary sources and accurate verification status. Follow the [reference contract](skills/agentix-knowledge/references/README.md), obtain approval before promoting future learned material to verified, and regenerate catalog/index/coverage using `index.py`. Never duplicate generated metadata manually. Run both knowledge and integration tests before final review.
