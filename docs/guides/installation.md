# Installation

Installation remains manual. Start from a local checkout of this repository. Validation and knowledge tools need Python 3.10+; session freshness review uses Git. No Python packages or environment variables are required. Copy the entire knowledge skill, including its generated catalog, schema and scripts.

The existing installation inspected for this task used `~/.gemini/config/skills/`. This is an observed local location, not a verified discovery convention for every Antigravity version. Confirm the active skill directory in your own environment before copying anything. Live platform discovery has not been validated here.

1. Inspect the installed `diminn-workflow` and preserve any local version and supporting resources. Compare it with [the imported copy](../../skills/diminn-workflow/SKILL.md); do not overwrite an existing installation automatically.
2. Copy each desired skill folder from `skills/` to the confirmed skill directory only if its destination does not already exist. For an existing destination, inspect the difference and perform a deliberate update instead of merging blindly.
3. Confirm that Antigravity can discover the skill names in their YAML frontmatter. If discovery is unavailable, explicitly read the relevant `SKILL.md` as project guidance and record the integration limitation.
4. For a new target project without `.agentix/`, copy the contents of [the templates directory](../../skills/agentix-flowmap/templates/) into a new `.agentix/` directory. Inspect the project, then fill context, file paths, state, architecture, decisions and handoff. Do not overwrite an existing project map. Agentix's own `.agentix/` is already initialized and must not be replaced with templates.
5. Follow the [usage guide](usage.md), linking or explicitly loading the [lifecycle contract](../architecture/lifecycle.md) for the orchestrator. Installing three folders alone does not establish automatic coordination.

The scaffold provides no installer, daemon, or background registration. No license file is included; licensing remains a project-owner decision.
