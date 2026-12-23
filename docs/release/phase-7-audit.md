# Phase 7 independent release audit

Date: 2026-12-23. Auditor: Codex A06, separate from packaging implementation.
Native Antigravity execution was unavailable; this is not an Antigravity audit.
Status: **preparation in progress; publication is not approved**.

## Verified baseline

- Read the three repository skills, project state, Phase 6 reports and Phase 7
  handoff. Phase 6.4 remains incomplete: 24/24 paired and 6/50 held-out scored.
- Independently counted 187 verified references and 405 attributed source records.
- Verified all seven retained Phase 6 CPU/CUDA regression log SHA-256 digests.
  Historical evidence supports 583 CPU passes and 149 CUDA-mode passes with
  41 skips. These are historical results, not new Phase 7 regression execution.
- Workflow SHA-256 is
  `f7331279c307cf865fd09336281c46a40cb381607e0bb62eac2c1aae5d324105`.
- Source versions at recovery: Knowledge 1.1.0, Integration 0.5.0, Recovery 0.5.0.
  FlowMap's actual generator constant is 0.3.0; historical state says 0.3.1.
  Publication must disclose this discrepancy rather than silently repeat 0.3.1.
- Lead reports a verified private pre-change archive with 9,743 files and 80
  conversations; SHA-256
  `016c8ad8349a8d8b452d622a7b7ed81c6787c68bc6b7baa29a29c1f2bc2ebfa7`.
  The private archive is not a public release asset.

## Privacy and repository publication gates

Sanitized scan examined tracked working-tree text and 939 local reachable Git
blob objects. It checked recognizable provider key/private-key patterns and
machine-specific home paths; it is not exhaustive secret detection. Credential
shapes found in four test/evaluation script paths were explicit synthetic
fixtures. No actual credential was confirmed by this bounded scan. Private
transcript contents were not printed or included in the audit.

Machine paths and project memory already occur in tracked `.agentix/STATE.json`
and historical evaluation/documentation files. Local reachable history also
contains raw research result paths. Local refs are not evidence that those
records were pushed.

Read-only GitHub REST checks on the audit date confirmed a public repository,
issues enabled, and private vulnerability reporting disabled. The public `main`
tree contains `.agentix/` memory/map files; its untruncated tree contains zero
raw research-result paths and zero evaluation paths named as hidden tests.
Sources: [repository metadata](https://api.github.com/repos/dmins06/Agentix),
[public tree](https://api.github.com/repos/dmins06/Agentix/git/trees/main?recursive=1),
[reporting status](https://api.github.com/repos/dmins06/Agentix/private-vulnerability-reporting).

**High, publication gate:** `.gitignore` does not remove existing tracked files,
history or GitHub-generated tag source archives. Product archives must use an
explicit allowlist excluding `.agentix/`, `evaluation/`, private transcripts,
hidden answers, development caches and private research documents. Before any
public tag or push, the owner must approve a sanitized publication strategy and
review historical exposure. No history rewrite, deletion or visibility change
is authorized by this audit. Existing local evidence must remain preserved.

**High, reporting gate:** a private reporting channel is not enabled. SECURITY
must state this accurately. Do not direct users to publish exploit details or
secrets in an issue. The owner must establish a confidential channel before
claiming supported private vulnerability reporting.

## Licensing and claims

See [third-party provenance audit](third-party-audit.md). Originality/attribution
confirmation is outstanding. The official license must be reproduced without
changes to its terms; original and third-party rights must remain distinct.

Benchmark wording must retain the four-task exploratory scope, 24 paired
successes, 22.84% observed token reduction versus baseline, Holm-adjusted
p=0.375, and incomplete held-out evaluation including failed outcomes. No
statistical significance, general correctness improvement or cost-saving claim
is established.

## Execution boundaries and remaining review

Only this Linux environment is available for actual OS tests. Windows/macOS CI
configuration and path mocks do not establish execution on those systems.
Agent directory adapters do not establish native live agent activation.

Independent installer, upgrade, restore, uninstall, installed-runtime and final
archive checks remain pending while implementation is in progress. Brand asset
review and final source/documentation consistency review also remain pending.
Release preparation may continue; unresolved mandatory gates prohibit declaring
stable release readiness or publishing automatically.
