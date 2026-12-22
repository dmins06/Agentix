# Agentix project context

Agentix (P07), owned by Diminn, integrates a preserved development workflow, local knowledge retrieval, automated FlowMap project maps, workflow coordination, and cross-session context recovery. Repository: `https://github.com/dmins06/Agentix`.

**Phase 5 (Context Recovery Engine) is complete.** Added `integration/recovery/` (`version 0.5.0`, 10 pure-stdlib modules): contracts, hardened security/atomic I/O, structured session memory, `fcntl.flock`-guarded chained checkpoint store, deterministic zero-LLM compaction (12 mandatory fields), snapshot-aware selective invalidation (5 memory states / 7 test freshness states), 11-category conflict detector, portable cross-agent handoffs, and a 15-step strictly read-only recovery orchestrator. Extended `python3 -m integration.cli` with `memory`, `recovery`, and `handoff` subcommands (read-only/dry-run default).

Independent QA (`A06`) audit findings #1–#14 (3 high, 5 medium, 6 low) were resolved and verified. Benchmarks A–H completed (`4,442 -> 941 B` compaction, `7/7` safe interruptions, selective invalidation `true`, conflict recall `1.0`, native subagent handoff `1,485 B` accurate with `fresh_authorization_granted: false`).

All **187 verified knowledge entries**, Phase 3 FlowMap Engine, Phase 4 integration contracts, and both copies of `diminn-workflow` v1.2 (`f7331279...`) remain unchanged byte for byte. Git HEAD is `ab8bdaa`; Phase 3–5 changes remain uncommitted. Next milestone: **Phase 6 — Controlled end-to-end agent evaluation (Configs A–E)**.
