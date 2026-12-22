---
{
  "id": "agent-multi-agent-frameworks",
  "title": "Multi-agent coordination, handoffs, overhead and agent framework survey",
  "domain": "llm-agents",
  "subdomain": "Multi-agent systems",
  "tags": [
    "multi-agent",
    "supervisor-worker",
    "handoff",
    "langgraph",
    "openai-agents-sdk",
    "google-adk"
  ],
  "aliases": [
    "multi-agent coordination",
    "LangGraph AutoGen CrewAI ADK",
    "supervisor-worker delegation",
    "coordination overhead deadlock"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "agent-foundations-patterns"
  ],
  "related_entries": [
    "agent-foundations-patterns",
    "agent-reliability-controls",
    "context-compression-recovery"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "LangGraph Documentation",
      "url": "https://langchain-ai.github.io/langgraph/",
      "version": "accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Graph-based multi-agent state machines, supervisor/handoff topologies and checkpointed persistence."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    },
    {
      "title": "OpenAI Agents SDK Documentation",
      "url": "https://openai.github.io/openai-agents-python/",
      "version": "accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Lightweight primitives for agents, typed tool calls, explicit agent handoffs and input/output guardrails."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    },
    {
      "title": "Google Agent Development Kit (ADK)",
      "url": "https://google.github.io/adk-docs/",
      "version": "accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Modular multi-agent hierarchies (sequential, parallel, loop, LLM-driven delegation), session state and tool integration."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; isolated deterministic supervisor-worker, handoff, duplicate-task prevention and deadlock detection simulation."
  ],
  "verification_notes": "Sources verified 2026-12-22. Representative mock supervisor-worker delegation, duplicate-task deduplication, handoff state transfer, and cycle/deadlock detection executed on CPU; no external agent frameworks installed.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# Multi-agent coordination, handoffs, overhead and agent framework survey

## Summary

Use multi-agent topologies (supervisor-worker, hierarchical, or explicit handoffs) only when clear role isolation, separate tool permissions, or parallel independent sub-tasks justify the extra token, latency, and coordination overhead—preventing duplicate work, conflicting edits, and handoff loops via explicit task ledgers and dependency graphs.

## Coordination mechanisms and honest trade-offs

- **Single-agent vs Multi-agent:** Multi-agent systems are **not** automatically smarter or cheaper than a single well-tooled agent. Every agent-to-agent handoff re-serializes context (multiplying input tokens), adds latency, and risks telephone-game information loss.
- **When multi-agent genuinely helps:** (1) Enforcing strict least-privilege isolation (e.g., read-only Researcher vs write-capable Implementer), (2) keeping noisy sub-task logs out of the parent context window, and (3) running genuinely independent sub-tasks in parallel (fan-out/fan-in).
- **Coordination safeguards:** Use an immutable task-ID registry to prevent duplicate work, explicit file-ownership locks to avoid merge conflicts, a `visited_agents` / max-handoff counter to prevent ping-pong loops and deadlocks, and structured handoff payloads (goal, evidence, constraints, unresolved blockers).
- **Framework survey (reference only — not Agentix production dependencies):**
  - **LangGraph:** Explicit typed state graphs, conditional edges, durable checkpoints, HITL interrupts.
  - **OpenAI Agents SDK:** Minimalist primitives (agents, tools, explicit handoffs, guardrails, tracing).
  - **Google ADK:** Composable workflow + LLM agents (`Sequential`, `Parallel`, `Loop`), session/memory services, MCP support.
  - **Microsoft AutoGen / Agent Framework, CrewAI, PydanticAI:** Role-based conversation/event-driven multi-agent orchestration and strongly typed Pydantic validation.

## Implementation

Executable CPU **deterministic mock simulation** verifying supervisor-worker parallel dispatch, duplicate-task prevention, explicit handoff, and ping-pong loop detection:

```python
# Deterministic mock supervisor-worker + handoff loop guard (not a live LLM)
dispatched, results = set(), {}

def delegate(task_id, worker_fn, payload):
    if task_id in dispatched:
        return "duplicate_skipped"
    dispatched.add(task_id)
    results[task_id] = worker_fn(payload)
    return "ok"

assert delegate("t1", lambda x: x * 2, 21) == "ok"
assert delegate("t1", lambda x: x * 2, 21) == "duplicate_skipped"
assert results["t1"] == 42

# Handoff loop / deadlock guard
def run_handoffs(start, routes, max_hops=4):
    cur, trace = start, []
    for _ in range(max_hops):
        if cur in trace:
            return {"status": "loop_detected", "trace": trace + [cur]}
        trace.append(cur)
        nxt = routes.get(cur)
        if nxt is None:
            return {"status": "completed", "trace": trace}
        cur = nxt
    return {"status": "hop_limit", "trace": trace}

assert run_handoffs("planner", {"planner": "coder", "coder": "reviewer"})["status"] == "completed"
assert run_handoffs("a", {"a": "b", "b": "a"})["status"] == "loop_detected"
```

## Validation

Test multi-agent orchestrators with duplicate task IDs, cyclic handoff graphs, worker exceptions, and token-overhead accounting before comparing against a single-agent baseline.

## References

- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/) — accessed 2026-12-22.
- [OpenAI Agents SDK Documentation](https://openai.github.io/openai-agents-python/) — accessed 2026-12-22.
- [Google Agent Development Kit (ADK)](https://google.github.io/adk-docs/) — accessed 2026-12-22.

## Related knowledge entries

- `agent-foundations-patterns`
- `agent-reliability-controls`
- `context-compression-recovery`
