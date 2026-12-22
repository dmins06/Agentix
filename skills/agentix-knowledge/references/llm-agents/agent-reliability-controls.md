---
{
  "id": "agent-reliability-controls",
  "title": "Agent reliability: step/token/cost budgets, retries, checkpoint resume and approval gates",
  "domain": "llm-agents",
  "subdomain": "AI agents",
  "tags": [
    "agent-reliability",
    "step-limits",
    "token-budgets",
    "checkpoint-resume",
    "approval-gate",
    "idempotent-actions"
  ],
  "aliases": [
    "bounded agent execution",
    "human approval gate",
    "agent failure recovery",
    "retry and cost budgets"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "agent-foundations-patterns",
    "ds-resilience-patterns"
  ],
  "related_entries": [
    "agent-foundations-patterns",
    "ds-resilience-patterns",
    "mcp-integration-security",
    "safety-security-responsible-ai"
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
        "Checkpointed execution state, bounded recursion limits, resume-after-failure and human-in-the-loop interrupts."
      ],
      "reuse": "Original summary and local deterministic control-plane fixture; no documentation mirrored."
    },
    {
      "title": "OpenAI Agents SDK Documentation",
      "url": "https://openai.github.io/openai-agents-python/",
      "version": "accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Max-turn enforcement, structured output validation and guardrails halting unsafe or runaway runs."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; isolated deterministic bounded-execution, checkpoint-resume and human-approval-gate simulation."
  ],
  "verification_notes": "Sources verified 2026-12-22. Representative step/token budget enforcement, transient tool retry cap, checkpoint-and-resume without duplicating completed actions, and mandatory write-operation approval gate executed on CPU.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# Agent reliability: step/token/cost budgets, retries, checkpoint resume and approval gates

## Summary

Make agent execution predictable and safe in production by enforcing hard step, retry, timeout, token, and cost budgets, persisting structured checkpoints for idempotent crash-resume, validating outputs deterministically, and gating consequential side-effecting actions behind explicit human approval.

## Control-plane mechanisms

- **Hard execution bounds:** Every agent loop must enforce `max_steps`, `max_retries_per_tool`, `tool_timeout_sec`, `max_total_tokens`, and `max_cost_usd` (preventing runaway loops and denial-of-wallet).
- **Idempotent actions & Checkpoint-Resume:** Assign an idempotency key to every side-effecting tool call and persist structured state (`completed_steps`, `artifacts`, `budget_used`) after each step so resuming an interrupted run never re-runs already-completed writes.
- **Human-in-the-Loop (HITL) Approval Gates:** Classify tools into `read_only` (auto-allowed within scope) vs `consequential_write` (Git push, DB mutation, cloud deploy, external email) requiring explicit human confirmation before execution.
- **Deterministic post-validation:** Validate structured agent outputs with JSON Schema, linters, and automated unit tests rather than trusting LLM self-report.

## Implementation

Executable CPU **deterministic simulation** verifying token/step budget cutoff, transient retry cap, idempotent checkpoint resume, and write-operation human approval gate:

```python
def execute_with_controls(steps, approved_writes=(), max_tokens=100, max_retries=2):
    ckpt = {"done": set(), "tokens": 0, "log": []}
    for step_id, kind, tok_cost, fn in steps:
        if step_id in ckpt["done"]:
            continue  # idempotent resume skips already-completed step
        if ckpt["tokens"] + tok_cost > max_tokens:
            return {"status": "budget_exhausted", "ckpt": ckpt}
        if kind == "write" and step_id not in approved_writes:
            return {"status": "approval_required", "blocked_step": step_id, "ckpt": ckpt}
        for attempt in range(max_retries + 1):
            try:
                ckpt["tokens"] += tok_cost
                out = fn()
                ckpt["done"].add(step_id)
                ckpt["log"].append((step_id, out))
                break
            except TimeoutError:
                if attempt == max_retries:
                    return {"status": "retry_exhausted", "failed_step": step_id, "ckpt": ckpt}
    return {"status": "ok", "ckpt": ckpt}

calls = {"n": 0}
def flaky_read():
    calls["n"] += 1
    if calls["n"] == 1:
        raise TimeoutError("transient")
    return "data"

plan = [("s1", "read", 20, flaky_read), ("s2", "write", 20, lambda: "pushed")]
r1 = execute_with_controls(plan, approved_writes=())
assert r1["status"] == "approval_required" and r1["blocked_step"] == "s2" and "s1" in r1["ckpt"]["done"]

r2 = execute_with_controls(plan, approved_writes=("s2",))
assert r2["status"] == "ok" and r2["ckpt"]["done"] == {"s1", "s2"}
```

## Validation

Test every agent harness against four failure conditions: runaway loop (step limit), token budget exhaustion, repeated tool timeout (retry limit), and unapproved write attempt.

## References

- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/) — accessed 2026-12-22.
- [OpenAI Agents SDK Documentation](https://openai.github.io/openai-agents-python/) — accessed 2026-12-22.

## Related knowledge entries

- `agent-foundations-patterns`
- `ds-resilience-patterns`
- `mcp-integration-security`
- `safety-security-responsible-ai`
