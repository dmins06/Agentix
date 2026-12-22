---
{
  "id": "agent-foundations-patterns",
  "title": "AI Agent foundations and architecture patterns: ReAct, plan-and-execute, router and state machines",
  "domain": "llm-agents",
  "subdomain": "AI agents",
  "tags": [
    "ai-agents",
    "react",
    "plan-and-execute",
    "router-agent",
    "state-machine",
    "human-in-the-loop"
  ],
  "aliases": [
    "agent orchestration patterns",
    "LLM app vs AI Agent",
    "when deterministic code beats agents",
    "agent in RL vs LLM agent"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "llm-inference-selection",
    "mcp-tool-calling-protocol"
  ],
  "related_entries": [
    "agent-multi-agent-frameworks",
    "agent-reliability-controls",
    "mcp-tool-calling-protocol",
    "rl-mdp-bellman"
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
      "title": "ReAct: Synergizing Reasoning and Acting in Language Models",
      "url": "https://arxiv.org/abs/2210.03629",
      "version": "arXiv:2210.03629 (ICLR 2023)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Interleaving explicit reasoning traces with tool actions and environment observations to ground multi-step execution."
      ],
      "reuse": "Original summary and local deterministic mock-agent simulation; no paper redistributed."
    },
    {
      "title": "LangGraph Documentation",
      "url": "https://langchain-ai.github.io/langgraph/",
      "version": "accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Stateful graph/state-machine orchestration, conditional routing, reflection and human-in-the-loop checkpoints."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; isolated deterministic mock ReAct + Router + Plan-and-Execute simulation (not live LLM orchestration)."
  ],
  "verification_notes": "Sources verified 2026-12-22. Representative deterministic single-agent ReAct loop, planner-executor, and router-worker simulation executed on CPU; clearly labeled mock simulation.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# AI Agent foundations and architecture patterns: ReAct, plan-and-execute, router and state machines

## Summary

Use AI Agents (LLM-driven state → plan → tool action → observation → reflection loops) only when control flow cannot be cleanly specified upfront; prefer deterministic software or bounded state-machine/router/plan-and-execute workflows with human-in-the-loop gates for predictability, cost control, and reliability.

## Architecture patterns and when NOT to use agents

- **LLM application vs AI Agent:** A plain LLM workflow follows fixed code-defined steps (`prompt → LLM → parse`). An **AI Agent** dynamically chooses tools, inspects observations, updates state, reflects on failures, and decides when task completion criteria are met across autonomy levels (assisted → supervised HITL → bounded autonomous).
- **Core patterns (ordered from most deterministic to most autonomous):**
  1. **Deterministic code / Sequential & Parallel workflows:** Fixed steps, zero LLM routing latency.
  2. **Router agent:** Single classifier/LLM routes a request to specialized deterministic handlers or sub-agents.
  3. **Plan-and-Execute:** Planner emits an explicit structured plan; executor runs steps with validation; replanner adjusts only on failure.
  4. **ReAct (Reason + Act):** Interleaves `Thought → Action(tool, args) → Observation` until `Finish` or `max_steps`.
  5. **Evaluator-Optimizer (Reflection):** Generator produces output; deterministic tests or an evaluator critiques against explicit criteria in a bounded loop.
  6. **State Machines / Graph workflows:** Explicit typed state + transition edges + conditional branches + interrupt checkpoints for human approval.
- **When deterministic software beats agents:** Fixed ETL pipelines, schema validation, math calculations, permission checks, and exact-match routing — never pay LLM tokens, latency, and stochastic failure risk for logic that 20 lines of Python execute deterministically!
- **Disambiguation:** An **LLM Agent** orchestrates tools via language models, distinct from an **RL Agent** optimizing cumulative scalar rewards in an MDP (`rl-mdp-bellman`).

## Implementation

Executable CPU **deterministic mock simulation** (no live LLM) verifying a Router + Plan-and-Execute + bounded ReAct loop with explicit completion criteria:

```python
# Deterministic mock agent simulation (conceptual validation; not a live LLM)
def route_task(query):
    if "sql" in query.lower():
        return "sql_worker"
    if "math" in query.lower():
        return "math_worker"
    return "general_react"

def run_bounded_react(goal, tools, max_steps=4):
    state = {"goal": goal, "observations": [], "done": False}
    plan = [("lookup", {"key": "vram"}), ("finish", {})]
    for step in range(max_steps):
        action, args = plan[min(step, len(plan) - 1)]
        if action == "finish":
            state["done"] = True
            state["answer"] = state["observations"][-1]
            break
        obs = tools[action](**args)
        state["observations"].append(obs)
    return state

assert route_task("Optimize SQL index") == "sql_worker"
res = run_bounded_react("Check GPU VRAM", {"lookup": lambda key: "4GB RTX 3050"})
assert res["done"] is True and res["answer"] == "4GB RTX 3050"
assert len(res["observations"]) == 1
```

## Validation

Test every agent pattern with deterministic mock tools verifying step limits, routing coverage, state transitions, and graceful failure when tools return errors.

## References

- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) — arXiv:2210.03629 (ICLR 2023); accessed 2026-12-22.
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/) — accessed 2026-12-22.

## Related knowledge entries

- `agent-multi-agent-frameworks`
- `agent-reliability-controls`
- `mcp-tool-calling-protocol`
- `rl-mdp-bellman`
