---
{
  "id": "safety-agent-evaluation",
  "title": "Agent evaluation methodology: task correctness, tool accuracy, trials and judge bias",
  "domain": "responsible-ai",
  "subdomain": "Agent evaluation",
  "tags": [
    "agent-evaluation",
    "golden-datasets",
    "llm-as-a-judge",
    "pass-at-k",
    "confidence-intervals",
    "cost-per-task"
  ],
  "aliases": [
    "evaluate AI agent reliability",
    "tool-call argument correctness",
    "LLM judge bias",
    "repeated trials paired comparison"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "stats-hypothesis-tests",
    "rag-evaluation-grounding"
  ],
  "related_entries": [
    "rag-evaluation-grounding",
    "stats-hypothesis-tests",
    "safety-hallucination-injection"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "AI Risk Management Framework — NIST",
      "url": "https://www.nist.gov/itl/ai-risk-management-framework",
      "version": "AI RMF 1.0 accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Structured Measure function: valid, reliable, repeatable testing with explicit uncertainty and human oversight."
      ],
      "reuse": "Original summary and local evaluation metrics fixture; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1; deterministic multi-trial pass^k, tool-call accuracy, cost-per-success and bootstrap CI check."
  ],
  "verification_notes": "Source verified 2026-12-22. Representative multi-trial pass^k reliability, tool-call/argument accuracy, cost-per-successful-task, and paired bootstrap CI executed on CPU.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# Agent evaluation methodology: task correctness, tool accuracy, trials and judge bias

## Summary

Evaluate AI agents across deterministic golden datasets, repeated stochastic trials (`pass@k` and `pass^k`), tool-call/argument accuracy, groundedness, latency, and cost-per-successful-task—never treating a single lucky run or an uncalibrated LLM-as-a-judge score as proof of reliability.

## Metrics and evaluation methodology

- **Outcome & execution metrics:** **Task success/correctness** (verified by deterministic assertions/tests), **tool-call & argument correctness**, **constraint adherence**, **groundedness & citation accuracy**, **recovery rate**, **human intervention rate**, **latency**, **token consumption**, and **cost per successful task** (`total_cost / num_successes` — penalizes cheap-but-failing runs!).
- **Testing pyramid for agents:**
  1. **Unit tests:** Deterministic schema, parser, router, budget, and safety-guard checks (fast, zero LLM cost).
  2. **Integration tests:** Mocked tools + golden fixtures + adversarial prompt-injection cases.
  3. **End-to-end held-out benchmarks:** Real agent runs across **repeated trials** (\(k \ge 3\text{--}5\)) reporting **pass@k** (at least 1 succeeds) AND **pass^k** (all \(k\) succeed — measures production reliability!) with **paired comparisons** and **bootstrap confidence intervals**.
- **LLM-as-a-judge limits:** Judges exhibit **position bias** (preferring first response), **verbosity bias** (preferring longer answers), and **self-preference bias**; mitigate with randomized A/B order, explicit rubrics, deterministic test oracles wherever possible, and human calibration checks.

## Implementation

Executable CPU example computing multi-trial reliability (`pass^k`), tool-argument accuracy, cost per successful task, and paired difference bootstrap CI:

```python
import numpy as np

# 5 tasks, 3 trials each (1=pass, 0=fail)
trials = np.array([
    [1, 1, 1],
    [1, 0, 1],
    [1, 1, 1],
    [0, 0, 0],
    [1, 1, 0],
])
pass_at_3 = float(np.mean(trials.max(axis=1)))   # 4/5 = 0.80
pass_pow_3 = float(np.mean(trials.min(axis=1)))  # 2/5 = 0.40 (strict reliability!)
assert np.isclose(pass_at_3, 0.80) and np.isclose(pass_pow_3, 0.40)

# Cost per successful task penalizes failed runs
run_costs = np.full(trials.size, 0.02)
cost_per_success = float(run_costs.sum() / trials.sum())
assert np.isclose(cost_per_success, (15 * 0.02) / 10)

# Paired comparison: system B vs A on identical tasks
scores_a = np.array([0.6, 0.7, 0.5, 0.8, 0.6, 0.7])
scores_b = np.array([0.8, 0.9, 0.7, 0.9, 0.8, 0.85])
diffs = scores_b - scores_a
rng = np.random.default_rng(42)
boot = [float(np.mean(rng.choice(diffs, size=len(diffs), replace=True))) for _ in range(500)]
lo, hi = np.percentile(boot, [2.5, 97.5])
assert lo > 0.0  # statistically positive paired improvement
```

## Validation

Always separate development tasks from held-out evaluation tasks, run multiple seeds/trials, and report confidence intervals alongside raw pass rates.

## References

- [AI Risk Management Framework — NIST](https://www.nist.gov/itl/ai-risk-management-framework) — AI RMF 1.0; accessed 2026-12-22.

## Related knowledge entries

- `rag-evaluation-grounding`
- `stats-hypothesis-tests`
- `safety-hallucination-injection`
