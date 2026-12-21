---
{
  "id": "rl-dynamic-programming-bandits",
  "title": "Multi-armed bandits, exploration and dynamic programming",
  "domain": "reinforcement-learning",
  "subdomain": "Classical reinforcement learning",
  "tags": [
    "multi-armed-bandits",
    "dynamic-programming",
    "policy-iteration",
    "value-iteration",
    "epsilon-greedy",
    "exploration"
  ],
  "aliases": [
    "policy evaluation policy improvement",
    "exploration vs exploitation",
    "GridWorld value iteration"
  ],
  "difficulty": "beginner",
  "prerequisites": [
    "rl-mdp-bellman"
  ],
  "related_entries": [
    "rl-mdp-bellman",
    "rl-monte-carlo-td",
    "stats-bayesian"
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
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "Part 1: Key Concepts in RL — Spinning Up documentation",
      "url": "https://spinningup.openai.com/en/latest/spinningup/rl_intro.html",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Exploration-exploitation trade-off, Bellman backup operators and optimal policy derivation from value functions."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1; synthetic multi-armed bandit and 2x2 GridWorld MDP."
  ],
  "verification_notes": "Source verified 2026-12-21. Representative epsilon-greedy bandit update, Value Iteration and Policy Iteration agreement on a 2x2 GridWorld executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Multi-armed bandits, exploration and dynamic programming

## Summary

Balance exploration and exploitation in stateless multi-armed bandits via \(\epsilon\)-greedy or UCB rules, and solve finite MDPs with known dynamics using Dynamic Programming (Policy Iteration and Value Iteration) as exact Bellman contraction algorithms.

## Definition and mathematical foundations

- **Multi-armed bandit:** Single-state RL with \(K\) arms having unknown mean rewards \(q_*(a)\). Sample-average incremental update: \(Q_{n+1}(a) = Q_n(a) + \frac{1}{n}(R_n - Q_n(a))\). An **\(\epsilon\)-greedy** policy explores uniformly with probability \(\epsilon\) and exploits \(\arg\max_a Q(a)\) with probability \(1 - \epsilon\).
- **Policy Iteration:** Alternates (1) **Policy Evaluation** (solving \(V^\pi = \mathcal{T}^\pi V^\pi\)) and (2) **Policy Improvement** (\(\pi'(s) = \arg\max_a \sum_{s'} P(s'\mid s,a)[R + \gamma V^\pi(s')]\)) until \(\pi' = \pi\).
- **Value Iteration:** Applies the Bellman optimality contraction \(\mathcal{T}^*\) directly:
\[
V_{k+1}(s) = \max_{a \in \mathcal{A}} \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\big[R(s, a, s') + \gamma V_k(s')\big].
\]
Because \(\|\mathcal{T}^* U - \mathcal{T}^* V\|_\infty \le \gamma \|U - V\|_\infty\) for \(\gamma < 1\), Banach's fixed-point theorem guarantees unique convergence to \(V^*\).

## Mechanism and assumptions

- **DP requires a complete environment model** \((P, R)\) and enumerable states/actions; it suffers from the curse of dimensionality when state spaces grow exponentially.
- **Policy Iteration vs Value Iteration:** Policy Iteration typically converges in very few policy-improvement sweeps (each sweep solving a linear system or iterative evaluation), whereas Value Iteration performs cheaper single-sweep backups and extracts \(\pi^*\) at the end.

## When to use and when not to use

- **Use** bandits for A/B/n content selection, ad routing, or hyperparameter arm allocation where actions do not alter future state.
- **Use** DP (Value/Policy Iteration) for small discrete planning problems with known transition matrices, and as an exact ground-truth oracle to validate model-free RL code.
- **Do not** use tabular DP when \(P\) is unknown or \(\mathcal{S}\) is continuous/high-dimensional.
- **Computational requirements:** One Value Iteration sweep costs \(O(|\mathcal{S}|^2 |\mathcal{A}|)\).

## Implementation

Executable CPU example verifying \(\epsilon\)-greedy multi-armed bandit arm identification and exact agreement between Value Iteration and Policy Iteration on a deterministic 2x2 GridWorld:

```python
import numpy as np

# 1. Multi-armed bandit with epsilon-greedy exploration
rng = np.random.default_rng(42)
true_means = np.array([0.2, 0.8, 0.4])
Q, N = np.zeros(3), np.zeros(3)
for _ in range(300):
    a = int(rng.integers(3)) if rng.random() < 0.1 else int(np.argmax(Q))
    r = rng.normal(true_means[a], 0.1)
    N[a] += 1
    Q[a] += (r - Q[a]) / N[a]
assert int(np.argmax(Q)) == 1

# 2. 2x2 GridWorld (states 0,1,2; state 3 is terminal goal with +10 reward; step cost -1)
# Actions: 0=right, 1=down
P_next = {
    0: {0: (1, -1.0), 1: (2, -1.0)},
    1: {0: (1, -1.0), 1: (3, 10.0)},
    2: {0: (3, 10.0), 1: (2, -1.0)},
    3: {0: (3, 0.0),  1: (3, 0.0)},
}
gamma = 0.9

# Value Iteration
V_vi = np.zeros(4)
for _ in range(200):
    V_new = np.zeros(4)
    for s in range(3):
        V_new[s] = max(r + gamma * V_vi[ns] for ns, r in P_next[s].values())
    if np.max(np.abs(V_new - V_vi)) < 1e-10:
        V_vi = V_new
        break
    V_vi = V_new

# Policy Iteration
pi = np.zeros(4, dtype=int)
for _ in range(20):
    V_pi = np.zeros(4)
    for _ in range(200):
        V_next = np.array([P_next[s][pi[s]][1] + gamma * V_pi[P_next[s][pi[s]][0]] if s < 3 else 0.0 for s in range(4)])
        if np.max(np.abs(V_next - V_pi)) < 1e-10:
            V_pi = V_next
            break
        V_pi = V_next
    stable = True
    for s in range(3):
        best_a = int(np.argmax([P_next[s][a][1] + gamma * V_pi[P_next[s][a][0]] for a in (0, 1)]))
        if best_a != pi[s]:
            pi[s], stable = best_a, False
    if stable:
        break

# Analytical optimal values: V*(1)=V*(2)=10, V*(0)=-1 + 0.9*10 = 8
assert np.allclose(V_vi, [8.0, 10.0, 10.0, 0.0], atol=1e-8)
assert np.allclose(V_pi, V_vi, atol=1e-8)
```

## Best practices, common errors and troubleshooting

- **Zero exploration (\(\epsilon = 0\)) in bandits:** Greedy selection gets trapped on a suboptimal arm if initial sample noise is unlucky; use decaying \(\epsilon\), optimistic initialization, or UCB/Thompson sampling.
- **Unbounded stopping tolerance in Value Iteration:** Stopping when \(\|V_{k+1} - V_k\|_\infty < \theta\) guarantees \(\|V_k - V^*\|_\infty \le \frac{\gamma}{1-\gamma}\theta$; tighten \(\theta\) when \(\gamma\) is close to 1.

## Evaluation and validation

On tabular problems, verify that Value Iteration and Policy Iteration converge to identical \(V^*\) within tolerance, and evaluate bandits by cumulative regret across multiple random seeds.

## References

- [Part 1: Key Concepts in RL — Spinning Up documentation](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) — latest accessed 2026-12-21.

## Related knowledge entries

- `rl-mdp-bellman`
- `rl-monte-carlo-td`
- `stats-bayesian`
