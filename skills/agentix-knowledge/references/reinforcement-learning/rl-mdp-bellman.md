---
{
  "id": "rl-mdp-bellman",
  "title": "Markov Decision Processes, returns and Bellman equations",
  "domain": "reinforcement-learning",
  "subdomain": "Mathematical foundations",
  "tags": [
    "mdp",
    "bellman-equations",
    "value-function",
    "pomdp",
    "discount-factor",
    "reinforcement-learning"
  ],
  "aliases": [
    "explain Bellman equations",
    "Markov Decision Process",
    "state-value action-value",
    "Bellman optimality"
  ],
  "difficulty": "beginner",
  "prerequisites": [
    "stats-probability",
    "math-linear-maps"
  ],
  "related_entries": [
    "stats-probability",
    "rl-dynamic-programming-bandits",
    "rl-monte-carlo-td",
    "rl-ppo-dqn"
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
        "Agent-environment interaction, trajectories, discounted returns, stochastic policies, V/Q value functions and Bellman equations."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1; finite tabular MDP fixture."
  ],
  "verification_notes": "Source verified 2026-12-21. Representative discounted return computation and exact linear-system Bellman expectation solution (I - gamma P_pi) V = r_pi executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Markov Decision Processes, returns and Bellman equations

## Summary

Formalize sequential decision-making as a Markov Decision Process (MDP) where an agent selects actions under a policy to maximize expected discounted return, linked recursively across states through the Bellman expectation and optimality equations.

## Definition and mathematical foundations

A finite Markov Decision Process is a tuple \((\mathcal{S}, \mathcal{A}, P, R, \gamma)\): state space \(\mathcal{S}\), action space \(\mathcal{A}\), transition kernel \(P(s' \mid s, a)\), reward function \(R(s, a, s')\), and discount factor \(\gamma \in [0, 1)\). An episode generates a trajectory \(\tau = (s_0, a_0, r_1, s_1, \dots)\) with discounted return \(G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k+1}\).

Under policy \(\pi(a \mid s)\), the **state-value** and **action-value** functions are:
\[
V^\pi(s) = \mathbb{E}_\pi[G_t \mid S_t = s], \quad Q^\pi(s, a) = \mathbb{E}_\pi[G_t \mid S_t = s, A_t = a].
\]
**Bellman expectation equation** (in vector form \((I - \gamma P^\pi) V^\pi = r^\pi\)):
\[
V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s) \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\big[R(s, a, s') + \gamma V^\pi(s')\big].
\]
**Bellman optimality equations:**
\[
V^*(s) = \max_{a \in \mathcal{A}} \sum_{s'} P(s' \mid s, a)\big[R(s, a, s') + \gamma V^*(s')\big], \quad
Q^*(s, a) = \sum_{s'} P(s' \mid s, a)\big[R(s, a, s') + \gamma \max_{a'} Q^*(s', a')\big].
\]

## Mechanism and assumptions

- **Markov property:** Future state and reward depend only on \((s_t, a_t)\), not earlier history: \(P(s_{t+1}, r_{t+1} \mid s_t, a_t, \dots, s_0, a_0) = P(s_{t+1}, r_{t+1} \mid s_t, a_t)\).
- **Partially Observable MDP (POMDP):** When the agent receives observations \(o_t \sim O(o \mid s_t)\) instead of full state \(s_t\) (e.g., single video frame without velocity), the Markov property fails on raw \(o_t\); remedies include frame stacking, recurrent policies (LSTM/GRU), or explicit belief states.
- **Discount factor \(\gamma\):** Guarantees bounded returns in continuing tasks for \(\gamma < 1\) and trades off myopic (\(\gamma \to 0\)) versus far-sighted (\(\gamma \to 1\)) behavior.

## When to use and when not to use

- **Use** MDP formulations when actions influence future states and delayed rewards matter.
- **Do not** use RL when actions do not affect future states (use contextual bandits or supervised learning instead).
- **Computational requirements:** Exact matrix inversion \((I - \gamma P^\pi)^{-1} r^\pi\) costs \(O(|\mathcal{S}|^3)\) and requires known \(P, R\); large or unknown environments require iterative DP or model-free RL.

## Implementation

Executable CPU example verifying exact discounted return calculation and the closed-form Bellman expectation equation \((I - \gamma P^\pi) V^\pi = r^\pi\) on a 3-state MDP:

```python
import numpy as np

# 1. Discounted return G_t from rewards [1, 2, 4] with gamma=0.5
rewards = [1.0, 2.0, 4.0]
gamma = 0.5
G = 0.0
returns = []
for r in reversed(rewards):
    G = r + gamma * G
    returns.append(G)
returns.reverse()
# G_0 = 1 + 0.5*2 + 0.25*4 = 3.0; G_1 = 2 + 0.5*4 = 4.0; G_2 = 4.0
assert np.allclose(returns, [3.0, 4.0, 4.0])

# 2. Exact Bellman expectation equation for a 3-state policy (state 2 is terminal absorbing)
P_pi = np.array([
    [0.2, 0.8, 0.0],
    [0.0, 0.3, 0.7],
    [0.0, 0.0, 1.0],
])
r_pi = np.array([1.0, 2.0, 0.0])
gamma = 0.9
V_exact = np.linalg.solve(np.eye(3) - gamma * P_pi, r_pi)
# Verify Bellman fixed-point residual ||V - (r + gamma P V)|| == 0
residual = V_exact - (r_pi + gamma * (P_pi @ V_exact))
assert np.allclose(residual, 0.0, atol=1e-12)
assert np.isclose(V_exact[2], 0.0)
```

## Best practices, common errors and troubleshooting

- **Non-Markovian observations treated as full state:** If velocity or hidden cooldowns are missing from observations, stack recent frames or use a recurrent state encoder.
- **Bootstrapping across true terminal states:** At a true terminal state \(s'\), the continuation value must be `0` (not `V(s')`); see `rl-environments-reproducibility` for the `terminated` vs `truncated` distinction.
- **Choosing \(\gamma = 1\) in continuing/cyclic tasks:** Causes diverging infinite returns.

## Evaluation and validation

Check Bellman residual \(\|V - \mathcal{T}^\pi V\|_\infty\) on small tabular MDPs before scaling up to function approximation.

## References

- [Part 1: Key Concepts in RL — Spinning Up documentation](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) — latest accessed 2026-12-21.

## Related knowledge entries

- `stats-probability`
- `rl-dynamic-programming-bandits`
- `rl-monte-carlo-td`
- `rl-ppo-dqn`
