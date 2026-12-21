---
{
  "id": "rl-monte-carlo-td",
  "title": "Monte Carlo, Temporal Difference, SARSA and Q-Learning",
  "domain": "reinforcement-learning",
  "subdomain": "Classical reinforcement learning",
  "tags": [
    "monte-carlo",
    "temporal-difference",
    "sarsa",
    "q-learning",
    "on-policy",
    "off-policy"
  ],
  "aliases": [
    "TD(0)",
    "Expected SARSA",
    "tabular Q-learning",
    "on-policy vs off-policy"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "rl-mdp-bellman",
    "rl-dynamic-programming-bandits"
  ],
  "related_entries": [
    "rl-mdp-bellman",
    "rl-dynamic-programming-bandits",
    "rl-dqn-variants",
    "stats-monte-carlo"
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
        "Model-free sample-based value updates, bootstrapping, on-policy versus off-policy distinctions."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1; small deterministic GridWorld transition checks."
  ],
  "verification_notes": "Source verified 2026-12-21. Representative TD(0), SARSA, Expected SARSA, and tabular Q-Learning update formulas and cliff-style on-policy/off-policy target difference executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Monte Carlo, Temporal Difference, SARSA and Q-Learning

## Summary

Learn value functions directly from environment interactions without a transition model: Monte Carlo averages full episodic returns (unbiased, higher variance), while Temporal Difference methods (TD(0), SARSA, Expected SARSA, Q-Learning) bootstrap online from successor estimates.

## Definition and mathematical foundations

Given transition \((S_t, A_t, R_{t+1}, S_{t+1})\) and step size \(\alpha \in (0, 1]\):
- **Monte Carlo prediction:** Updates after episode completion using full return \(G_t\): \(V(S_t) \leftarrow V(S_t) + \alpha(G_t - V(S_t))\).
- **TD(0) prediction:** Bootstraps online with TD error \(\delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t)\): \(V(S_t) \leftarrow V(S_t) + \alpha \delta_t\).
- **SARSA (on-policy TD control):** Uses the actual next action \(A_{t+1} \sim \pi(\cdot \mid S_{t+1})\):
\[
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\big[R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)\big].
\]
- **Q-Learning (off-policy TD control):** Bootstraps using the greedy target regardless of behavior policy:
\[
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\big[R_{t+1} + \gamma \max_{a'} Q(S_{t+1}, a') - Q(S_t, A_t)\big].
\]
- **Expected SARSA:** Replaces sampled \(Q(S_{t+1}, A_{t+1})\) with \(\sum_{a'} \pi(a' \mid S_{t+1}) Q(S_{t+1}, a')\), eliminating action-selection variance in the target.

## Mechanism and assumptions

- **On-policy vs off-policy:** SARSA evaluates and improves the *same* \(\epsilon\)-greedy behavior policy, so it learns safer paths away from catastrophic exploration cliffs. Q-Learning learns the optimal greedy policy \(Q^*\) while exploring with \(\epsilon\)-greedy, enabling data reuse from replay buffers but suffering maximization bias.
- **Monte Carlo vs TD:** MC requires terminating episodes and has zero bootstrapping bias but high variance; TD works in continuing tasks, learns every step, and has lower variance at the cost of initial bias.

## When to use and when not to use

- **Use tabular Q-Learning / SARSA** for small discrete state-action spaces where exact lookup tables fit in memory.
- **Use SARSA** when online exploration safety matters during training; **use Q-Learning** when learning the optimal greedy policy from off-policy exploratory data.
- **Do not** use tabular methods for continuous or high-dimensional image states; transition to function approximation (`rl-dqn-variants`, `rl-policy-gradients-ppo`).
- **Computational requirements:** Each TD update is \(O(|\mathcal{A}|)\) (Q-Learning / Expected SARSA) or \(O(1)\) (SARSA).

## Implementation

Executable CPU example verifying exact analytical TD(0), SARSA, Expected SARSA, and Q-Learning updates on a single transition plus tabular Q-Learning convergence on a 2x2 GridWorld:

```python
import numpy as np

# 1. Exact single-step SARSA vs Expected SARSA vs Q-Learning targets
Q = np.array([[0.0, 0.0], [2.0, -4.0]])  # state 1 has greedy value 2.0, exploratory action -4.0
alpha, gamma, r = 0.5, 0.9, 1.0
# Transition s=0, a=0 -> s'=1; next exploratory action a'=1
q_sarsa = Q[0, 0] + alpha * (r + gamma * Q[1, 1] - Q[0, 0])
q_qlearn = Q[0, 0] + alpha * (r + gamma * np.max(Q[1]) - Q[0, 0])
# Expected SARSA under eps=0.2 greedy policy: P(a=0)=0.9, P(a=1)=0.1
exp_next = 0.9 * Q[1, 0] + 0.1 * Q[1, 1]
q_exp = Q[0, 0] + alpha * (r + gamma * exp_next - Q[0, 0])
assert np.isclose(q_sarsa, 0.5 * (1.0 + 0.9 * (-4.0)))
assert np.isclose(q_qlearn, 0.5 * (1.0 + 0.9 * 2.0))
assert q_sarsa < q_exp < q_qlearn

# 2. Tabular Q-Learning converges to optimal Q*(0, a)=8, Q*(1, 1)=10 on 2x2 GridWorld
P_next = {0: {0: (1, -1.0), 1: (2, -1.0)}, 1: {0: (1, -1.0), 1: (3, 10.0)}, 2: {0: (3, 10.0), 1: (2, -1.0)}}
Qt = np.zeros((4, 2))
rng = np.random.default_rng(7)
for _ in range(400):
    s = 0
    while s != 3:
        a = int(rng.integers(2)) if rng.random() < 0.2 else int(np.argmax(Qt[s]))
        ns, rew = P_next[s][a]
        target = rew if ns == 3 else rew + 0.9 * np.max(Qt[ns])
        Qt[s, a] += 0.2 * (target - Qt[s, a])
        s = ns
assert np.isclose(np.max(Qt[0]), 8.0, atol=1e-2)
assert np.isclose(Qt[1, 1], 10.0, atol=1e-2)
```

## Best practices, common errors and troubleshooting

- **Non-zero target at terminal state:** Always set `target = r` (multiply bootstrap term by `1 - terminated`) when `ns` is terminal; otherwise `Q` drifts upward indefinitely.
- **Learning rate too large in stochastic MDPs:** Constant large \(\alpha\) causes noisy oscillations around \(Q^*\); decay \(\alpha\) or use small constant step sizes.

## Evaluation and validation

Verify tabular updates against hand-computed single-step targets, and compare converged tabular values against Dynamic Programming on small known MDPs.

## References

- [Part 1: Key Concepts in RL — Spinning Up documentation](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) — latest accessed 2026-12-21.

## Related knowledge entries

- `rl-mdp-bellman`
- `rl-dynamic-programming-bandits`
- `rl-dqn-variants`
- `stats-monte-carlo`
