---
{
  "id": "rl-reward-advanced",
  "title": "Reward design, unstable rewards, offline, model-based and safe RL",
  "domain": "reinforcement-learning",
  "subdomain": "Advanced reinforcement learning",
  "tags": [
    "reward-shaping",
    "reward-hacking",
    "offline-rl",
    "imitation-learning",
    "model-based-rl",
    "safe-rl"
  ],
  "aliases": [
    "diagnose unstable rewards",
    "sparse rewards",
    "multi-agent RL",
    "potential-based reward shaping"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "rl-mdp-bellman",
    "rl-policy-gradients-ppo"
  ],
  "related_entries": [
    "rl-mdp-bellman",
    "rl-policy-gradients-ppo",
    "rl-environments-reproducibility"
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
      "title": "Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems",
      "url": "https://arxiv.org/abs/2005.01643",
      "version": "arXiv:2005.01643v1 (2020)",
      "accessed_at": "2026-12-21",
      "kind": "original-research-preprint",
      "claims": [
        "Distributional shift and out-of-distribution action extrapolation error in offline RL; conservative value/policy regularization."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "Part 1: Key Concepts in RL — Spinning Up documentation",
      "url": "https://spinningup.openai.com/en/latest/spinningup/rl_intro.html",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Model-free versus model-based RL distinctions and reward-driven objective optimization."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1; synthetic trajectory potential-shaping and reward-normalization checks."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative potential-based reward shaping telescoping invariance (policy-preserving property) and running return-std reward scaling executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Reward design, unstable rewards, offline, model-based and safe RL

## Summary

Prevent reward hacking and unstable RL training with potential-based reward shaping, return scaling, and strict diagnostics; choose between model-free, model-based, imitation, offline, hierarchical, curriculum, multi-agent, and safe RL according to interaction cost and safety constraints.

## Definition and mathematical foundations

- **Potential-based reward shaping (Ng et al.):** Adding \(F(s, a, s') = \gamma \Phi(s') - \Phi(s)\) to reward \(R\) preserves the optimal policy \(\pi^*\) because the shaped return telescopes along any trajectory:
\[
\sum_{t=0}^{T-1} \gamma^t \big(\gamma \Phi(s_{t+1}) - \Phi(s_t)\big) = \gamma^T \Phi(s_T) - \Phi(s_0),
\]
which depends only on the initial/terminal state (with \(\Phi(s_{\text{term}}) = 0\)) and not on the chosen policy.
- **Unstable / sparse rewards:** Sparse rewards give zero gradient signal until the goal is hit; unbounded or wildly scaled rewards destabilize critic regression and advantage magnitudes. Running return-std normalization scales \(r_t / \sqrt{\sigma_G^2 + \varepsilon}\) without shifting the zero point (shifting rewards by a constant alters optimal survival/termination incentives!).

## Mechanism and assumptions

- **Reward hacking (specification gaming):** Agents optimize the exact scalar proxy given, not human intent (e.g., looping around a positive-reward waypoint instead of finishing a race). Arbitrary non-potential shaping terms frequently induce reward hacking.
- **Model-based vs model-free:** Model-based RL learns dynamics \(\hat{P}(s' \mid s, a)\) to plan or generate synthetic rollouts (higher sample efficiency, vulnerable to compounding model bias).
- **Offline RL & Imitation Learning:** Behavior cloning copies expert demonstrations via supervised learning (suffers covariate shift); Offline RL learns from static logged datasets without online interaction and must constrain policies near the behavior distribution to prevent out-of-distribution Q-value overestimation.
- **Curriculum, Hierarchical, Multi-Agent & Safe RL:** Curriculum orders task difficulty; hierarchical RL decomposes skills into high-level options and low-level controllers; MARL faces non-stationarity as other agents adapt; Safe RL enforces explicit cost constraints (Constrained MDPs: \(\mathbb{E}[\sum \gamma^t c_t] \le d\)).

## When to use and when not to use

- **Use potential-based shaping** when sparse rewards stall exploration and a domain heuristic \(\Phi(s)\) (e.g., negative distance to goal) is known.
- **Use Offline RL** only when online exploration is dangerous or prohibitively expensive and logged datasets cover diverse behaviors; otherwise prefer online simulation or imitation warm-start.
- **Do not** add constant per-step bonuses or unverified shaping terms without checking whether infinite-horizon looping beats task completion.
- **Computational requirements:** Learned world models and multi-agent centralized critics increase training compute substantially over single-agent model-free RL.

## Implementation

Executable CPU example verifying potential-based reward shaping telescoping invariance (two different policies starting at `s0` and ending at terminal `s_term` receive identical shaping sum) and zero-preserving reward scaling:

```python
import numpy as np

# Potential-based shaping F(s, s') = gamma * Phi(s') - Phi(s), with Phi(terminal) = 0
Phi = {0: -3.0, 1: -2.0, 2: -1.0, 3: 0.0}  # state 3 is terminal
gamma = 0.9

def shaped_delta(traj):
    return sum((gamma ** t) * (gamma * Phi[traj[t + 1]] - Phi[traj[t]]) for t in range(len(traj) - 1))

# Two completely different paths from state 0 to terminal state 3
path_fast = [0, 2, 3]
path_detour = [0, 1, 2, 1, 2, 3]
assert np.isclose(shaped_delta(path_fast), -Phi[0])
assert np.isclose(shaped_delta(path_detour), -Phi[0])

# Reward scaling by std of discounted returns preserves sign & zero (unlike mean subtraction)
raw_rewards = np.array([0.0, 0.0, 100.0, 0.0, -50.0])
scale = np.std(raw_rewards) + 1e-8
scaled = raw_rewards / scale
assert np.all(np.sign(scaled) == np.sign(raw_rewards))
assert scaled[0] == 0.0
```

## Best practices, common errors and troubleshooting

- **Diagnosing unstable rewards:** Check (1) critic explained variance, (2) reward scale/outliers, (3) learning rate & gradient norm, (4) `terminated` vs `truncated` handling, and (5) whether entropy collapsed prematurely.
- **Mean-centering rewards:** Subtracting the mean reward turns `0` into negative/positive values and can make an agent seek early termination to avoid negative per-step rewards; divide by running return std without subtracting the mean.
- **Single-seed RL claims:** RL variance across random seeds is high; always evaluate across multiple independent seeds and report mean + interquartile/std spread.

## Evaluation and validation

Evaluate policies on the **unshaped** true task objective and safety constraint violation rate across multiple seeds, never solely on the shaped training reward.

## References

- [Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems](https://arxiv.org/abs/2005.01643) — arXiv:2005.01643v1 (2020); accessed 2026-12-21.
- [Part 1: Key Concepts in RL — Spinning Up documentation](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) — latest accessed 2026-12-21.

## Related knowledge entries

- `rl-mdp-bellman`
- `rl-policy-gradients-ppo`
- `rl-environments-reproducibility`
