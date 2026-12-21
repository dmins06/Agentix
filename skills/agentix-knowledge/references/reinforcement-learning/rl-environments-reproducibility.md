---
{
  "id": "rl-environments-reproducibility",
  "title": "RL environments, terminated vs truncated episodes and reproducibility",
  "domain": "reinforcement-learning",
  "subdomain": "Environment and training",
  "tags": [
    "gymnasium",
    "terminated-vs-truncated",
    "reproducibility",
    "random-seeds",
    "stable-baselines3",
    "training-loop"
  ],
  "aliases": [
    "terminated and truncated episodes",
    "Gymnasium reset step",
    "RL evaluation environment",
    "Stable-Baselines3 concepts"
  ],
  "difficulty": "beginner",
  "prerequisites": [
    "rl-mdp-bellman",
    "stats-monte-carlo"
  ],
  "related_entries": [
    "rl-mdp-bellman",
    "rl-dqn-variants",
    "rl-reward-advanced",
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
      "title": "Env — Gymnasium Documentation",
      "url": "https://gymnasium.farama.org/api/env/",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Standard reset(seed=...) -> (obs, info) and step(action) -> (obs, reward, terminated, truncated, info) API; separation of MDP termination from external time-limit truncation."
      ],
      "reuse": "Original summary and independent contract fixture; no documentation mirrored."
    },
    {
      "title": "RL Algorithms — Stable Baselines3 2.10.0a0 documentation",
      "url": "https://stable-baselines3.readthedocs.io/en/master/guide/algos.html",
      "version": "2.10.0a0 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Gymnasium-compatible vectorized environments, separate evaluation environments and standardized training loops."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1; lightweight Gymnasium-contract local environment fixture (Gymnasium package not required)."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative Gymnasium-contract reset/step, terminated vs truncated bootstrap distinction, and deterministic multi-seed reproducibility executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# RL environments, terminated vs truncated episodes and reproducibility

## Summary

Follow the Gymnasium `reset`/`step` contract, distinguish MDP `terminated` states (zero future value) from artificial time-limit `truncated` states (bootstrap value, reset episode), isolate evaluation environments, and manage seeds explicitly across multiple runs.

## Definition and mathematical foundations

The standard Gymnasium environment interface defines:
- `obs, info = env.reset(seed=seed)` — initializes an episode with explicit RNG seeding.
- `next_obs, reward, terminated, truncated, info = env.step(action)` — advances one step.

The episode ends when `done = terminated or truncated`, **but TD bootstrapping differs fundamentally**:
- **`terminated=True`** (true MDP terminal state, e.g., pole fell or goal reached): future continuation value is strictly `0`:
  \[
  y_t = r_t.
  \]
- **`truncated=True` and `terminated=False`** (artificial `TimeLimit` horizon cutoff): the underlying MDP did *not* end, so the true continuation value is non-zero and must still be bootstrapped:
  \[
  y_t = r_t + \gamma V(s_{t+1}).
  \]

## Mechanism and assumptions

- **Observation & action spaces:** Typed spaces (`Discrete`, `Box`, `MultiDiscrete`, `Dict`) specify valid shapes, dtypes, and bounds; validate agent actions against space bounds before stepping.
- **Training vs evaluation environments:** Keep a separate evaluation environment with fixed seeds, deterministic (greedy/mean) policy mode, and frozen observation/reward normalizer statistics (never update running normalizer mean/std during evaluation!).
- **Stable-Baselines3 concepts:** Standardizes vectorized environments (`VecEnv`), normalization wrappers (`VecNormalize`), callbacks (`EvalCallback`), and off-policy/on-policy training loops over the Gymnasium interface.
- **Reproducibility:** Seed the environment, action space, NumPy, Python `random`, and PyTorch; note that even with fixed seeds, RL outcomes remain sensitive to initial seeds and hardware nondeterminism, so learning comparisons require multiple independent seeds (e.g., 5–10).

## When to use and when not to use

- **Always** separate `terminated` from `truncated` in TD targets and replay buffers.
- **Do not** require stochastic RL training to pass arbitrary reward thresholds inside fast unit regression tests; separate deterministic mathematical/contract unit tests from multi-seed learning-curve experiments.
- **Computational requirements:** Lightweight tabular/vector environments run fastest on CPU; GPU acceleration helps mainly when observations are images or policy/critic networks are large.

## Implementation

Executable CPU example implementing a minimal Gymnasium-compatible environment verifying deterministic `reset(seed=...)`, exact `terminated` vs `truncated` TD-target handling, and episode-loop termination:

```python
import numpy as np

class LineWorldEnv:
    """Minimal Gymnasium-contract 1D env: start at 0, goal at +3, time limit 4."""
    def __init__(self, max_steps=4):
        self.max_steps = max_steps
        self.rng = np.random.default_rng()
        self.pos, self.steps = 0, 0

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.pos = int(self.rng.choice([0, 1]))
        self.steps = 0
        return np.array([float(self.pos)], dtype=np.float32), {}

    def step(self, action):
        self.steps += 1
        self.pos += 1 if action == 1 else -1
        terminated = self.pos >= 3
        truncated = (not terminated) and (self.steps >= self.max_steps)
        reward = 10.0 if terminated else -0.1
        return np.array([float(self.pos)], dtype=np.float32), reward, terminated, truncated, {}

env1, env2 = LineWorldEnv(max_steps=4), LineWorldEnv(max_steps=4)
obs1, _ = env1.reset(seed=123)
obs2, _ = env2.reset(seed=123)
assert np.array_equal(obs1, obs2)

# Run to time-limit truncation by taking action 0 (moving away from goal)
for _ in range(4):
    obs, r, terminated, truncated, _ = env1.step(0)
assert not terminated and truncated

# Correct TD target bootstraps on truncation, zeroes only on true termination
gamma, v_next = 0.99, 5.0
td_target_trunc = r + gamma * (1.0 - float(terminated)) * v_next
td_target_term = 10.0 + gamma * (1.0 - 1.0) * v_next
assert np.isclose(td_target_trunc, r + gamma * v_next)
assert np.isclose(td_target_term, 10.0)
```

## Best practices, common errors and troubleshooting

- **Treating `done = terminated or truncated` as bootstrap mask:** Teaches the critic that states near the time limit have zero value (partial-observability time-limit bug), hurting long-horizon control.
- **Updating `VecNormalize` stats during evaluation:** Leaks evaluation distribution into training and shifts policy inputs; set `training=False` and `norm_reward=False` on evaluation wrappers.
- **Comparing RL algorithms on a single seed:** Can completely invert algorithm rankings by luck; always report multi-seed mean/median and confidence intervals.

## Evaluation and validation

Unit-test `reset(seed)` determinism, action-space bounds, and `terminated` vs `truncated` TD targets before launching multi-seed training runs.

## References

- [Env — Gymnasium Documentation](https://gymnasium.farama.org/api/env/) — latest accessed 2026-12-21.
- [RL Algorithms — Stable Baselines3 2.10.0a0 documentation](https://stable-baselines3.readthedocs.io/en/master/guide/algos.html) — 2.10.0a0 documentation; accessed 2026-12-21.

## Related knowledge entries

- `rl-mdp-bellman`
- `rl-dqn-variants`
- `rl-reward-advanced`
- `stats-monte-carlo`
