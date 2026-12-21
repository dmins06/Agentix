---
{
  "id": "rl-continuous-control",
  "title": "Continuous control RL: DDPG, TD3, SAC and algorithm selection",
  "domain": "reinforcement-learning",
  "subdomain": "Deep reinforcement learning",
  "tags": [
    "continuous-control",
    "ddpg",
    "td3",
    "sac",
    "off-policy",
    "algorithm-selection"
  ],
  "aliases": [
    "Soft Actor-Critic",
    "Twin Delayed DDPG",
    "continuous action RL",
    "select RL algorithm"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "rl-dqn-variants",
    "rl-policy-gradients-ppo",
    "math-information-theory"
  ],
  "related_entries": [
    "rl-ppo-dqn",
    "rl-dqn-variants",
    "rl-policy-gradients-ppo",
    "math-information-theory"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "pytorch": [
      "2.9.1+cu128"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor",
      "url": "https://arxiv.org/abs/1801.01290",
      "version": "arXiv:1801.01290 (ICML 2018)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Maximum-entropy off-policy actor-critic with twin critics and reparameterized squashed Gaussian policy for continuous control."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "Addressing Function Approximation Error in Actor-Critic Methods",
      "url": "https://arxiv.org/abs/1802.09477",
      "version": "arXiv:1802.09477 (ICML 2018)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "TD3 clipped double Q-learning, delayed policy updates and target policy smoothing reducing critic overestimation in DDPG."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "RL Algorithms — Stable Baselines3 2.10.0a0 documentation",
      "url": "https://stable-baselines3.readthedocs.io/en/master/guide/algos.html",
      "version": "2.10.0a0 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Action-space compatibility matrix (Discrete vs Box continuous) across DQN, PPO, A2C, DDPG, TD3 and SAC."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.9.1+cu128 / CUDA 12.8; synthetic continuous-action tensors."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative SAC tanh-squashed Gaussian log-prob Jacobian correction and TD3/SAC clipped twin-Q target executed on CPU and CUDA.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Continuous control RL: DDPG, TD3, SAC and algorithm selection

## Summary

Use off-policy actor-critic algorithms (TD3 or SAC) for sample-efficient continuous control, pairing twin critics to suppress Q-overestimation with either delayed deterministic updates (TD3) or maximum-entropy stochastic exploration (SAC), and select algorithms strictly by action space, sample budget, and stability needs.

## Definition and mathematical foundations

- **DDPG:** Learns a deterministic continuous policy \(\mu_\theta(s)\) and critic \(Q_\phi(s, a)\), updating the actor via \(\nabla_\theta Q_\phi(s, \mu_\theta(s))\), but suffers severe Q-value overestimation and hyperparameter brittleness.
- **TD3 (Twin Delayed DDPG):** Fixes DDPG via three mechanisms:
  1. **Clipped Double-Q:** Target uses \(\min_{i=1,2} Q_{\phi_i^-}(s', \tilde{a}')\).
  2. **Target policy smoothing:** Adds clipped Gaussian noise to \(\tilde{a}' = \operatorname{clip}(\mu_{\theta^-}(s') + \operatorname{clip}(\epsilon, -c, c), a_{\text{low}}, a_{\text{high}})\).
  3. **Delayed actor updates:** Updates \(\mu_\theta\) and target networks every \(d\) critic updates (e.g., \(d = 2\)).
- **SAC (Soft Actor-Critic):** Maximizes entropy-regularized return \(\mathbb{E}[\sum_t \gamma^t (r_t + \alpha \mathcal{H}(\pi(\cdot \mid s_t)))]\) with twin critics and a reparameterized tanh-squashed Gaussian policy \(a = \tanh(u),\; u = \mu_\theta(s) + \sigma_\theta(s) \odot \epsilon\), applying the change-of-variables log-density correction:
\[
\log \pi(a \mid s) = \log \mathcal{N}(u; \mu, \sigma^2) - \sum_j \log\!\big(1 - \tanh^2(u_j) + \varepsilon\big).
\]

## Mechanism and assumptions

- **Algorithm selection matrix:**
  - **Discrete actions, sample-efficient:** Double/Dueling DQN (off-policy).
  - **Discrete or continuous actions, fast simulator, high stability:** PPO (on-policy; lower sample efficiency, easier tuning).
  - **Continuous actions, sample-efficient:** SAC (stochastic maximum-entropy, usually best default) or TD3 (deterministic, lower compute per step).
- **Polyak averaging:** Target networks track online parameters smoothly via \(\phi^- \leftarrow \tau \phi + (1-\tau)\phi^-\) (\(\tau \approx 0.005\)).

## When to use and when not to use

- **Use SAC** as the default off-policy algorithm for continuous control (robotics, physics control) when simulator steps are costly.
- **Use TD3** over vanilla DDPG whenever a deterministic off-policy actor is desired.
- **Use PPO** when vectorized simulators provide cheap parallel steps and stable wall-clock throughput matters more than sample count.
- **Computational requirements:** SAC/TD3 maintain a replay buffer and two critic networks (+ targets), doing more gradient work per environment step than PPO, but far fewer total environment interactions.

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) verifying SAC's tanh-squashed Gaussian action bounds, Jacobian log-prob correction, and TD3/SAC clipped twin-Q target:

```python
import os
import torch

torch.manual_seed(41)
device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))

# 1. SAC reparameterized tanh-squashed Gaussian action & Jacobian log-prob correction
mean = torch.tensor([[0.3, -0.4]], device=device, requires_grad=True)
log_std = torch.tensor([[-0.5, -0.2]], device=device, requires_grad=True)
std = log_std.exp()
eps = torch.randn_like(mean)
u = mean + std * eps
a = torch.tanh(u)
assert (a.abs() <= 1.0).all()

base_dist = torch.distributions.Normal(mean, std)
log_prob_u = base_dist.log_prob(u).sum(dim=-1)
jacobian_corr = torch.log(1.0 - a.pow(2) + 1e-6).sum(dim=-1)
log_prob_a = log_prob_u - jacobian_corr
assert torch.isfinite(log_prob_a).all()
# Reparameterization trick preserves gradients to mean and log_std
(-log_prob_a.mean()).backward()
assert mean.grad is not None and log_std.grad is not None

# 2. Clipped double-Q target with entropy bonus (SAC)
q1_next = torch.tensor([5.0, 2.0], device=device)
q2_next = torch.tensor([3.5, 2.5], device=device)
r = torch.tensor([1.0, 1.0], device=device)
done = torch.tensor([0.0, 1.0], device=device)
alpha, gamma = 0.2, 0.99
log_p_next = torch.tensor([-1.0, -1.0], device=device)
min_q = torch.minimum(q1_next, q2_next)
y_sac = r + gamma * (1.0 - done) * (min_q - alpha * log_p_next)
assert torch.isclose(y_sac[0], torch.tensor(1.0 + 0.99 * (3.5 + 0.2), device=device))
assert torch.isclose(y_sac[1], torch.tensor(1.0, device=device))
```

## Best practices, common errors and troubleshooting

- **Omitting the `tanh` Jacobian correction in SAC:** Treating `Normal.log_prob(u)` as `log_prob(tanh(u))` breaks entropy temperature tuning and causes policy collapse to action bounds.
- **Unbounded `log_std`:** Clamp `log_std` (e.g., `[-20, 2]`) to prevent numerical underflow/overflow in `exp(log_std)`.
- **Unscaled action spaces:** Normalize continuous actions to `[-1, 1]` inside the policy and rescale to environment bounds `[low, high]` at the environment boundary.

## Evaluation and validation

Verify action bounds, finite squashed log-probabilities, gradient flow through reparameterization, and compare deterministic evaluation rollouts across at least 3–5 random seeds.

## References

- [Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor](https://arxiv.org/abs/1801.01290) — arXiv:1801.01290 (ICML 2018); accessed 2026-12-21.
- [Addressing Function Approximation Error in Actor-Critic Methods](https://arxiv.org/abs/1802.09477) — arXiv:1802.09477 (ICML 2018); accessed 2026-12-21.
- [RL Algorithms — Stable Baselines3 2.10.0a0 documentation](https://stable-baselines3.readthedocs.io/en/master/guide/algos.html) — 2.10.0a0 documentation; accessed 2026-12-21.

## Related knowledge entries

- `rl-ppo-dqn`
- `rl-dqn-variants`
- `rl-policy-gradients-ppo`
- `math-information-theory`
