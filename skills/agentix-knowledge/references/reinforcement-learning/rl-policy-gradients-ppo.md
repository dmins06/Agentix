---
{
  "id": "rl-policy-gradients-ppo",
  "title": "Policy gradients, Actor-Critic, GAE and clipped surrogate objectives",
  "domain": "reinforcement-learning",
  "subdomain": "Deep reinforcement learning",
  "tags": [
    "policy-gradient",
    "reinforce",
    "actor-critic",
    "gae",
    "a2c",
    "ppo"
  ],
  "aliases": [
    "Generalized Advantage Estimation",
    "clipped surrogate objective",
    "A2C A3C",
    "advantage function"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "rl-mdp-bellman",
    "math-gradient-optimizers",
    "math-information-theory"
  ],
  "related_entries": [
    "rl-ppo-dqn",
    "rl-continuous-control",
    "math-gradient-optimizers",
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
      "title": "High-Dimensional Continuous Control Using Generalized Advantage Estimation",
      "url": "https://arxiv.org/abs/1506.02438",
      "version": "arXiv:1506.02438 (ICLR 2016)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Exponentially weighted TD-residual Generalized Advantage Estimation trading off bias and variance via lambda."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "Proximal Policy Optimization Algorithms",
      "url": "https://arxiv.org/pdf/1707.06347",
      "version": "arXiv:1707.06347v2 (2017)",
      "accessed_at": "2026-12-20",
      "kind": "original-research-preprint",
      "claims": [
        "Clipped probability-ratio surrogate objective and multi-epoch minibatch updates on on-policy rollouts."
      ],
      "reuse": "Original summary only; no paper redistribution."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.9.1+cu128 / CUDA 12.8; synthetic rollouts."
  ],
  "verification_notes": "Sources verified. Representative GAE recursion identity, policy probability simplex check, and PPO clipped-surrogate gradient-zeroing check executed on CPU and CUDA.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Policy gradients, Actor-Critic, GAE and clipped surrogate objectives

## Summary

Optimize stochastic policies directly via the Policy Gradient Theorem (REINFORCE), reduce variance using learned value baselines (Actor-Critic, A2C/A3C) and Generalized Advantage Estimation (GAE), and stabilize multi-epoch on-policy updates with PPO's clipped probability-ratio surrogate.

## Definition and mathematical foundations

For stochastic policy \(\pi_\theta(a \mid s)\), the **Policy Gradient Theorem** gives:
\[
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, \hat{A}_t\right],
\]
where subtracting a state-dependent baseline \(V_\phi(s_t)\) leaves the expectation unbiased while cutting variance (REINFORCE uses \(\hat{A}_t = G_t - b(s_t)\); Actor-Critic learns \(V_\phi\)).

**Generalized Advantage Estimation (GAE)** blends multi-step TD residuals \(\delta_t = r_t + \gamma (1 - d_t) V(s_{t+1}) - V(s_t)\) using \(\lambda \in [0, 1]\):
\[
\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l} = \delta_t + \gamma \lambda (1 - d_t) \hat{A}_{t+1}^{\text{GAE}}.
\]
- \(\lambda = 0\): 1-step TD advantage (low variance, higher bias).
- \(\lambda = 1\): Monte Carlo advantage (zero critic bias, higher variance).

**PPO clipped surrogate** with importance ratio \(r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}\) and clip parameter \(\epsilon\) (e.g., 0.2):
\[
L^{\text{CLIP}}(\theta) = \mathbb{E}_t\!\left[\min\!\big(r_t(\theta)\hat{A}_t,\; \operatorname{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\big)\right],
\]
often combined with value loss and an entropy bonus \(c_2 H(\pi_\theta(\cdot \mid s_t))\) to sustain exploration.

## Mechanism and assumptions

- **A2C vs A3C vs PPO:** A3C uses asynchronous parallel workers; A2C synchronizes batched rollouts for better GPU utilization; PPO reuses a collected on-policy rollout for several minibatch epochs while clipping removes incentive to move \(r_t(\theta)\) outside \([1-\epsilon, 1+\epsilon]\).
- **KL divergence diagnostics:** Even though PPO uses clipping instead of a hard TRPO KL constraint, monitoring approximate KL \(\hat{D}_{\text{KL}}(\pi_{\text{old}} \| \pi_\theta)\) catches overly aggressive updates (early-stop epoch if KL exceeds target).

## When to use and when not to use

- **Use PPO** as the default robust baseline for both discrete and continuous action spaces when environment simulation is fast and parallelizable.
- **Avoid PPO** when environment interaction is very expensive and sample efficiency is paramount (prefer off-policy SAC/TD3 for continuous or Double DQN for discrete; see `rl-continuous-control` and `rl-ppo-dqn`).
- **Computational requirements:** On-policy rollouts do not require huge replay buffers; small MLP/CNN actor-critic networks train quickly on CPU or 4GB GPU.

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) verifying exact GAE backward recursion, valid categorical policy probabilities, and PPO clipped objective gradient behavior:

```python
import os
import torch

torch.manual_seed(37)
device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))

# 1. GAE recursion check against explicit sum for T=3, gamma=0.9, lam=0.5
rewards = torch.tensor([1.0, 2.0, 3.0], device=device)
values = torch.tensor([0.5, 1.0, 1.5], device=device)
next_val = torch.tensor(0.0, device=device)
dones = torch.tensor([0.0, 0.0, 1.0], device=device)
gamma, lam = 0.9, 0.5

v_ext = torch.cat([values, next_val.unsqueeze(0)])
adv = torch.zeros_like(rewards)
gae = torch.tensor(0.0, device=device)
for t in reversed(range(len(rewards))):
    delta = rewards[t] + gamma * (1.0 - dones[t]) * v_ext[t + 1] - v_ext[t]
    gae = delta + gamma * lam * (1.0 - dones[t]) * gae
    adv[t] = gae

d2 = 3.0 - 1.5
d1 = 2.0 + 0.9 * 1.5 - 1.0
d0 = 1.0 + 0.9 * 1.0 - 0.5
expected = torch.tensor([d0 + 0.45 * d1 + (0.45 ** 2) * d2, d1 + 0.45 * d2, d2], device=device)
torch.testing.assert_close(adv, expected, rtol=1e-6, atol=1e-6)

# 2. Categorical policy simplex + PPO clipped surrogate zeroes gradient when ratio exceeds 1+eps for A>0
logits = torch.tensor([[1.0, 0.2, -0.5]], device=device, requires_grad=True)
probs = torch.softmax(logits, dim=-1)
assert torch.isclose(probs.sum(), torch.tensor(1.0, device=device)) and (probs > 0).all()

eps = 0.2
ratio_clipped_zone = torch.tensor([1.5], device=device, requires_grad=True)
A_pos = torch.tensor([2.0], device=device)
surr1 = ratio_clipped_zone * A_pos
surr2 = torch.clamp(ratio_clipped_zone, 1.0 - eps, 1.0 + eps) * A_pos
ppo_obj = torch.minimum(surr1, surr2).mean()
ppo_obj.backward()
assert torch.isclose(ppo_obj.detach(), torch.tensor(2.4, device=device))
assert torch.isclose(ratio_clipped_zone.grad, torch.tensor([0.0], device=device))
```

## Best practices, common errors and troubleshooting

- **Forgetting to detach `old_log_probs` and `advantages`:** Backpropagating through `old_log_probs` makes `ratio == 1` identically and kills the policy gradient!
- **Normalizing advantages per tiny minibatch of size 1:** Yields `0/0 = NaN`; normalize advantages over the full rollout or reasonably sized minibatches with `std + 1e-8`.
- **Confusing Actor-Critic with the distributed systems Actor model:** In RL, Actor-Critic denotes a policy network (actor) paired with a value estimator (critic).

## Evaluation and validation

Unit-test GAE recursion, ratio=1 at epoch 0 (`old_log_probs == new_log_probs`), and gradient blocking in the clipped region; monitor approx-KL, clip fraction, explained variance of the critic, and multi-seed evaluation returns.

## References

- [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) — arXiv:1506.02438 (ICLR 2016); accessed 2026-12-21.
- [Proximal Policy Optimization Algorithms](https://arxiv.org/pdf/1707.06347) — arXiv:1707.06347v2 (2017); accessed 2026-12-20.

## Related knowledge entries

- `rl-ppo-dqn`
- `rl-continuous-control`
- `math-gradient-optimizers`
- `math-information-theory`
