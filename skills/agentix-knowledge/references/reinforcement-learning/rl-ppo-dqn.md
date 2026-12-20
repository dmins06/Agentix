---
{
  "id": "rl-ppo-dqn",
  "title": "PPO and DQN algorithm selection",
  "domain": "reinforcement-learning",
  "subdomain": "Policy and value learning",
  "tags": [
    "ppo",
    "dqn",
    "policy-gradient",
    "q-learning"
  ],
  "aliases": [
    "Proximal Policy Optimization",
    "Deep Q-Network"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Markov decision processes",
    "Expected return",
    "Gradient optimization"
  ],
  "related_entries": [
    "dl-pytorch-cnn"
  ],
  "technology_versions": {},
  "verification_status": "verified",
  "last_verified": "2026-12-20",
  "sources": [
    {
      "title": "Proximal Policy Optimization Algorithms",
      "url": "https://arxiv.org/pdf/1707.06347",
      "version": "arXiv:1707.06347v2 (2017)",
      "accessed_at": "2026-12-20",
      "kind": "original-research-preprint",
      "claims": [
        "Clipped probability-ratio surrogate; collect policy rollouts then optimize over minibatches."
      ],
      "reuse": "arXiv preprint; original summary only, no paper redistribution."
    },
    {
      "title": "Playing Atari with Deep Reinforcement Learning",
      "url": "https://arxiv.org/pdf/1312.5602",
      "version": "arXiv:1312.5602v1 (2013)",
      "accessed_at": "2026-12-20",
      "kind": "original-research-preprint",
      "claims": [
        "Q-learning with experience replay and discrete Atari action values."
      ],
      "reuse": "arXiv workshop preprint; original summary only, no paper redistribution."
    }
  ],
  "environment": [
    "Conceptual comparison of the cited original formulations; no framework/version guarantee"
  ],
  "verification_notes": "Substantive guidance checked against the cited accessible sources on 2026-12-20. Examples and suggested evaluation procedures have not been executed; no performance or task-correctness claim.",
  "promotion_approval": "The user explicitly requested verified representative seed entries in Phase 2 current execution scope."
}
---

# PPO and DQN algorithm selection

## Summary

PPO optimizes a policy using recent rollouts and a clipped surrogate objective. DQN estimates action values with replayed experience. Select by action-space requirements and data collection constraints, not a universal performance ranking.

## Mathematical foundations

For PPO, let r be the current-to-old action probability ratio and A an estimated advantage. The clipped objective averages `min(r*A, clip(r, 1-epsilon, 1+epsilon)*A)`. Clipping changes the optimization incentive; it is not a guarantee of a hard policy-distance bound.

DQN fits Q-values toward a reward-plus-discounted-next-value target (or reward alone for a terminal transition), using sampled transitions from replay memory. This note follows the 2013 paper; do not silently attribute later DQN variants to it.

## When to use

The cited DQN formulation enumerates discrete action values. PPO's paper evaluates policy optimization in both continuous-control and Atari settings. Determine whether the implementation's policy distribution supports the target actions before selecting it.

## Common mistakes

Do not reuse arbitrary old replay data as if it were current PPO rollouts, or assume a discrete-action DQN directly solves continuous control. Both cited records are preprints; neither entry status nor paper claims establish performance on your environment.

## Evaluation and validation

Suggested comparison protocol: fix environment versions and evaluation conditions, record interaction budgets, and compare multiple independent runs. No RL training or benchmark was executed here.

## References

[PPO paper](https://arxiv.org/pdf/1707.06347) and [DQN paper](https://arxiv.org/pdf/1312.5602).
