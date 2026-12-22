---
{
  "id": "llm-training-alignment",
  "title": "LLM training, SFT, preference learning, RLHF, RLAIF and DPO",
  "domain": "llm-agents",
  "subdomain": "LLM training and alignment",
  "tags": [
    "llm-training",
    "sft",
    "rlhf",
    "dpo",
    "preference-learning",
    "scaling-laws"
  ],
  "aliases": [
    "Direct Preference Optimization DPO",
    "RLHF vs DPO",
    "instruction tuning SFT",
    "reward overoptimization"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "llm-architecture-scaling",
    "rl-policy-gradients-ppo",
    "math-information-theory"
  ],
  "related_entries": [
    "llm-architecture-scaling",
    "llm-peft-lora",
    "rl-policy-gradients-ppo",
    "nlp-evaluation-leakage"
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
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
      "url": "https://arxiv.org/abs/2305.18290",
      "version": "arXiv:2305.18290 (NeurIPS 2023)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Closed-form preference loss optimizing policy directly on (chosen, rejected) pairs relative to a frozen reference policy without a separate reward model or PPO loop."
      ],
      "reuse": "Original summary and local PyTorch DPO loss check; no paper redistributed."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.9.1+cu128 / CUDA 12.8; synthetic log-probability preference pairs."
  ],
  "verification_notes": "Source verified 2026-12-22. Representative DPO loss monotonicity (lower loss when chosen margin exceeds rejected margin) and gradient flow executed on CPU and CUDA.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# LLM training, SFT, preference learning, RLHF, RLAIF and DPO

## Summary

Post-train pretrained language models in stages—Supervised Fine-Tuning (SFT) on high-quality instruction/chat data followed by preference optimization (RLHF/RLAIF with reward models or Direct Preference Optimization)—while guarding against data contamination, catastrophic forgetting, and reward overoptimization.

## Definition and mathematical foundations

- **Stage 1 — Pretraining & Scaling Laws:** Optimizes next-token cross-entropy (CLM) over trillions of tokens; compute-optimal scaling laws (Chinchilla-style) balance model parameters \(N\) and training tokens \(D\) under fixed compute \(C \approx 6ND\), while inference-heavy deployments often overtrain smaller models past compute-optimal ratios.
- **Stage 2 — Instruction Tuning / SFT:** Fine-tunes on `(prompt, response)` pairs, computing cross-entropy loss **only on assistant response tokens** (masking prompt tokens with `ignore_index=-100`). Dataset quality and deduplication outweigh sheer volume.
- **Stage 3 — Preference Optimization (RLHF / RLAIF / DPO):** Uses preference triples \((x, y_w, y_l)\) (prompt, chosen, rejected).
  - **RLHF / RLAIF:** Fits a reward model \(r_\phi(x, y)\) via Bradley-Terry loss, then optimizes \(\pi_\theta\) with PPO + KL penalty \(-\beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})\) (online, expressive, complex to stabilize, vulnerable to reward hacking/overoptimization).
  - **Direct Preference Optimization (DPO):** Eliminates the explicit reward model and RL loop by minimizing:
\[
\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right].
\]
- **No universal winner:** Neither DPO nor online RLHF/PPO universally dominates; DPO is simpler and cheaper offline, while online RL methods adapt better when policy distribution shifts far from static preference datasets.

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) verifying the DPO objective decreases as the chosen-over-rejected log-ratio margin improves and computes finite gradients:

```python
import os
import torch
import torch.nn.functional as F

device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))

def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1):
    margin = beta * ((pi_w - ref_w) - (pi_l - ref_l))
    return -F.logsigmoid(margin).mean()

ref_w = torch.tensor([-10.0, -8.0], device=device)
ref_l = torch.tensor([-10.0, -8.0], device=device)

# Case 1: policy prefers chosen over rejected (lower loss)
pi_w_good = torch.tensor([-7.0, -5.0], device=device, requires_grad=True)
pi_l_good = torch.tensor([-12.0, -11.0], device=device, requires_grad=True)
loss_good = dpo_loss(pi_w_good, pi_l_good, ref_w, ref_l, beta=0.1)

# Case 2: policy prefers rejected over chosen (higher loss)
pi_w_bad = torch.tensor([-12.0, -11.0], device=device)
pi_l_bad = torch.tensor([-7.0, -5.0], device=device)
loss_bad = dpo_loss(pi_w_bad, pi_l_bad, ref_w, ref_l, beta=0.1)

assert float(loss_good.item()) < float(loss_bad.item())
loss_good.backward()
assert float(pi_w_good.grad.mean()) < 0.0 and float(pi_l_good.grad.mean()) > 0.0
```

## Validation

Evaluate models both before and after SFT/DPO on held-out capability, instruction-following, safety, and contamination-checked benchmarks to verify improvements without regression.

## References

- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) — arXiv:2305.18290 (NeurIPS 2023); accessed 2026-12-22.

## Related knowledge entries

- `llm-architecture-scaling`
- `llm-peft-lora`
- `rl-policy-gradients-ppo`
- `nlp-evaluation-leakage`
