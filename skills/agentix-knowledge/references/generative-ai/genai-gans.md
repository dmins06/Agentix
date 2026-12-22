---
{
  "id": "genai-gans",
  "title": "Generative Adversarial Networks: minimax game, WGAN-GP, instability and mode collapse",
  "domain": "generative-ai",
  "subdomain": "Generative Adversarial Networks",
  "tags": [
    "gan",
    "wgan",
    "dcgan",
    "conditional-gan",
    "mode-collapse",
    "adversarial-training"
  ],
  "aliases": [
    "Wasserstein GAN gradient penalty",
    "generator discriminator minimax",
    "GAN training instability"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "genai-foundations-vae",
    "math-information-theory"
  ],
  "related_entries": [
    "genai-foundations-vae",
    "genai-diffusion",
    "dl-convolution"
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
      "title": "Generative Adversarial Nets",
      "url": "https://arxiv.org/abs/1406.2661",
      "version": "arXiv:1406.2661 (NeurIPS 2014)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Minimax two-player game between generator G and discriminator D, non-saturating generator loss and implicit sampling."
      ],
      "reuse": "Original summary and local PyTorch example; no paper redistributed."
    },
    {
      "title": "Wasserstein GAN",
      "url": "https://arxiv.org/abs/1701.07875",
      "version": "arXiv:1701.07875 (ICML 2017)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Earth-Mover (Wasserstein-1) critic objective providing smoother gradients and mitigating vanishing gradients/mode collapse."
      ],
      "reuse": "Original summary only; no paper redistributed."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.9.1+cu128 / CUDA 12.8; synthetic tensors."
  ],
  "verification_notes": "Sources verified 2026-12-22. Representative alternating discriminator/generator training step with detached fake samples and finite BCE-with-logits losses executed on CPU and CUDA.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# Generative Adversarial Networks: minimax game, WGAN-GP, instability and mode collapse

## Summary

Train implicit generative models via a two-player adversarial game between generator \(G\) and discriminator \(D\), using non-saturating losses, architectural stabilizers (DCGAN/cGAN), or Wasserstein critics with gradient penalty (WGAN-GP) to combat vanishing gradients, instability, and mode collapse.

## Definition and mathematical foundations

A GAN pairs generator \(G_\theta: \mathcal{Z} \to \mathcal{X}\) (mapping noise \(z \sim p(z)\) to synthetic samples) with discriminator \(D_\phi: \mathcal{X} \to (0, 1)\) solving the minimax objective:
\[
\min_\theta \max_\phi \; \mathbb{E}_{x \sim p_{\text{data}}}[\log D_\phi(x)] + \mathbb{E}_{z \sim p(z)}[\log(1 - D_\phi(G_\theta(z)))].
\]
In practice, \(G\) maximizes \(\mathbb{E}[\log D_\phi(G_\theta(z))]\) (non-saturating heuristic) because \(\log(1 - D)\) has vanishing gradients early in training when \(D\) easily rejects fake samples.

- **DCGAN / Conditional GAN (cGAN):** DCGAN stabilizes convolutional GANs with strided convs, BatchNorm, and LeakyReLU; cGAN feeds class/text condition \(c\) into both \(G(z, c)\) and \(D(x, c)\).
- **WGAN & Gradient Penalty (WGAN-GP):** Replaces the JS-divergence discriminator with a 1-Lipschitz critic \(f_w\) maximizing \(\mathbb{E}[f_w(x)] - \mathbb{E}[f_w(G(z))]\), enforced smoothly via a gradient penalty \(\lambda \mathbb{E}_{\hat{x}}[(\|\nabla_{\hat{x}} f_w(\hat{x})\|_2 - 1)^2]\) on interpolates \(\hat{x}\) instead of crude weight clipping.

## Mechanism, failure modes and evaluation

- **Training instability & mode collapse:** Because optimization seeks a saddle point (Nash equilibrium) rather than a minimum, \(G\) and \(D\) can oscillate or \(G\) can collapse onto a few high-scoring modes, ignoring data diversity.
- **Evaluation:** Loss curves alone do not track visual quality reliably; evaluate sample fidelity and diversity using **Fréchet Inception Distance (FID)** (lower is better) and precision/recall in pretrained feature space.
- **When to use / avoid:** GANs enable single-step fast inference (real-time upscaling, super-resolution), whereas Diffusion models (`genai-diffusion`) are now preferred for broad text-to-image diversity and training stability.

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) verifying a clean alternating discriminator/generator training step with `.detach()` isolating generator gradients during the discriminator update:

```python
import os
import torch
from torch import nn

torch.manual_seed(11)
device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))

G = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 8)).to(device)
D = nn.Sequential(nn.Linear(8, 16), nn.LeakyReLU(0.2), nn.Linear(16, 1)).to(device)
opt_g = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(D.parameters(), lr=1e-3, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()

real = torch.randn(8, 8, device=device)
z = torch.randn(8, 4, device=device)

# 1. Discriminator step (detach fake so G gets no grad here)
opt_d.zero_grad()
fake_det = G(z).detach()
loss_d = 0.5 * (bce(D(real), torch.ones(8, 1, device=device)) + bce(D(fake_det), torch.zeros(8, 1, device=device)))
loss_d.backward()
assert all(p.grad is None for p in G.parameters())
opt_d.step()

# 2. Non-saturating Generator step
opt_g.zero_grad()
fake = G(z)
loss_g = bce(D(fake), torch.ones(8, 1, device=device))
loss_g.backward()
assert all(p.grad is not None for p in G.parameters())
opt_g.step()
assert torch.isfinite(loss_d) and torch.isfinite(loss_g)
```

## Validation

Verify gradient isolation on `.detach()`, finite losses under `BCEWithLogitsLoss`, and monitor sample diversity across multiple random latent draws to detect mode collapse early.

## References

- [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661) — arXiv:1406.2661 (NeurIPS 2014); accessed 2026-12-22.
- [Wasserstein GAN](https://arxiv.org/abs/1701.07875) — arXiv:1701.07875 (ICML 2017); accessed 2026-12-22.

## Related knowledge entries

- `genai-foundations-vae`
- `genai-diffusion`
- `dl-convolution`
