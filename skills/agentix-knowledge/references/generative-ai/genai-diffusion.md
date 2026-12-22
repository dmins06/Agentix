---
{
  "id": "genai-diffusion",
  "title": "Diffusion models: noise schedules, DDPM, DDIM, Latent Diffusion and CFG",
  "domain": "generative-ai",
  "subdomain": "Diffusion models",
  "tags": [
    "diffusion",
    "ddpm",
    "ddim",
    "latent-diffusion",
    "classifier-free-guidance",
    "noise-schedule"
  ],
  "aliases": [
    "diffusion noise schedules",
    "DDPM vs DDIM",
    "ControlNet Diffusion Transformer",
    "score-based generative modeling"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "genai-foundations-vae",
    "cv-segmentation-architectures"
  ],
  "related_entries": [
    "genai-foundations-vae",
    "genai-multimodal",
    "cv-segmentation-architectures"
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
      "title": "Denoising Diffusion Probabilistic Models",
      "url": "https://arxiv.org/abs/2006.11239",
      "version": "arXiv:2006.11239 (NeurIPS 2020)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Forward Gaussian noising schedule alpha_bar_t, closed-form sampling q(x_t|x_0) and simplified epsilon-prediction denoising objective."
      ],
      "reuse": "Original summary and local PyTorch schedule check; no paper redistributed."
    },
    {
      "title": "Denoising Diffusion Implicit Models",
      "url": "https://arxiv.org/abs/2010.02502",
      "version": "arXiv:2010.02502 (ICLR 2021)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Non-Markovian deterministic reverse sampling enabling 10-50x fewer inference steps."
      ],
      "reuse": "Original summary only; no paper redistributed."
    },
    {
      "title": "High-Resolution Image Synthesis with Latent Diffusion Models",
      "url": "https://arxiv.org/abs/2112.10752",
      "version": "arXiv:2112.10752 (CVPR 2022)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Running diffusion in a perceptual VAE latent space with cross-attention text conditioning."
      ],
      "reuse": "Original summary only; no paper redistributed."
    },
    {
      "title": "Classifier-Free Diffusion Guidance",
      "url": "https://arxiv.org/abs/2207.12598",
      "version": "arXiv:2207.12598 (NeurIPS 2021 Workshop)",
      "accessed_at": "2026-12-22",
      "kind": "original-research-preprint",
      "claims": [
        "Interpolating conditional and unconditional noise predictions at scale w to trade off fidelity vs diversity."
      ],
      "reuse": "Original summary only; no paper redistributed."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.9.1+cu128 / CUDA 12.8; synthetic 1D/2D tensors."
  ],
  "verification_notes": "Sources verified 2026-12-22. Representative DDPM linear beta schedule, closed-form forward noising q(x_t|x_0), x_0 reconstruction identity, and CFG linear combination executed on CPU and CUDA.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# Diffusion models: noise schedules, DDPM, DDIM, Latent Diffusion and CFG

## Summary

Generate high-fidelity samples by learning to invert a gradual Gaussian noising process (DDPM / score-based modeling), accelerating inference with deterministic DDIM samplers, cutting compute via Latent Diffusion (VAE latent space + U-Net/DiT), and steering prompt adherence with Classifier-Free Guidance.

## Definition and mathematical foundations

- **Forward diffusion \(q(x_t \mid x_0)\):** With variance schedule \(0 < \beta_1 < \dots < \beta_T < 1\), \(\alpha_t = 1 - \beta_t\), and cumulative product \(\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s\):
\[
x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, I).
\]
- **Training objective (DDPM):** A denoiser \(\varepsilon_\theta(x_t, t, c)\) (historically U-Net, increasingly Diffusion Transformer / DiT) predicts the added noise \(\varepsilon\) (or velocity \(v\)) via \(\mathcal{L} = \mathbb{E}_{t, x_0, \varepsilon}[\|\varepsilon - \varepsilon_\theta(x_t, t, c)\|_2^2]\), mathematically linked to score matching \(\nabla_{x_t} \log p(x_t) \approx -\varepsilon_\theta / \sqrt{1 - \bar{\alpha}_t}\).
- **Sampling & DDIM:** DDPM runs stochastic reverse steps over all \(T \approx 1000\) steps; **DDIM** uses a non-Markovian deterministic ODE trajectory to sample in 20–50 steps, trading off compute vs slight diversity changes.
- **Latent Diffusion & Conditioning:** Runs diffusion inside a compressed VAE latent \(z_0 = E(x_0)\) with cross-attention to text embeddings. **Classifier-Free Guidance (CFG)** combines conditional and unconditional predictions with guidance scale \(w\):
\[
\tilde{\varepsilon}_\theta(x_t, t, c) = \varepsilon_\theta(x_t, t, \varnothing) + w \big(\varepsilon_\theta(x_t, t, c) - \varepsilon_\theta(x_t, t, \varnothing)\big).
\]
- **Editing extensions:** **Img2img** starts reverse denoising from a partially noised input \(x_{t_0}\); **Inpainting** replaces unmasked regions with forward-noised originals at each step; **ControlNet** injects spatial conditions (edges, depth, pose) via zero-initialized residual branches.

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) verifying monotonic \(\bar{\alpha}_t\) decay, closed-form forward noising \(x_t\), exact \(x_0\) recovery from true \(\varepsilon\), and Classifier-Free Guidance scaling:

```python
import os
import torch

torch.manual_seed(17)
device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))

T = 100
betas = torch.linspace(1e-4, 0.02, T, device=device)
alphas = 1.0 - betas
alpha_bar = torch.cumprod(alphas, dim=0)
# Schedule invariant: alpha_bar strictly decreases in (0, 1)
assert (alpha_bar[:-1] > alpha_bar[1:]).all()
assert float(alpha_bar[0]) < 1.0 and float(alpha_bar[-1]) > 0.0

# Closed-form forward noising and exact inverse x_0 check
x0 = torch.randn(4, 3, 8, 8, device=device)
eps = torch.randn_like(x0)
t = 50
ab = alpha_bar[t]
xt = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * eps
x0_hat = (xt - torch.sqrt(1.0 - ab) * eps) / torch.sqrt(ab)
torch.testing.assert_close(x0_hat, x0, rtol=1e-5, atol=1e-5)

# Classifier-Free Guidance formula check (w=1 -> conditional; w=0 -> unconditional)
eps_uncond = torch.zeros_like(eps)
eps_cond = torch.ones_like(eps)
cfg = lambda w: eps_uncond + w * (eps_cond - eps_uncond)
torch.testing.assert_close(cfg(0.0), eps_uncond)
torch.testing.assert_close(cfg(1.0), eps_cond)
torch.testing.assert_close(cfg(7.5), torch.full_like(eps, 7.5))
```

## Best practices, common mistakes and troubleshooting

- **Excessive CFG scale (\(w \gg 10\)):** Oversaturates colors and produces high-contrast artifacts; tune \(w \in [3, 8]\) according to model family.
- **4GB VRAM constraints:** Full Stable Diffusion XL/DiT checkpoints exceed 4GB VRAM in FP32; never attempt local full fine-tuning without verifying exact weight + activation + VAE memory budgets.

## Validation

Verify schedule monotonicity, exact \(x_0 \leftrightarrow x_t\) inversion, and deterministic seeded DDIM reproducibility before evaluating FID/CLIPScore.

## References

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) — arXiv:2006.11239 (NeurIPS 2020); accessed 2026-12-22.
- [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) — arXiv:2010.02502 (ICLR 2021); accessed 2026-12-22.
- [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) — arXiv:2112.10752 (CVPR 2022); accessed 2026-12-22.
- [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) — arXiv:2207.12598 (2022); accessed 2026-12-22.

## Related knowledge entries

- `genai-foundations-vae`
- `genai-multimodal`
- `cv-segmentation-architectures`
