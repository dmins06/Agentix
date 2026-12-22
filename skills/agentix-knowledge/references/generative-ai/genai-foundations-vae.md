---
{
  "id": "genai-foundations-vae",
  "title": "Generative modeling foundations, Autoencoders and Variational Autoencoders",
  "domain": "generative-ai",
  "subdomain": "Generative modeling and VAEs",
  "tags": [
    "generative-ai",
    "vae",
    "elbo",
    "reparameterization",
    "latent-space",
    "posterior-collapse"
  ],
  "aliases": [
    "VAE vs GAN",
    "Evidence Lower Bound ELBO",
    "Beta-VAE Conditional VAE",
    "generative vs discriminative"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "dl-autoencoders",
    "math-information-theory",
    "stats-probability"
  ],
  "related_entries": [
    "dl-autoencoders",
    "math-information-theory",
    "genai-gans",
    "genai-diffusion"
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
      "title": "Auto-Encoding Variational Bayes",
      "url": "https://arxiv.org/abs/1312.6114",
      "version": "arXiv:1312.6114 (ICLR 2014)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Variational inference via ELBO maximization, Gaussian KL closed form and the reparameterization trick z = mu + sigma * eps."
      ],
      "reuse": "Original summary and local PyTorch example; no paper redistributed."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.9.1+cu128 / CUDA 12.8; synthetic tensors."
  ],
  "verification_notes": "Source verified 2026-12-22. Representative VAE forward pass, reparameterization gradient flow, exact Gaussian KL / ELBO components, and latent interpolation executed on CPU and CUDA.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# Generative modeling foundations, Autoencoders and Variational Autoencoders

## Summary

Model data distributions \(p(x)\) explicitly or implicitly via latent-variable generative models, training Variational Autoencoders (VAEs) by maximizing the Evidence Lower Bound (ELBO) with the reparameterization trick to balance reconstruction fidelity against latent regularity.

## Definition and mathematical foundations

- **Generative vs discriminative:** Discriminative models learn \(p(y \mid x)\); generative models learn \(p(x)\) or \(p(x, y)\) (or conditional \(p(x \mid c)\)) to sample novel data. Explicit models define tractable/approximate densities (autoregressive, VAEs, diffusion); implicit models sample directly without a tractable density (GANs).
- **Autoencoders:** Deterministic encoder-decoder pairs minimize reconstruction loss (denoising AEs reconstruct clean inputs from corrupted inputs; sparse AEs penalize hidden activations), but their unregularized latent space contains "holes" unsuitable for random sampling.
- **Variational Autoencoder (VAE) & ELBO:** Introduces approximate posterior \(q_\phi(z \mid x)\) and prior \(p(z) = \mathcal{N}(0, I)\), maximizing the **Evidence Lower Bound**:
\[
\log p_\theta(x) \ge \mathcal{L}_{\text{ELBO}}(\theta, \phi; x) = \mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)] - \beta\, D_{\text{KL}}\!\big(q_\phi(z \mid x) \,\|\, p(z)\big),
\]
where \(\beta = 1\) gives standard VAE and \(\beta > 1\) (\(\beta\)-VAE) encourages disentangled latents at the cost of blurrier reconstructions. Conditional VAE (CVAE) conditions both encoder and decoder on label \(c\).
- **Reparameterization trick:** Writing \(z = \mu_\phi(x) + \sigma_\phi(x) \odot \varepsilon\) with \(\varepsilon \sim \mathcal{N}(0, I)\) moves stochasticity out of the differentiation path so \(\nabla_\phi \mathcal{L}_{\text{ELBO}}\) flows cleanly via backpropagation. For diagonal Gaussians:
\[
D_{\text{KL}}(\mathcal{N}(\mu, \operatorname{diag}(\sigma^2)) \,\|\, \mathcal{N}(0, I)) = -\frac{1}{2} \sum_{j=1}^{d} \big(1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2\big) \ge 0.
\]

## Mechanism, failure modes and trade-offs

- **VAE vs GAN vs Diffusion:** VAEs offer stable optimization, explicit likelihood bounds, and smooth latent interpolation, but pixel-wise L2/BCE reconstruction losses tend to produce blurrier samples than GANs or diffusion models (`genai-gans`, `genai-diffusion`).
- **Posterior collapse:** When a powerful autoregressive decoder ignores \(z\), \(q_\phi(z \mid x) \to p(z)\) and \(D_{\text{KL}} \to 0\); mitigate with KL warmup (annealing) or free-bits thresholds.

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) verifying VAE reparameterization gradient flow, exact non-negative KL divergence, ELBO loss, and smooth latent interpolation (mathematical check only; does not evaluate visual sample quality):

```python
import os
import torch
from torch import nn

torch.manual_seed(7)
device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))

class MiniVAE(nn.Module):
    def __init__(self, d_in=12, d_z=4):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 16), nn.ReLU())
        self.mu, self.logvar = nn.Linear(16, d_z), nn.Linear(16, d_z)
        self.dec = nn.Sequential(nn.Linear(d_z, 16), nn.ReLU(), nn.Linear(16, d_in))

    def forward(self, x):
        h = self.enc(x)
        mu, logvar = self.mu(h), self.logvar(h)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)  # reparameterization trick
        return self.dec(z), mu, logvar, z

vae = MiniVAE().to(device)
x = torch.randn(8, 12, device=device)
recon, mu, logvar, z = vae(x)
recon_loss = nn.functional.mse_loss(recon, x, reduction="mean")
kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
loss = recon_loss + kl
loss.backward()

assert recon.shape == x.shape and z.shape == (8, 4)
assert float(kl.item()) >= -1e-6 and torch.isfinite(loss)
assert all(p.grad is not None for p in vae.parameters())

# Latent interpolation between two codes
with torch.inference_mode():
    z_mid = 0.5 * z[0:1] + 0.5 * z[1:2]
    x_mid = vae.dec(z_mid)
assert x_mid.shape == (1, 12) and torch.isfinite(x_mid).all()
```

## Validation

Assert non-negative Gaussian KL, zero KL when \(\mu=0, \log\sigma^2=0\), gradient flow into `mu` and `logvar`, and monitor separate reconstruction vs KL curves to catch posterior collapse.

## References

- [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) — arXiv:1312.6114 (ICLR 2014); accessed 2026-12-22.

## Related knowledge entries

- `dl-autoencoders`
- `math-information-theory`
- `genai-gans`
- `genai-diffusion`
