---
{
  "id": "dl-autoencoders",
  "title": "Autoencoders and Variational Autoencoders",
  "domain": "deep-learning",
  "subdomain": "Autoencoders",
  "tags": [
    "autoencoder",
    "vae",
    "latent-variables",
    "reparameterization"
  ],
  "aliases": [
    "VAE",
    "variational autoencoder",
    "autoencoder"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-information-theory",
    "stats-bayesian",
    "dl-mlp-backprop"
  ],
  "related_entries": [
    "math-information-theory",
    "stats-bayesian",
    "dl-mlp-backprop"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ],
    "scipy": [
      "1.18.0"
    ],
    "pytorch": [
      "2.9.1+cu128"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "Auto-Encoding Variational Bayes — Sections 2.2, 2.4, 3 and Gaussian case",
      "url": "https://arxiv.org/html/1312.6114",
      "version": "arXiv:1312.6114v11 (2022-12-10)",
      "accessed_at": "2026-12-21",
      "kind": "original-research-preprint",
      "claims": [
        "Variational lower bound, reparameterization and diagonal Gaussian KL."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    },
    {
      "title": "Probability distributions - torch.distributions — PyTorch 2.9 documentation — Pathwise derivative; Normal; KL divergence",
      "url": "https://docs.pytorch.org/docs/2.9/distributions.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Differentiable sampling and distribution KL API."
      ],
      "reuse": "Original explanation and examples; no source documentation mirrored."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.9.1+cu128 / CUDA 12.8; synthetic local data; no dataset downloads."
  ],
  "verification_notes": "Listed source sections manually reviewed; authored example assertions passed separately on CPU and CUDA. Representative behavior only; no cross-device bitwise, universal correctness or human acceptance claim.",
  "promotion_approval": "User Phase 2.4 brief authorizes scoped reviewed entries; human acceptance remains pending."
}
---

# Autoencoders and Variational Autoencoders

## Summary

Distinguish deterministic reconstruction from probabilistic latent modeling, with a reparameterized Gaussian encoder and explicit loss reductions.

## Problem, notation and mechanism

A deterministic autoencoder maps observation x through an encoder z and decoder \(\hat x\), optimizing a reconstruction loss. A narrow bottleneck or regularization discourages a trivial identity, but does not guarantee a useful representation.

A VAE uses encoder distribution \(q_\phi(z\mid x)\), prior \(p(z)\) and decoder likelihood \(p_\theta(x\mid z)\). Maximizing the evidence lower bound balances expected log likelihood against \(D_{KL}(q_\phi\|p)\). For a diagonal Gaussian encoder with mean \(\mu\), log variance \(\ell\), and standard normal prior, KL is \(\frac12\sum_j(\mu_j^2+e^{\ell_j}-1-\ell_j)\). Reparameterization sets \(z=\mu+e^{\ell/2}\odot\epsilon\), with standard normal noise \(\epsilon\), allowing a pathwise gradient.

## Implementation and decision guidance

Choose a likelihood appropriate to the observations, then reduce reconstruction and KL consistently per example before averaging a batch. Use stable logits losses for binary observations. The fixture compares the diagonal KL formula with torch.distributions and verifies a finite encoder gradient through a sampled latent and decoder. It checks a zero-KL special case; it does not train a useful generative model.

## Numerical example

The assertions state the expected behavior of this small fixture (CPU by default; AGENTIX_DEVICE=cuda selects CUDA); they are not a general performance benchmark.

```python
import os
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(17)
device=torch.device(os.environ.get("AGENTIX_DEVICE","cpu"))
from torch.distributions import Normal,kl_divergence
mu=torch.tensor([[.2,-.3]],device=device,requires_grad=True)
logvar=torch.tensor([[.1,-.2]],device=device,requires_grad=True)
std=(.5*logvar).exp();z=mu+std*torch.randn_like(std)
kl=.5*(mu.square()+logvar.exp()-1-logvar).sum(-1)
reference=kl_divergence(Normal(mu,std),Normal(torch.zeros_like(mu),torch.ones_like(std))).sum(-1)
torch.testing.assert_close(kl,reference,rtol=1e-5,atol=1e-6)
decoder=nn.Linear(2,3).to(device)
loss=F.binary_cross_entropy_with_logits(decoder(z),torch.ones(1,3,device=device))+kl.mean()
loss.backward();assert torch.isfinite(mu.grad).all() and torch.isfinite(logvar.grad).all()
zero=torch.zeros(1,2,device=device)
assert (.5*(zero.square()+zero.exp()-1-zero).sum()).item()==0.
```

## Common mistakes, failure modes and limitations

Confusing variance with standard deviation, mixing sum and mean reductions, or detaching the sampled latent changes learning. A powerful decoder can ignore the latent (posterior collapse). Reconstruction error is not a calibrated anomaly probability, and interpolated latent samples do not establish data fidelity.

## Evaluation and validation

Source review covers the claims mapped in metadata. The executable example checks the stated identities or behaviors with explicit numerical tolerances where needed. Passing this fixture does not validate every dataset, theorem, hardware backend or training configuration. Documentation versions and executed package versions are recorded separately.

## References

- [Auto-Encoding Variational Bayes — Sections 2.2, 2.4, 3 and Gaussian case](https://arxiv.org/html/1312.6114) — arXiv:1312.6114v11 (2022-12-10); accessed 2026-12-21.
- [Probability distributions - torch.distributions — PyTorch 2.9 documentation — Pathwise derivative; Normal; KL divergence](https://docs.pytorch.org/docs/2.9/distributions.html) — 2.9 documentation; accessed 2026-12-21.
