---
{
  "id": "opt-knowledge-distillation",
  "title": "Knowledge distillation and teacher-student training",
  "domain": "model-optimization",
  "subdomain": "Knowledge Distillation",
  "tags": [
    "knowledge-distillation",
    "teacher-student",
    "temperature-scaling",
    "soft-targets",
    "kl-divergence",
    "model-compression"
  ],
  "aliases": [
    "teacher-student distillation",
    "logit distillation",
    "dark knowledge",
    "response-based distillation"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "dl-training-loops",
    "math-information-theory"
  ],
  "related_entries": [
    "opt-compression-pruning",
    "opt-quantization-calibration",
    "opt-edge-ai-deployment",
    "math-information-theory",
    "dl-training-loops"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ],
    "pytorch": [
      "2.9.1+cu128"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Distilling the Knowledge in a Neural Network",
      "url": "https://arxiv.org/abs/1503.02531",
      "version": "arXiv:1503.02531 (2015)",
      "accessed_at": "2026-12-22",
      "kind": "original-research-preprint",
      "claims": [
        "Raising softmax temperature T produces soft target probability distributions that reveal class similarity structure omitted by one-hot labels.",
        "Soft-target cross-entropy/KL gradients scale as 1/T^2 in the high-temperature limit, requiring a T^2 multiplier to keep soft and hard loss terms balanced."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU-only verification via AGENTIX_DEVICE=cpu scripts/ml_python.sh; Python 3.13.15, NumPy 2.5.1, PyTorch 2.9.1+cu128; synthetic local data; no network calls."
  ],
  "verification_notes": "Frontmatter validated against knowledge.schema.json. Source URL verified HTTP 200. Executable PyTorch CPU teacher-student example passed loss reduction, KL reduction, and T^2 gradient scaling assertions.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Knowledge distillation and teacher-student training

## Summary

Knowledge distillation trains a compact student model to mimic a larger or ensembled teacher model by matching temperature-smoothed output distributions alongside hard ground-truth labels. Because soft targets carry relative similarity information across non-target classes, a student trained with a $T^2$-scaled Kullback–Leibler divergence term often outperforms the same architecture trained solely on one-hot labels.

## Definition

Given input $x$, class label $y \in \{1, \dots, C\}$, teacher logits $z_t = f_t(x) \in \mathbb{R}^C$ (frozen in evaluation mode), and student logits $z_s = f_s(x) \in \mathbb{R}^C$ (trainable), define the temperature-scaled softmax probability distribution for temperature $T > 0$:

$$p_c(z; T) = \frac{\exp(z_c / T)}{\sum_{j=1}^{C} \exp(z_j / T)}.$$

Higher $T$ flattens the distribution so small non-target logits carry noticeable probability mass ("dark knowledge"). At $T = 1$, this reduces to the standard softmax.

## Mathematical foundations

The standard response-based distillation objective (Hinton et al., 2015) combines the hard-label cross-entropy loss with the soft-target KL divergence weighted by $\alpha \in [0, 1]$:

$$\mathcal{L}_{\text{KD}} = (1 - \alpha)\,\mathcal{L}_{\text{CE}}\!\bigl(y,\, p(z_s; 1)\bigr) + \alpha\,T^2\,D_{\text{KL}}\!\bigl(p(z_t; T) \;\|\; p(z_s; T)\bigr).$$

Since the teacher entropy $H(p(z_t; T))$ is constant with respect to student parameters, minimizing $D_{\text{KL}}(p_t \| p_s)$ has the same gradient as minimizing cross-entropy $-\sum_c p_t \log p_s$.

### Why the $T^2$ factor is required

Differentiating the soft cross-entropy term $\mathcal{L}_{\text{soft}} = -\sum_c p_{t,c}(T)\log p_{s,c}(T)$ with respect to student logit $z_{s,i}$ gives:

$$\frac{\partial \mathcal{L}_{\text{soft}}}{\partial z_{s,i}} = \frac{1}{T}\bigl(p_{s,i}(T) - p_{t,i}(T)\bigr).$$

Assuming zero-mean logits and large $T$, Taylor expanding $\exp(z/T) \approx 1 + z/T$ yields:

$$\frac{\partial \mathcal{L}_{\text{soft}}}{\partial z_{s,i}} \approx \frac{1}{T} \cdot \frac{z_{s,i} - z_{t,i}}{C T} = \frac{1}{C T^2}(z_{s,i} - z_{t,i}).$$

Because the soft gradient magnitude shrinks by $1/T^2$, multiplying the soft loss term by $T^2$ keeps soft and hard gradient magnitudes comparable as $T$ varies (typically $T \in [2, 10]$).

## Mechanism

Distillation variants differ in what teacher signal the student matches:

- **Response-based distillation**: matches final logits/probabilities ($z_t$ vs. $z_s$) using KL divergence or MSE. Works even across completely different architectures (e.g., transformer teacher to CNN/MLP student) as long as output vocabularies align.
- **Feature-based distillation**: adds intermediate alignment losses between hidden representations $h_t^{(\ell)}$ and projected student states $\phi(h_s^{(\ell')})$ (e.g., $L_2$ regression, cosine similarity, or attention maps). Requires choosing layer correspondences and lightweight projection adapters discarded after training.
- **Self-distillation**: uses a teacher with the **same** architecture as the student (often an earlier generation or an exponential moving average of weights) to improve generalization and calibration without architectural shrinking.
- **Ensemble distillation**: averages logits or probabilities from multiple diverse teachers into one fast student, eliminating multi-model serving cost.

## When to use

- You have a strong, larger teacher or ensemble whose inference latency, memory, or cost exceeds deployment limits.
- You want to train a smaller architecture from scratch or recover accuracy after pruning/quantization with richer supervision than hard one-hot labels.
- Unlabeled in-domain data is abundant: the teacher can generate soft pseudo-labels without needing human annotations (set $\alpha = 1$ on unlabeled batches).

## When not to use

- The teacher is poorly calibrated or inaccurate on the target domain—the student faithfully inherits teacher biases and systematic mistakes.
- The capacity gap between teacher and student is extreme (a tiny student cannot approximate a frontier model's decision boundaries directly; an intermediate teacher-assistant stage may be needed).
- A single direct training run of the target student already meets accuracy targets with less compute than running teacher inference over every epoch.

## Implementation

The CPU-only PyTorch snippet trains a small synthetic teacher on a 4-class problem, freezes it in `eval()` mode, runs student distillation with `F.kl_div(..., reduction="batchmean") * (T ** 2)` plus hard `F.cross_entropy`, verifies that student loss and soft KL drop cleanly, and confirms the $1/T^2$ gradient scaling identity numerically.

```python
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(123)

# Synthetic 4-class dataset with overlapping Gaussian clusters
n_samples, in_dim, n_classes = 320, 12, 4
centers = torch.randn(n_classes, in_dim) * 1.4
labels = torch.arange(n_samples) % n_classes
x_data = centers[labels] + 0.8 * torch.randn(n_samples, in_dim)

teacher = nn.Sequential(
    nn.Linear(in_dim, 64),
    nn.ReLU(),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, n_classes),
)
student = nn.Sequential(
    nn.Linear(in_dim, 16),
    nn.ReLU(),
    nn.Linear(16, n_classes),
)

# Train teacher briefly
t_opt = torch.optim.AdamW(teacher.parameters(), lr=2e-2)
teacher.train()
for _ in range(40):
    t_opt.zero_grad(set_to_none=True)
    loss_t = F.cross_entropy(teacher(x_data), labels)
    loss_t.backward()
    t_opt.step()

teacher.eval()
with torch.no_grad():
    teacher_logits = teacher(x_data)
    teacher_acc = float((teacher_logits.argmax(dim=1) == labels).float().mean().item())


def kd_loss(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 4.0,
    alpha: float = 0.7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hard_loss = F.cross_entropy(s_logits, targets)
    log_p_s = F.log_softmax(s_logits / temperature, dim=1)
    p_t = F.softmax(t_logits / temperature, dim=1)
    # PyTorch kl_div expects log-probabilities as input and probabilities as target
    soft_loss = F.kl_div(log_p_s, p_t, reduction="batchmean") * (temperature ** 2)
    total = (1.0 - alpha) * hard_loss + alpha * soft_loss
    return total, hard_loss, soft_loss


# Check T^2 gradient scaling in the high-temperature limit (zero-mean logits)
zt = torch.tensor([[0.6, -0.2, -0.1, -0.3]])
zs = torch.tensor([[0.1, 0.2, -0.4, 0.1]], requires_grad=True)
T_hi = 100.0
unscaled = F.kl_div(F.log_softmax(zs / T_hi, dim=1), F.softmax(zt / T_hi, dim=1), reduction="batchmean")
unscaled.backward()
grad_scaled = zs.grad * (T_hi ** 2)
expected_approx = (zs.detach() - zt) / zt.shape[1]
torch.testing.assert_close(grad_scaled, expected_approx, rtol=1e-2, atol=1e-3)

# Distill student from frozen cached teacher logits
T, alpha = 4.0, 0.7
s_opt = torch.optim.AdamW(student.parameters(), lr=2e-2)
student.train()
init_loss, _, init_soft = kd_loss(student(x_data), teacher_logits, labels, T, alpha)
init_loss_val, init_soft_val = float(init_loss.item()), float(init_soft.item())

for _ in range(50):
    s_opt.zero_grad(set_to_none=True)
    loss_s, _, _ = kd_loss(student(x_data), teacher_logits, labels, T, alpha)
    loss_s.backward()
    s_opt.step()

student.eval()
with torch.inference_mode():
    final_loss, _, final_soft = kd_loss(student(x_data), teacher_logits, labels, T, alpha)
    final_loss_val, final_soft_val = float(final_loss.item()), float(final_soft.item())
    student_acc = float((student(x_data).argmax(dim=1) == labels).float().mean().item())

assert final_loss_val < init_loss_val * 0.5
assert final_soft_val < init_soft_val * 0.5

print(
    f"teacher_acc={teacher_acc:.3f} student_acc={student_acc:.3f} "
    f"kd_loss={init_loss_val:.3f}->{final_loss_val:.3f} "
    f"soft_kl={init_soft_val:.3f}->{final_soft_val:.3f} t2_grad_ok=True"
)
```

## Best practices

- Keep the teacher in `eval()` mode inside `torch.no_grad()` (or precompute and cache logits to disk when data augmentation is absent) so teacher forward passes do not consume gradient memory or trigger dropout noise.
- Pass **`log_softmax`** as the first argument and **`softmax`** as the second argument to `torch.nn.functional.kl_div(..., reduction="batchmean")`.
- Use `reduction="batchmean"` rather than `"mean"` so PyTorch divides by batch size $B$ instead of $B \cdot C$, matching the mathematical definition of batch-averaged KL divergence.
- Tune $T \in [2, 10]$ and $\alpha \in [0.5, 0.9]$ on validation data; always compare against a **no-teacher baseline** of the exact same student trained for the same schedule.

## Common mistakes

- Omitting the $T^2$ multiplier on the soft KL term, causing the soft objective to contribute negligibly at high $T$.
- Reversing argument order in `F.kl_div(input, target)` or passing raw probabilities as `input`, which yields silently wrong or negative losses.
- Using `reduction="mean"` instead of `"batchmean"`, inadvertently dividing the soft loss by the number of classes $C$.
- Distilling with the teacher accidentally left in `train()` mode (injecting random BatchNorm batch updates or dropout).

## Evaluation and validation

Always evaluate three checkpoints on the same held-out test set: (1) teacher reference, (2) student trained with hard labels only, and (3) distilled student. Measure task accuracy, Expected Calibration Error (ECE) or NLL, parameter/memory reduction, and target-hardware latency speedup.

## Computational considerations

Online distillation incurs one extra teacher forward pass per training batch (no teacher backward pass). Offline logit caching eliminates repeated teacher compute when training data is static, but storing full floating-point vocab logits scales as $O(N_{\text{samples}} \cdot C)$—often requiring top-$k$ truncation for large-vocabulary language models. Deployment cost equals the student alone.

## References

- [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) — arXiv:1503.02531 (2015); accessed 2026-12-22.

## Related entries

- `opt-compression-pruning`
- `opt-quantization-calibration`
- `opt-edge-ai-deployment`
- `math-information-theory`
- `dl-training-loops`
