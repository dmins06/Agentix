---
{
  "id": "math-gradient-optimizers",
  "title": "Gradient descent, momentum, RMSProp, Adam and AdamW",
  "domain": "mathematics",
  "subdomain": "Optimization",
  "tags": [
    "optimization",
    "sgd",
    "momentum",
    "rmsprop",
    "adam",
    "adamw"
  ],
  "aliases": [
    "gradient descent",
    "mini batch gradient descent",
    "AdamW"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Gradients and objective functions"
  ],
  "related_entries": [
    "math-calculus-backprop",
    "dl-pytorch-cnn"
  ],
  "technology_versions": {
    "numpy": [
      "2.5.1"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-20",
  "sources": [
    {
      "title": "PyTorch SGD \u2014 algorithm and momentum note",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.optim.SGD.html",
      "version": "2.9",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "SGD, momentum convention and learning-rate placement."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "PyTorch RMSprop \u2014 algorithm and epsilon note",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.optim.RMSprop.html",
      "version": "2.9",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Squared-gradient accumulator and epsilon outside square root."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "PyTorch AdamW \u2014 algorithm",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.optim.AdamW.html",
      "version": "2.9",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Moment bias correction and decoupled parameter decay."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    }
  ],
  "environment": [
    "CPython 3.13.15; CPU; float64 unless specified",
    "NumPy 2.5.1"
  ],
  "verification_notes": "Named source sections checked on 2026-12-20. The repository-authored Python example passed tests/numerical/test_foundation.py in the recorded environment. This is representative validation, not proof of every claim. Documentation and runtime versions differ; no compatibility matrix or end-to-end task claim.",
  "promotion_approval": "User Phase 2.3 brief explicitly requests a source-verified foundation in batches A\u2013G."
}
---

# Gradient descent, momentum, RMSProp, Adam and AdamW

## Summary

Gradient descent uses loss derivatives to update parameters. Momentum smooths updates; RMSProp and Adam adapt coordinate scales. AdamW separates weight decay from adaptive gradient statistics. Select learning rate and decay by validation, not by assuming one optimizer always wins.

## Definition and notation

Let \(\theta_t\) be parameters after step \(t\), \(f\) the objective, \(g_t\) the gradient at \(\theta_{t-1}\), \(\eta>0\) the learning rate, \(\epsilon>0\) a denominator stabilizer, and \(\lambda\ge0\) decay. Accumulators \(m_t,v_t\) start at zero. Decay factors \(\beta_1,\beta_2\) lie in \([0,1)\); squares, square roots and division below act coordinatewise.

## Formula and mechanism

Full-batch descent uses \(\theta_t=\theta_{t-1}-\eta\nabla f(\theta_{t-1})\). SGD uses one sampled example; minibatch descent averages a sampled subset. Uniform sampling gives an unbiased gradient of the empirical average, though its variance depends on batch construction.

Momentum can use \(m_t=\beta_1m_{t-1}+g_t\) and update by \(-\eta m_t\). Uncentered RMSProp uses \(v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2\), then \(-\eta g_t/(\sqrt{v_t}+\epsilon)\). Framework conventions differ.

For Adam, use
\[
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
\hat m_t=\frac{m_t}{1-\beta_1^t},\quad
\hat v_t=\frac{v_t}{1-\beta_2^t},\quad
\theta_t=\theta_{t-1}-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
\]
AdamW additionally subtracts \(\eta\lambda\theta_{t-1}\), without putting decay into the moment estimates. Adding an L2-penalty gradient to Adam is generally different. AdamW is a candidate when adaptive updates and independently controlled parameter shrinkage suit the training setup; benchmark against SGD under comparable tuning effort.

## Numerical example and implementation

The toy objective is \(f(\theta)=\|\theta-c\|^2/2\), where \(c\) is the known optimum. Its error after a plain descent step multiplies by \(1-\eta\), so convergence requires \(0<\eta<2\). This is a property of this quadratic, not a universal rate interval.

```python
import numpy as np
c = np.array([1., -2.]); theta = np.array([6., 4.])
losses = []
for _ in range(100):
    losses.append(0.5*np.sum((theta-c)**2))
    theta -= 0.2*(theta-c)
np.testing.assert_allclose(theta, c, atol=2e-9)
assert np.all(np.diff(losses) <= 0)
# First AdamW step, checked against its bias-corrected closed form.
x = np.array([2., -3.]); g = np.array([4., -2.])
m = 0.1*g; v = 0.001*g*g; eta = 0.01; decay = 0.1; eps = 1e-8
updated = (1-eta*decay)*x - eta*(m/0.1)/(np.sqrt(v/0.001)+eps)
expected = (1-eta*decay)*x - eta*g/(np.abs(g)+eps)
np.testing.assert_allclose(updated, expected, atol=1e-12)
```

## Mistakes and limitations

A decreasing training objective does not establish generalization. Diagnose nonfinite losses, gradient magnitudes, preprocessing and batch reduction before changing algorithms. Excessive rates can diverge; tiny rates can stall. Schedules, clipping and warmup are task choices, not convergence guarantees for nonconvex neural networks. Optimizer state must accompany parameters for faithful training resumption.

## Evaluation and validation

Checks cover convergence to an analytical quadratic optimum and a first-step AdamW identity. No PyTorch optimizer, neural training, general convergence guarantee or optimizer superiority was tested.

## References

- [PyTorch SGD — algorithm and momentum note](https://docs.pytorch.org/docs/2.9/generated/torch.optim.SGD.html) — 2.9; checked 2026-12-20. SGD, momentum convention and learning-rate placement.
- [PyTorch RMSprop — algorithm and epsilon note](https://docs.pytorch.org/docs/2.9/generated/torch.optim.RMSprop.html) — 2.9; checked 2026-12-20. Squared-gradient accumulator and epsilon outside square root.
- [PyTorch AdamW — algorithm](https://docs.pytorch.org/docs/2.9/generated/torch.optim.AdamW.html) — 2.9; checked 2026-12-20. Moment bias correction and decoupled parameter decay.

## Related knowledge

`math-calculus-backprop`, `dl-pytorch-cnn`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
