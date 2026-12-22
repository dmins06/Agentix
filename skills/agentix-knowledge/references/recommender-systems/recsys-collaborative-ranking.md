---
{
  "id": "recsys-collaborative-ranking",
  "title": "Recommender systems: collaborative filtering, matrix factorization, and ranking metrics",
  "domain": "recommender-systems",
  "subdomain": "Collaborative filtering and top-K ranking",
  "tags": [
    "recommender-systems",
    "collaborative-filtering",
    "matrix-factorization",
    "bpr",
    "ndcg"
  ],
  "aliases": [
    "alternating least squares",
    "implicit feedback ranking",
    "Bayesian Personalized Ranking"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-svd-pca",
    "linear algebra and ridge regression",
    "ranking evaluation and leakage hygiene"
  ],
  "related_entries": [
    "math-svd-pca",
    "graph-ml-foundations",
    "multimodal-alignment-fusion",
    "ml-leakage-pipelines"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Matrix Factorization Techniques for Recommender Systems",
      "url": "https://datajobs.com/data-science-repo/Recommender-Systems-%5BNetflix%5D.pdf",
      "version": "IEEE Computer 42(8), 2009",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Formulates latent factor matrix factorization with user/item biases, L2 regularization, and alternating least squares (ALS) optimization."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "BPR: Bayesian Personalized Ranking from Implicit Feedback",
      "url": "https://arxiv.org/abs/1205.2618",
      "version": "arXiv:1205.2618v1 (UAI 2009)",
      "accessed_at": "2026-12-22",
      "kind": "original-research-preprint",
      "claims": [
        "Defines the pairwise BPR-OPT criterion maximizing log-sigmoid preference margin between observed positive and unobserved negative items."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 with NumPy 2.5.1; synthetic user-item interaction matrix; no external recommendation libraries required."
  ],
  "verification_notes": "Both primary references verified HTTP 200 on 2026-12-22. NumPy ALS matrix factorization, BPR pairwise SGD step, and Recall@K / HitRate@K / MRR / nDCG@K metrics executed and asserted on CPU.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Recommender systems: collaborative filtering, matrix factorization, and ranking metrics

## Summary

Recommender systems match users to relevant items using content attributes or collaborative interaction histories, turning sparse explicit ratings or implicit feedback into top-K ranked lists via matrix factorization, ALS, SVD, and BPR pairwise ranking while addressing cold-start, popularity bias, and ranking evaluation with Recall@K, HitRate@K, MRR, and nDCG@K.

## Definition

Given user set $\mathcal{U}$ ($|\mathcal{U}| = m$) and item set $\mathcal{I}$ ($|\mathcal{I}| = n$), observed interactions form a sparse matrix $R \in \mathbb{R}^{m \times n}$. **Content-based filtering** predicts relevance from item metadata and user profiles; **collaborative filtering** infers preferences from shared user-item interaction patterns. **Explicit feedback** records signed preference (e.g., 1-5 star ratings), whereas **implicit feedback** records positive-only engagement (clicks, views, purchases) where missing entries mix true disinterest with unexposed items.

## Mathematical foundations

- **Regularized matrix factorization with biases**: Approximate rating $\hat{r}_{ui} = \mu + b_u + b_i + p_u^\top q_i$ where $\mu$ is the global mean, $b_u, b_i$ are user/item biases, and $p_u, q_i \in \mathbb{R}^k$ are latent factors. Over observed pairs $\Omega$:

  $$\min_{P,Q,b} \sum_{(u,i)\in\Omega} \left(r_{ui} - \mu - b_u - b_i - p_u^\top q_i\right)^2 + \lambda\left(\|p_u\|_2^2 + \|q_i\|_2^2 + b_u^2 + b_i^2\right)$$

- **Alternating Least Squares (ALS)**: Holding $Q$ fixed makes the loss quadratic in each $p_u$, giving a closed-form ridge solution (and vice versa for $q_i$). For implicit feedback, define preference $p_{ui} = \mathbb{I}[r_{ui} > 0]$ and confidence $c_{ui} = 1 + \alpha r_{ui}$, solving:

  $$x_u = \left(Y^\top C^u Y + \lambda I\right)^{-1} Y^\top C^u p^u$$

  where $Y^\top C^u Y = Y^\top Y + Y^\top (C^u - I) Y$ exploits sparsity because $(C^u - I)$ is nonzero only on user $u$'s observed items.

- **Bayesian Personalized Ranking (BPR)**: Given triplet $(u, i, j) \in D_S$ where user $u$ interacted with $i$ but not $j$, define $\hat{x}_{uij} = p_u^\top q_i - p_u^\top q_j$ and maximize the regularized log-posterior:

  $$\mathcal{L}_{\mathrm{BPR}} = \sum_{(u,i,j)\in D_S} \ln \sigma(\hat{x}_{uij}) - \lambda_\Theta \|\Theta\|_2^2$$

  where $\sigma(z) = (1 + e^{-z})^{-1}$. Optimizing BPR directly targets pairwise AUC ranking rather than pointwise rating RMSE.

- **Top-K ranking metrics**: For user $u$ with held-out relevant set $\mathcal{T}_u$ and top-$K$ predictions $\hat{\mathcal{L}}_u^K$:
  - $\operatorname{HitRate@K} = \mathbb{I}[|\hat{\mathcal{L}}_u^K \cap \mathcal{T}_u| > 0]$
  - $\operatorname{Recall@K} = \frac{|\hat{\mathcal{L}}_u^K \cap \mathcal{T}_u|}{|\mathcal{T}_u|}$
  - $\operatorname{MRR} = \frac{1}{\mathrm{rank}_u}$ (reciprocal rank of the first relevant item; $0$ if absent)
  - $\operatorname{DCG@K} = \sum_{r=1}^{K} \frac{\mathrm{rel}_{u,r}}{\log_2(r + 1)}$, normalized by the ideal $\operatorname{IDCG@K}$ to form $\operatorname{nDCG@K} \in [0, 1]$.

## Mechanism

Two-stage production recommenders separate **candidate generation** (cheap inner-product retrieval or graph walks narrowing millions of items to hundreds) from **ranking** (feature-rich gradient-boosted or neural scorers optimizing calibrated engagement). Truncated **SVD** yields the best rank-$k$ Frobenius approximation on dense imputed matrices, whereas weighted ALS and BPR explicitly model missing-not-at-random implicit observations.

**Cold-start** users or items lack rows/columns in $\Omega$, causing collaborative factors to shrink to zero; mitigate via hybrid content embeddings, popularity/editorial priors, or exploration bandits. **Popularity bias** arises when exposure concentrates on head items, amplifying rich-get-richer feedback loops; diagnose via catalog coverage, long-tail recall, and inverse propensity weighting.

## When to use

- Sparse user-item interactions exhibit strong co-consumption structure suitable for latent-factor or pairwise-ranking retrieval.
- Optimizing top-$K$ ordered slates where ranking position matters more than exact scalar rating prediction.
- Pairing offline collaborative retrieval with contextual rerankers in multi-stage serving pipelines.

## When not to use

- Every interaction is strictly new-user/new-item with zero collaborative overlap (prefer content-based or two-tower metadata encoders).
- Predicting exact business outcomes (conversion probability or revenue) solely from uncalibrated dot products without downstream calibration or causal uplift modeling.
- Tiny catalogs where curated rules or simple co-occurrence counts outperform latent factors with lower maintenance cost.

## Implementation

The NumPy script below generates a synthetic block-structured implicit feedback matrix (3 latent user/item segments), splits out one held-out item per user, fits implicit ALS and a BPR pairwise update pass, and evaluates `HitRate@K`, `Recall@K`, `MRR`, and `nDCG@K` against a popularity baseline.

```python
import numpy as np


def make_synthetic_interactions(n_users: int = 36, n_items: int = 24, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_groups = 3
    u_grp = np.arange(n_users) % n_groups
    i_grp = np.arange(n_items) % n_groups
    prob = np.where(u_grp[:, None] == i_grp[None, :], 0.65, 0.04)
    return (rng.random((n_users, n_items)) < prob).astype(float)


def fit_implicit_als(r: np.ndarray, k: int = 4, alpha: float = 20.0, reg: float = 1.0, n_iters: int = 12, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    m, n = r.shape
    u_mat = rng.normal(scale=0.1, size=(m, k))
    v_mat = rng.normal(scale=0.1, size=(n, k))
    eye_k = np.eye(k) * reg
    for _ in range(n_iters):
        vt_v = v_mat.T @ v_mat
        for u in range(m):
            pos = np.where(r[u] > 0)[0]
            if len(pos) == 0:
                u_mat[u] = 0.0
                continue
            c_minus_i = alpha * r[u, pos]
            v_pos = v_mat[pos]
            a = vt_v + (v_pos.T * c_minus_i) @ v_pos + eye_k
            b = v_pos.T @ (1.0 + c_minus_i)
            u_mat[u] = np.linalg.solve(a, b)
        ut_u = u_mat.T @ u_mat
        for i in range(n):
            pos = np.where(r[:, i] > 0)[0]
            if len(pos) == 0:
                v_mat[i] = 0.0
                continue
            c_minus_i = alpha * r[pos, i]
            u_pos = u_mat[pos]
            a = ut_u + (u_pos.T * c_minus_i) @ u_pos + eye_k
            b = u_pos.T @ (1.0 + c_minus_i)
            v_mat[i] = np.linalg.solve(a, b)
    return u_mat, v_mat


def fit_bpr_sgd(r: np.ndarray, k: int = 4, lr: float = 0.08, reg: float = 0.02, steps: int = 2500, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    m, n = r.shape
    u_mat = rng.normal(scale=0.1, size=(m, k))
    v_mat = rng.normal(scale=0.1, size=(n, k))
    pos_items = [np.where(r[u] > 0)[0] for u in range(m)]
    neg_items = [np.where(r[u] == 0)[0] for u in range(m)]
    valid_users = [u for u in range(m) if len(pos_items[u]) > 0 and len(neg_items[u]) > 0]
    for _ in range(steps):
        u = valid_users[rng.integers(len(valid_users))]
        i = pos_items[u][rng.integers(len(pos_items[u]))]
        j = neg_items[u][rng.integers(len(neg_items[u]))]
        x_uij = float(u_mat[u] @ (v_mat[i] - v_mat[j]))
        grad = 1.0 / (1.0 + np.exp(np.clip(x_uij, -20.0, 20.0)))
        u_old = u_mat[u].copy()
        u_mat[u] += lr * (grad * (v_mat[i] - v_mat[j]) - reg * u_old)
        v_mat[i] += lr * (grad * u_old - reg * v_mat[i])
        v_mat[j] += lr * (-grad * u_old - reg * v_mat[j])
    return u_mat, v_mat


def eval_ranking(scores: np.ndarray, train_r: np.ndarray, test_items: dict[int, list[int]], k: int = 5) -> dict[str, float]:
    hits, recalls, mrrs, ndcgs = [], [], [], []
    for u, rel in test_items.items():
        rel_set = set(rel)
        s = scores[u].copy()
        s[train_r[u] > 0] = -np.inf  # exclude already-seen items
        topk = np.argsort(-s)[:k]
        hit_flags = [1.0 if item in rel_set else 0.0 for item in topk]
        hits.append(1.0 if sum(hit_flags) > 0 else 0.0)
        recalls.append(sum(hit_flags) / len(rel_set))
        rr = next((1.0 / (idx + 1) for idx, f in enumerate(hit_flags) if f > 0), 0.0)
        mrrs.append(rr)
        dcg = sum(f / np.log2(idx + 2) for idx, f in enumerate(hit_flags))
        idcg = sum(1.0 / np.log2(idx + 2) for idx in range(min(len(rel_set), k)))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    return {
        "HitRate@K": float(np.mean(hits)),
        "Recall@K": float(np.mean(recalls)),
        "MRR": float(np.mean(mrrs)),
        "nDCG@K": float(np.mean(ndcgs)),
    }


r_full = make_synthetic_interactions()
rng = np.random.default_rng(9)
r_train = r_full.copy()
test_items: dict[int, list[int]] = {}
for u in range(r_full.shape[0]):
    pos = np.where(r_full[u] > 0)[0]
    hold = int(rng.choice(pos))
    r_train[u, hold] = 0.0
    test_items[u] = [hold]

u_als, v_als = fit_implicit_als(r_train)
u_bpr, v_bpr = fit_bpr_sgd(r_train)
pop_scores = np.tile(r_train.sum(axis=0), (r_train.shape[0], 1))

m_als = eval_ranking(u_als @ v_als.T, r_train, test_items, k=5)
m_bpr = eval_ranking(u_bpr @ v_bpr.T, r_train, test_items, k=5)
m_pop = eval_ranking(pop_scores, r_train, test_items, k=5)

assert m_als["nDCG@K"] > m_pop["nDCG@K"]
assert m_bpr["nDCG@K"] > m_pop["nDCG@K"]
print(
    f"ALS(HR@5={m_als['HitRate@K']:.2f}, MRR={m_als['MRR']:.2f}, nDCG@5={m_als['nDCG@K']:.2f}) "
    f"BPR(nDCG@5={m_bpr['nDCG@K']:.2f}) Pop(nDCG@5={m_pop['nDCG@K']:.2f})"
)
```

## Best practices

- Evaluate against simple baselines first (global popularity, item-item cosine similarity) using identical temporal splits.
- Mask already-consumed training items when computing top-$K$ rankings for discovery tasks, unless repeat-purchase recommendation is explicitly intended.
- Track both accuracy (`Recall@K`, `nDCG@K`) and beyond-accuracy diagnostics (catalog coverage, novelty/tail exposure, intra-list diversity).
- Use hard or popularity-debiased negative sampling in BPR rather than purely uniform sampling if head items dominate false positives.

## Common mistakes

- **Optimizing RMSE for top-K implicit ranking**: Rating-error metrics penalize tail errors identically to rank-1 swaps and ignore unobserved items entirely.
- **Random interaction splits on timestamped logs**: Leaking future interactions into training inflates offline metrics and fails to capture drift or catalog churn.
- **Reporting sampled metrics without caveat**: Ranking 1 positive against 99 random negatives exaggerates `nDCG@K` relative to full-catalog ranking.
- **Ignoring exposure bias**: Treating unshown items as negative feedback suppresses novel or niche items permanently.

## Evaluation and validation

- Offline ranking must use leave-last-out or sliding-window temporal splits, checking `Recall@K`, `HitRate@K`, `MRR`, and `nDCG@K` across multiple $K$ values (e.g., 5, 10, 20).
- Slice metrics by user activity bucket (cold, light, heavy) and item popularity quantile to expose hidden regressions on minority segments.
- Validate true incremental lift via online A/B testing or interleaved ranking before full rollout.

## Computational considerations

- Implicit ALS solves $m + n$ linear systems of size $k \times k$ per iteration, costing $O((|\Omega| k^2 + (m+n) k^3))$ per epoch and parallelizing trivially across users and items.
- BPR SGD takes $O(k)$ per sampled triplet, scaling cleanly with sparse interactions when negative sampling is fast.
- Serving full-catalog dot products for $n > 10^6$ items benefits from approximate nearest-neighbor indexing (e.g., HNSW, IVF) over normalized item vectors.

## References

- [Matrix Factorization Techniques for Recommender Systems (Koren, Bell, & Volinsky, 2009)](https://datajobs.com/data-science-repo/Recommender-Systems-%5BNetflix%5D.pdf) — IEEE Computer 42(8), 2009; accessed 2026-12-22.
- [BPR: Bayesian Personalized Ranking from Implicit Feedback (Rendle et al., 2009)](https://arxiv.org/abs/1205.2618) — arXiv:1205.2618v1 (UAI 2009); accessed 2026-12-22.

## Related entries

- `math-svd-pca`
- `graph-ml-foundations`
- `multimodal-alignment-fusion`
- `ml-leakage-pipelines`
