---
{
  "id": "graph-ml-foundations",
  "title": "Graph machine learning foundations: spectral operators, centrality, and link prediction",
  "domain": "graph-machine-learning",
  "subdomain": "Graph representation and analysis",
  "tags": [
    "graph-ml",
    "spectral-graph-theory",
    "pagerank",
    "modularity",
    "link-prediction"
  ],
  "aliases": [
    "graph Laplacian analysis",
    "PageRank power iteration",
    "modularity community detection"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "linear algebra and eigendecomposition",
    "probability and Markov chains",
    "train-validation-test split hygiene"
  ],
  "related_entries": [
    "math-graphs",
    "math-svd-pca",
    "gnn-message-passing",
    "ml-leakage-pipelines",
    "recsys-collaborative-ranking"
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
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Semi-Supervised Classification with Graph Convolutional Networks",
      "url": "https://arxiv.org/abs/1609.02907",
      "version": "arXiv:1609.02907v4",
      "accessed_at": "2026-12-22",
      "kind": "original-research-preprint",
      "claims": [
        "Defines the normalized graph Laplacian and symmetric adjacency normalization connecting spectral graph convolutions to first-order neighborhood aggregation."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Inductive Representation Learning on Large Graphs (GraphSAGE)",
      "url": "https://arxiv.org/abs/1706.02216",
      "version": "arXiv:1706.02216v4",
      "accessed_at": "2026-12-22",
      "kind": "original-research-preprint",
      "claims": [
        "Contrasts transductive node-embedding setups with inductive graph generalization and neighborhood-based structural feature construction."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 with NumPy 2.5.1 and SciPy 1.18.0; synthetic small graphs only; no GPU or external graph library required."
  ],
  "verification_notes": "Sources verified HTTP 200 on 2026-12-22. Self-contained NumPy/SciPy demonstration executed on CPU confirming Laplacian spectral bounds, PageRank stochastic convergence, modularity evaluation, and leak-free link-prediction scoring.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Graph machine learning foundations: spectral operators, centrality, and link prediction

## Summary

Graph machine learning extracts predictive structure from relational data represented as nodes and edges using adjacency matrices, graph Laplacians, centrality measures, community modularity, random-walk embeddings, and link-prediction heuristics while preventing subtle structural data leakage across train and test splits.

## Definition

A simple weighted graph is $G = (V, E, W)$ with node set $V = \{1, \dots, n\}$, edge set $E \subseteq V \times V$, and nonnegative adjacency matrix $A \in \mathbb{R}^{n \times n}$ where $A_{ij} = w_{ij} > 0$ if $(i, j) \in E$ and $0$ otherwise. For undirected graphs, $A = A^\top$. Core tasks include node classification, link prediction (estimating the probability of unobserved or future edges), community detection (partitioning $V$ into densely connected modules), and graph-level classification.

## Mathematical foundations

Let $d_i = \sum_{j=1}^{n} A_{ij}$ be the weighted degree of node $i$, and let $D = \operatorname{diag}(d_1, \dots, d_n)$ be the degree matrix.

- **Combinatorial Laplacian**: $L = D - A$. For any signal $f \in \mathbb{R}^n$, the Dirichlet energy is $f^\top L f = \frac{1}{2}\sum_{i,j} A_{ij}(f_i - f_j)^2 \ge 0$, so $L$ is positive semi-definite. Its smallest eigenvalue is $\lambda_1 = 0$ with constant eigenvector $\mathbf{1}$, and the multiplicity of $0$ equals the number of connected components.
- **Symmetric normalized Laplacian**: $L_{\mathrm{sym}} = D^{-1/2} L D^{-1/2} = I - D^{-1/2} A D^{-1/2}$, whose eigenvalues satisfy $0 = \lambda_1 \le \lambda_2 \le \dots \le \lambda_n \le 2$ (with $\lambda_n = 2$ only if a connected component is bipartite).
- **Random-walk transition matrix and PageRank**: For directed graphs, let $P_{ij} = A_{ij} / d_i^{\mathrm{out}}$ (dangling nodes with $d_i^{\mathrm{out}} = 0$ redistribute mass uniformly). With damping factor $\alpha \in (0, 1)$, the PageRank vector $\pi \in \mathbb{R}^n$ ($\pi_i \ge 0, \sum_i \pi_i = 1$) satisfies the stationary equation $\pi^\top = \pi^\top \left[\alpha P + \frac{1-\alpha}{n}\mathbf{1}\mathbf{1}^\top\right]$ and is computed via power iteration until $\|\pi^{(t+1)} - \pi^{(t)}\|_1 < \epsilon$.
- **Newman-Girvan modularity**: For an undirected graph with total edge weight $m = \frac{1}{2}\sum_{i,j} A_{ij}$ and community assignment $c_i$, modularity is $Q = \frac{1}{2m} \sum_{i,j} \left(A_{ij} - \frac{d_i d_j}{2m}\right)\mathbb{I}[c_i = c_j]$, measuring excess intra-community edge density over a degree-preserving configuration null model.
- **Classical link-prediction heuristics**: Given neighbor sets $\mathcal{N}(u)$ and $\mathcal{N}(v)$, common neighbors computes $|\mathcal{N}(u)\cap\mathcal{N}(v)|$, Jaccard computes $\frac{|\mathcal{N}(u)\cap\mathcal{N}(v)|}{|\mathcal{N}(u)\cup\mathcal{N}(v)|}$, and Adamic-Adar down-weights high-degree hubs via $\sum_{w \in \mathcal{N}(u)\cap\mathcal{N}(v)} \frac{1}{\log |\mathcal{N}(w)|}$ (for $|\mathcal{N}(w)| > 1$).

## Mechanism

Spectral properties govern smoothness and clustering: the second smallest eigenvector (Fiedler vector) of $L$ or $L_{\mathrm{sym}}$ provides a continuous relaxation of normalized graph cuts, enabling spectral clustering. Random-walk-based embeddings such as DeepWalk and **node2vec** (conceptually; not installed here) generate biased second-order random walks controlled by return parameter $p$ (favoring BFS-like local structural roles when high) and in-out parameter $q$ (favoring DFS-like homophily when low), then optimize a skip-gram objective so co-occurring nodes share similar dot-product representations.

In production Python ecosystems, libraries such as `networkx` and `igraph` provide high-level wrappers for shortest paths, betweenness centrality, and Louvain community detection; here, core operators are implemented directly with NumPy and SciPy sparse/dense routines for clarity and minimal dependencies.

## When to use

- Entities exhibit explicit pairwise interactions (citation, transaction, social, dependency, or molecular graphs) where relational topology carries signal beyond tabular node attributes.
- Interpretable baselines such as PageRank, Adamic-Adar, or spectral clustering are needed before investing in neural message-passing architectures.
- Detecting structural communities or bottlenecks via modularity and spectral gaps ($\lambda_2$, algebraic connectivity).

## When not to use

- Observations are genuinely independent and identically distributed (i.i.d.) with no meaningful edge relation; constructing arbitrary dense k-NN graphs can inject noise and increase complexity.
- Graphs are massive and dynamic without a clear edge-snapshot timestamp, making full Laplacian eigendecomposition ($O(n^3)$ dense) infeasible.
- Purely tabular tree models already saturate accuracy once simple aggregate neighbor counts are engineered without leakage.

## Implementation

The self-contained script below builds a synthetic two-community undirected graph with a weak bridge edge, computes the symmetric normalized Laplacian spectrum, runs PageRank power iteration, evaluates modularity of the true partition versus a random partition, computes leak-free Adamic-Adar link-prediction scores after holding out test edges, and verifies all mathematical invariants.

```python
import numpy as np


def build_two_community_graph(n_per_comm: int = 12, p_in: float = 0.65, p_out: float = 0.04, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 2 * n_per_comm
    labels = np.array([0] * n_per_comm + [1] * n_per_comm)
    adj = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            prob = p_in if labels[i] == labels[j] else p_out
            if rng.random() < prob:
                adj[i, j] = adj[j, i] = 1.0
    # Guarantee connectivity with one bridge edge
    adj[0, n_per_comm] = adj[n_per_comm, 0] = 1.0
    return adj, labels


def normalized_laplacian_eigs(adj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    deg = adj.sum(axis=1)
    inv_sqrt_deg = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    d_inv_sqrt = np.diag(inv_sqrt_deg)
    l_sym = np.eye(adj.shape[0]) - d_inv_sqrt @ adj @ d_inv_sqrt
    vals, vecs = np.linalg.eigh(l_sym)
    return vals, vecs


def pagerank_power_iter(adj: np.ndarray, alpha: float = 0.85, tol: float = 1e-10, max_iter: int = 500) -> tuple[np.ndarray, int]:
    n = adj.shape[0]
    out_deg = adj.sum(axis=1)
    p = np.zeros_like(adj, dtype=float)
    for i in range(n):
        p[i] = adj[i] / out_deg[i] if out_deg[i] > 0 else 1.0 / n
    pi = np.full(n, 1.0 / n)
    teleport = (1.0 - alpha) / n
    for it in range(1, max_iter + 1):
        pi_next = alpha * (pi @ p) + teleport
        if np.linalg.norm(pi_next - pi, ord=1) < tol:
            return pi_next, it
        pi = pi_next
    return pi, max_iter


def modularity(adj: np.ndarray, labels: np.ndarray) -> float:
    deg = adj.sum(axis=1)
    two_m = deg.sum()
    if two_m == 0:
        return 0.0
    expected = np.outer(deg, deg) / two_m
    same_comm = (labels[:, None] == labels[None, :]).astype(float)
    return float(np.sum((adj - expected) * same_comm) / two_m)


def adamic_adar_score(adj: np.ndarray, u: int, v: int) -> float:
    nbrs_u = np.where(adj[u] > 0)[0]
    nbrs_v = np.where(adj[v] > 0)[0]
    common = np.intersect1d(nbrs_u, nbrs_v)
    deg = adj.sum(axis=1)
    return float(sum(1.0 / np.log(deg[w]) for w in common if deg[w] > 1.0))


adj, true_labels = build_two_community_graph()
rng = np.random.default_rng(7)

# 1. Spectral properties
vals, vecs = normalized_laplacian_eigs(adj)
assert abs(vals[0]) < 1e-10 and vals[-1] <= 2.0 + 1e-10
fiedler_pred = (vecs[:, 1] >= 0).astype(int)
spectral_acc = max(np.mean(fiedler_pred == true_labels), np.mean(1 - fiedler_pred == true_labels))

# 2. PageRank
pi, n_iter = pagerank_power_iter(adj)
assert abs(pi.sum() - 1.0) < 1e-10 and np.all(pi > 0)

# 3. Modularity comparison
q_true = modularity(adj, true_labels)
q_rand = modularity(adj, rng.integers(0, 2, size=len(true_labels)))
assert q_true > q_rand

# 4. Leak-free link prediction split (remove test edges before scoring)
edges = np.argwhere(np.triu(adj, k=1) > 0)
perm = rng.permutation(len(edges))
holdout_edges = edges[perm[:12]]
adj_train = adj.copy()
for u, v in holdout_edges:
    adj_train[u, v] = adj_train[v, u] = 0.0

non_edges = np.argwhere(np.triu(1.0 - adj, k=1) > 0)
pos_scores = [adamic_adar_score(adj_train, int(u), int(v)) for u, v in holdout_edges]
neg_scores = [adamic_adar_score(adj_train, int(u), int(v)) for u, v in non_edges]
assert np.mean(pos_scores) > np.mean(neg_scores)

print(
    f"lambda2={vals[1]:.4f}, spectral_acc={spectral_acc:.2f}, "
    f"pr_iters={n_iter}, Q_true={q_true:.3f}, Q_rand={q_rand:.3f}, "
    f"AA_pos={np.mean(pos_scores):.3f}, AA_neg={np.mean(neg_scores):.3f}"
)
```

## Best practices

- Always remove validation and test edges from the adjacency matrix **before** computing degrees, shortest paths, PageRank, node2vec walks, or spectral decompositions for link prediction.
- Use temporal splits whenever edges have timestamps so the model predicts future links strictly from past topology.
- Pair structural baselines (Adamic-Adar, Jaccard, degree features) with node-attribute models to quantify how much signal the graph actually contributes.
- Monitor the spectral gap $\lambda_2$ and connected-component count to detect disconnected isolates before running random walks or normalization.

## Common mistakes

- **Link-prediction leakage**: Computing node2vec or Adamic-Adar on the full graph before splitting edges into train/test causes severe optimistic bias because test edges remain encoded in embeddings and neighbor sets.
- **Unnormalized Laplacian bias**: Using $L$ rather than $L_{\mathrm{sym}}$ on graphs with heavy-tailed degrees lets hub nodes dominate cuts and spectral coordinates.
- **Random negative sampling mismatch**: Sampling easy distant non-edges inflates ROC-AUC; include hard negatives (e.g., 2-hop non-edges) matching deployment candidate pools.
- **Ignoring dangling nodes**: In directed graphs, omitting uniform redistribution for zero-out-degree sinks causes PageRank mass to vanish during power iteration.

## Evaluation and validation

- For link prediction under extreme edge sparsity ($|E| \ll n^2$), prioritize Average Precision (PR-AUC), Hits@K, and Mean Reciprocal Rank (MRR) over ROC-AUC.
- For community detection, pair modularity $Q$ with external metrics such as Normalized Mutual Information (NMI) when ground-truth labels exist, and check resolution-limit behavior on small communities.
- Verify spectral and iterative solvers numerically: $\lambda_1 \approx 0$, $L_{\mathrm{sym}}$ eigenvalues inside $[0, 2]$, $\sum_i \pi_i = 1$, and $\|\pi^{(t+1)} - \pi^{(t)}\|_1 < \epsilon$.

## Computational considerations

- Dense `eigh` scales as $O(n^3)$ time and $O(n^2)$ memory; for large sparse graphs ($n > 5{,}000$), use sparse CSR storage with Lanczos/Arnoldi iteration (`scipy.sparse.linalg.eigsh`) to compute only the smallest $k$ eigenpairs in $O(k |E|)$ per iteration.
- PageRank power iteration costs $O(|E|)$ per step and converges geometrically at rate $\alpha$ (typically 30-80 iterations for $\alpha = 0.85$).
- Pairwise link-prediction scoring over all $\binom{n}{2}$ pairs is $O(n^2)$; restrict scoring to 2-hop candidates or approximate nearest neighbors in embedding space.

## References

- [Semi-Supervised Classification with Graph Convolutional Networks (Kipf & Welling, 2016)](https://arxiv.org/abs/1609.02907) — arXiv:1609.02907v4; accessed 2026-12-22.
- [Inductive Representation Learning on Large Graphs / GraphSAGE (Hamilton et al., 2017)](https://arxiv.org/abs/1706.02216) — arXiv:1706.02216v4; accessed 2026-12-22.

## Related entries

- `math-graphs`
- `math-svd-pca`
- `gnn-message-passing`
- `ml-leakage-pipelines`
- `recsys-collaborative-ranking`
