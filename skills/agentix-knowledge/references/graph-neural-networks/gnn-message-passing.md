---
{
  "id": "gnn-message-passing",
  "title": "Graph neural networks: message passing, GCN, GAT, and GraphSAGE",
  "domain": "graph-neural-networks",
  "subdomain": "Geometric deep learning",
  "tags": [
    "gnn",
    "message-passing",
    "gcn",
    "gat",
    "graphsage",
    "oversmoothing"
  ],
  "aliases": [
    "MPNN message passing",
    "graph convolutional network",
    "graph attention network"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "graph-ml-foundations",
    "neural network backpropagation",
    "scaled dot-product attention"
  ],
  "related_entries": [
    "graph-ml-foundations",
    "dl-attention",
    "dl-training-diagnostics",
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
      "title": "Semi-Supervised Classification with Graph Convolutional Networks",
      "url": "https://arxiv.org/abs/1609.02907",
      "version": "arXiv:1609.02907v4",
      "accessed_at": "2026-12-22",
      "kind": "original-research-preprint",
      "claims": [
        "Derives the layer-wise symmetric normalized propagation rule D^-1/2 A_tilde D^-1/2 H W with added self-loops for semi-supervised node classification."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Graph Attention Networks",
      "url": "https://arxiv.org/abs/1710.10903",
      "version": "arXiv:1710.10903v3",
      "accessed_at": "2026-12-22",
      "kind": "original-research-preprint",
      "claims": [
        "Introduces masked self-attention coefficients over local neighborhoods via shared linear projection, LeakyReLU scoring, and softmax normalization."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Inductive Representation Learning on Large Graphs",
      "url": "https://arxiv.org/abs/1706.02216",
      "version": "arXiv:1706.02216v4",
      "accessed_at": "2026-12-22",
      "kind": "original-research-preprint",
      "claims": [
        "Proposes inductive GraphSAGE embeddings via fixed-size neighborhood sampling and permutation-invariant aggregation with self-feature concatenation."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 with NumPy 2.5.1; conceptual comparison to PyTorch Geometric without requiring GPU or torch-geometric installation."
  ],
  "verification_notes": "All three primary arXiv sources verified HTTP 200 on 2026-12-22. NumPy forward-pass implementations of GCN, GAT, and GraphSAGE plus oversmoothing Dirichlet energy decay verified on CPU.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Graph neural networks: message passing, GCN, GAT, and GraphSAGE

## Summary

Graph neural networks learn permutation-equivariant node and graph representations via iterative message passing over local neighborhoods, instantiated across GCN symmetric normalization, GAT learned attention weights, and GraphSAGE inductive sampling while managing oversmoothing and strict transductive versus inductive evaluation protocols.

## Definition

A **Message Passing Neural Network (MPNN)** updates node embeddings $h_v^{(l)} \in \mathbb{R}^{d_l}$ at layer $l$ using messages from each node's neighborhood $\mathcal{N}(v)$:

$$m_v^{(l+1)} = \operatorname{AGG}_{u \in \mathcal{N}(v)} \left(\psi^{(l)}\!\left(h_v^{(l)}, h_u^{(l)}, e_{uv}\right)\right), \qquad h_v^{(l+1)} = \phi^{(l)}\!\left(h_v^{(l)}, m_v^{(l+1)}\right)$$

where $\psi^{(l)}$ computes a pairwise message (optionally conditioned on edge feature $e_{uv}$), $\operatorname{AGG}$ is a permutation-invariant operator (sum, mean, max, or weighted sum), and $\phi^{(l)}$ updates the target node state. After $L$ layers, each node integrates information from its $L$-hop receptive field.

## Mathematical foundations

- **Graph Convolutional Network (GCN)**: Let $\tilde{A} = A + I$ add self-loops to adjacency matrix $A$, and let $\tilde{D}_{ii} = \sum_j \tilde{A}_{ij}$. With node feature matrix $H^{(l)} \in \mathbb{R}^{n \times d_l}$, learnable weight matrix $W^{(l)} \in \mathbb{R}^{d_l \times d_{l+1}}$, and nonlinearity $\sigma$ (e.g., ReLU):

  $$H^{(l+1)} = \sigma\!\left(\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} H^{(l)} W^{(l)}\right)$$

  The symmetric normalization $\hat{A} = \tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$ bounds spectral radius and prevents high-degree nodes from dominating gradient magnitudes.

- **Graph Attention Network (GAT)**: Given projection $z_i = W h_i$ and attention vector $a \in \mathbb{R}^{2d'}$, unnormalized edge scores are $e_{ij} = \operatorname{LeakyReLU}\!\left(a^\top [z_i \| z_j]\right)$ restricted to $j \in \mathcal{N}(i) \cup \{i\}$. Softmax normalization yields data-dependent weights:

  $$\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k \in \mathcal{N}(i)\cup\{i\}} \exp(e_{ik})}, \qquad h_i^{(l+1)} = \sigma\!\left(\sum_{j \in \mathcal{N}(i)\cup\{i\}} \alpha_{ij} z_j\right)$$

  Multi-head attention concatenates $K$ independent heads in hidden layers and averages them in the output layer.

- **GraphSAGE**: To scale inductively, sample a fixed-size subset $\mathcal{S}(v) \subseteq \mathcal{N}(v)$ of size $S_l$ at each layer and concatenate the self-representation with the aggregated neighbor summary:

  $$h_v^{(l+1)} = \sigma\!\left(W^{(l)} \left[h_v^{(l)} \,\|\, \operatorname{AGG}\!\left(\{h_u^{(l)} : u \in \mathcal{S}(v)\}\right)\right]\right)$$

  Normalized outputs $h_v^{(l+1)} / \|h_v^{(l+1)}\|_2$ stabilize training across varying subgraph densities.

- **Oversmoothing**: Repeated low-pass propagation $\hat{A}^L X$ shrinks the normalized Dirichlet energy $E(H) = \frac{\operatorname{tr}(H^\top L_{\mathrm{sym}} H)}{\operatorname{tr}(H^\top H)}$ exponentially with depth $L$, pushing embeddings within each connected component toward a rank-1 subspace proportional to $\tilde{D}^{1/2}\mathbf{1}$.

## Mechanism

Standard GCN layers require the full normalized adjacency matrix $\hat{A}$ during forward propagation, making them natural for **transductive** node classification where all nodes (including unlabeled test nodes) exist in the graph during training, but their test labels are masked out. In contrast, **inductive** architectures such as GraphSAGE and GAT compute local, degree-independent message weights or sampled neighbor aggregations, allowing generalization to entirely unseen subgraphs and newly arriving nodes without recomputing global normalization. In production GPU environments, libraries such as PyTorch Geometric (`torch_geometric`) and DGL execute these operators via sparse scatter-gather kernels (not installed in this CPU-only environment).

## When to use

- Relational graphs combine rich node attributes with homophilous topology (connected nodes tend to share labels or continuous targets).
- Inductive deployment requires embedding unseen nodes or new graphs without retraining (`GraphSAGE`, `GAT`).
- Edge importance varies sharply across neighbors and warrants learned anisotropic weighting (`GAT`).

## When not to use

- Strongly heterophilous graphs where neighbors systematically have opposite labels unless architectures explicitly separate ego and neighbor representations or use signed/high-pass filters.
- Small tabular datasets with noisy or dense k-NN graphs, where gradient-boosted trees on aggregated neighborhood statistics often match or beat GNNs at far lower cost.
- Deep architectures ($L > 4$ vanilla GCN layers) without residual connections, jumping knowledge, or normalization, which suffer severe oversmoothing and oversquashing.

## Implementation

The CPU-only NumPy example implements single-layer GCN propagation, masked GAT attention, and sampled GraphSAGE aggregation on a synthetic connected graph, and measures Dirichlet energy decay across repeated GCN smoothing steps to demonstrate oversmoothing.

```python
import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def gcn_norm_adj(adj: np.ndarray) -> np.ndarray:
    a_tilde = adj + np.eye(adj.shape[0])
    d_inv_sqrt = np.diag(1.0 / np.sqrt(a_tilde.sum(axis=1)))
    return d_inv_sqrt @ a_tilde @ d_inv_sqrt


def gcn_layer(a_hat: np.ndarray, h: np.ndarray, w: np.ndarray) -> np.ndarray:
    return relu(a_hat @ h @ w)


def gat_layer(adj: np.ndarray, h: np.ndarray, w: np.ndarray, a_vec: np.ndarray, slope: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    n = adj.shape[0]
    z = h @ w
    a_tilde = adj + np.eye(n)
    alpha = np.zeros((n, n), dtype=float)
    for i in range(n):
        nbrs = np.where(a_tilde[i] > 0)[0]
        scores = np.array([a_vec @ np.concatenate([z[i], z[j]]) for j in nbrs])
        scores = np.where(scores >= 0, scores, slope * scores)
        scores -= scores.max()  # numerical stability
        exp_s = np.exp(scores)
        alpha[i, nbrs] = exp_s / exp_s.sum()
    return relu(alpha @ z), alpha


def graphsage_mean_layer(adj: np.ndarray, h: np.ndarray, w: np.ndarray, sample_size: int, rng: np.random.Generator) -> np.ndarray:
    n = adj.shape[0]
    out_list = []
    for i in range(n):
        nbrs = np.where(adj[i] > 0)[0]
        if len(nbrs) == 0:
            nbr_mean = np.zeros(h.shape[1])
        else:
            chosen = rng.choice(nbrs, size=min(sample_size, len(nbrs)), replace=False)
            nbr_mean = h[chosen].mean(axis=0)
        concat = np.concatenate([h[i], nbr_mean])
        out_list.append(concat)
    out = relu(np.vstack(out_list) @ w)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0, norms, 1.0)
    return np.where(norms > 0, out / safe_norms, 0.0)


def dirichlet_energy(adj: np.ndarray, h: np.ndarray) -> float:
    deg = adj.sum(axis=1)
    d_inv_sqrt = np.diag(np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0))
    l_sym = np.eye(adj.shape[0]) - d_inv_sqrt @ adj @ d_inv_sqrt
    denom = float(np.trace(h.T @ h))
    return float(np.trace(h.T @ l_sym @ h) / denom) if denom > 0 else 0.0


rng = np.random.default_rng(123)
# Two loosely coupled cliques (12 nodes)
adj = np.zeros((12, 12), dtype=float)
adj[:6, :6] = 1.0
adj[6:, 6:] = 1.0
np.fill_diagonal(adj, 0.0)
adj[5, 6] = adj[6, 5] = 1.0

x = rng.normal(size=(12, 4))
x[:6, 0] += 2.0
x[6:, 0] -= 2.0

a_hat = gcn_norm_adj(adj)
w_gcn = rng.normal(scale=0.5, size=(4, 3))
h_gcn = gcn_layer(a_hat, x, w_gcn)
assert h_gcn.shape == (12, 3)

w_gat = rng.normal(scale=0.5, size=(4, 3))
a_vec = rng.normal(scale=0.5, size=(6,))
h_gat, attn = gat_layer(adj, x, w_gat, a_vec)
assert h_gat.shape == (12, 3) and np.allclose(attn.sum(axis=1), 1.0)
assert np.all(attn[(adj + np.eye(12)) == 0] == 0.0)

w_sage = rng.normal(scale=0.5, size=(8, 3))
h_sage = graphsage_mean_layer(adj, x, w_sage, sample_size=3, rng=rng)
sage_norms = np.linalg.norm(h_sage, axis=1)
assert h_sage.shape == (12, 3) and np.all(np.isclose(sage_norms, 1.0) | np.isclose(sage_norms, 0.0)) and np.any(sage_norms > 0)

# Oversmoothing check: repeated propagation reduces normalized Dirichlet energy
e0 = dirichlet_energy(adj, x)
h_smooth = x.copy()
for _ in range(10):
    h_smooth = a_hat @ h_smooth
e10 = dirichlet_energy(adj, h_smooth)
assert e10 < e0 * 0.2

print(f"gcn={h_gcn.shape}, gat_attn_ok=True, sage_unit_norm=True, energy_0={e0:.3f}, energy_10={e10:.4f}")
```

## Best practices

- Start with a shallow 2-layer GCN or GraphSAGE baseline plus an MLP-only ablation (removing edges) to verify that message passing actually helps.
- Add residual/skip connections, LayerNorm, or concatenating intermediate representations (Jumping Knowledge) when scaling past 3 layers to mitigate oversmoothing.
- Enforce **inductive** validation splits (masking out unseen validation/test nodes and incident edges during training) whenever the production system scores new entities.
- Match neighbor-sampling fan-outs (e.g., $[S_1, S_2] = [15, 10]$) to memory budgets to avoid exponential neighborhood explosion.

## Common mistakes

- **Omitting self-loops in GCN**: Using $A$ instead of $\tilde{A} = A + I$ discards a node's own features during aggregation, weakening performance on node-level tasks.
- **Unmasked GAT softmax**: Computing softmax over non-adjacent nodes violates locality and breaks permutation-equivariant sparse message passing.
- **Evaluating transductively for an inductive product**: Allowing test nodes and their edges to participate in normalization or unsupervised pretraining masks generalization drop on cold-start subgraphs.
- **Neighborhood explosion**: Full-batch neighbor expansion over $L$ hops hits $O(\bar{d}^L)$ nodes, quickly exhausting memory on graphs with hub nodes.

## Evaluation and validation

- Always compare against (1) node-feature-only MLP, (2) structural-only label propagation or PageRank features, and (3) exact same train/val/test node masks across models.
- Report variance across multiple random seeds and splits, as small benchmark graphs (e.g., citation networks) have high seed sensitivity.
- Track mean pairwise cosine similarity or normalized Dirichlet energy across layers to diagnose oversmoothing quantitatively.

## Computational considerations

- Full-batch GCN propagation costs $O(L|E|d + Lnd^2)$ time and $O(|E| + Lnd)$ memory; dense adjacency matrices ($O(n^2)$) are practical only for small graphs.
- GAT incurs extra edge-level attention compute proportional to $O(K|E|d')$ per layer for $K$ heads.
- Mini-batch GraphSAGE bounds step cost by $O(B \prod_{l=1}^L S_l)$ sampled nodes per batch of size $B$, trading variance for scalable memory.

## References

- [Semi-Supervised Classification with Graph Convolutional Networks (Kipf & Welling, 2016)](https://arxiv.org/abs/1609.02907) — arXiv:1609.02907v4; accessed 2026-12-22.
- [Graph Attention Networks (Veličković et al., 2017)](https://arxiv.org/abs/1710.10903) — arXiv:1710.10903v3; accessed 2026-12-22.
- [Inductive Representation Learning on Large Graphs / GraphSAGE (Hamilton et al., 2017)](https://arxiv.org/abs/1706.02216) — arXiv:1706.02216v4; accessed 2026-12-22.

## Related entries

- `graph-ml-foundations`
- `dl-attention`
- `dl-training-diagnostics`
- `ml-leakage-pipelines`
