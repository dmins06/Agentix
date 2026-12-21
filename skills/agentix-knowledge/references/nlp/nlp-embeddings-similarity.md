---
{
  "id": "nlp-embeddings-similarity",
  "title": "Word embeddings, contextual representations and cosine similarity",
  "domain": "nlp",
  "subdomain": "Embeddings and representation learning",
  "tags": [
    "embeddings",
    "word2vec",
    "glove",
    "fasttext",
    "cosine-similarity",
    "semantic-similarity"
  ],
  "aliases": [
    "CBOW Skip-gram",
    "contextual embeddings vs TF-IDF",
    "sentence embeddings",
    "static vs contextual embeddings"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-projections",
    "nlp-text-foundations"
  ],
  "related_entries": [
    "math-projections",
    "nlp-text-foundations",
    "nlp-pretrained-transformers",
    "nlp-generation-retrieval",
    "cv-tracking-video-multimodal"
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
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "Efficient Estimation of Word Representations in Vector Space",
      "url": "https://arxiv.org/abs/1301.3781",
      "version": "arXiv:1301.3781v3 (ICLR Workshop 2013)",
      "accessed_at": "2026-12-21",
      "kind": "original-research-preprint",
      "claims": [
        "Continuous Bag-of-Words (CBOW) and Skip-gram dense distributed word representations."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
      "url": "https://arxiv.org/abs/1810.04805",
      "version": "arXiv:1810.04805 (NAACL 2019)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Deep bidirectional contextual token representations where the same surface word receives context-dependent vectors."
      ],
      "reuse": "Original summary only; no paper redistribution."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, NumPy 2.5.1; synthetic local embedding vectors."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative one-hot orthogonality, cosine similarity invariance to scaling, and mean-pooled sentence-embedding ranking executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Word embeddings, contextual representations and cosine similarity

## Summary

Represent tokens and sentences as dense vectors capturing distributional semantics—progressing from orthogonal one-hot vectors to static word embeddings (Word2Vec, GloVe, FastText) and context-aware Transformer/sentence embeddings—and compare normalized directions with cosine similarity.

## Definition and mathematical foundations

- **One-hot encoding:** Maps token \(i \in \{1, \dots, |V|\}\) to standard basis vector \(e_i \in \{0, 1\}^{|V|}\); all distinct tokens are orthogonal (\(e_i^T e_j = 0\) for \(i \neq j\)).
- **Static embeddings:** Map token \(w\) to a single dense vector \(v_w \in \mathbb{R}^d\) (\(d \ll |V|\)):
  - **Word2Vec:** CBOW predicts target word from context average; Skip-gram predicts context words from target word via negative sampling.
  - **GloVe:** Factorizes global log co-occurrence matrix \(\log X_{ij} \approx w_i^T \tilde{w}_j + b_i + \tilde{b}_j\).
  - **FastText:** Represents words as sums of character \(n\)-gram vectors, enabling representations for out-of-vocabulary (OOV) and morphologically rich words.
- **Contextual & sentence embeddings:** Deep bidirectional encoders produce token vectors \(h_t = f_\theta(x_1, \dots, x_T)_t\) that depend on surrounding context (disambiguating polysemy such as *"river bank"* vs *"bank account"*). Sentence embeddings pool token states (e.g., attention-mask-weighted mean pooling) trained with contrastive objectives.
- **Cosine similarity:** For nonzero \(u, v \in \mathbb{R}^d\):
\[
\operatorname{cos}(u, v) = \frac{u^T v}{\|u\|_2 \|v\|_2} \in [-1, 1],
\]
which is invariant to positive scalar rescaling (\(\operatorname{cos}(\alpha u, \beta v) = \operatorname{cos}(u, v)\) for \(\alpha, \beta > 0\)).

## Mechanism and assumptions

- **Distributional hypothesis:** Words appearing in similar contexts share similar vector neighborhoods; this conflates antonyms (*"hot"* vs *"cold"*) with synonyms because both share contexts.
- **TF-IDF vs contextual embeddings:** TF-IDF excels at exact lexical/identifier matching (error codes, rare proper nouns) with zero GPU cost, whereas contextual embeddings capture paraphrases and semantic similarity across different surface words.
- **Raw BERT `[CLS]` anisotropy:** Off-the-shelf MLM-pretrained BERT token averages often occupy a narrow cone in \(\mathbb{R}^d\); dedicated contrastively trained sentence encoders produce far better cosine similarity geometry.

## When to use and when not to use

- **Use TF-IDF** for exact keyword/code/ID search and fast linear baselines.
- **Use FastText** when lightweight static vectors must handle typos or OOV morphological variants.
- **Use contrastively trained sentence embeddings** for semantic similarity, clustering, and dense retrieval; **combine with lexical search (hybrid)** when exact acronyms/IDs also matter.
- **Computational requirements:** Cosine similarity over \(M\) \(L_2\)-normalized vectors of dimension \(d\) reduces to a single matrix-vector product \(E q\) in \(O(Md)\).

## Implementation

Executable CPU example verifying one-hot orthogonality, cosine similarity scale invariance, masked mean pooling for sentence embeddings, and nearest-neighbor ranking:

```python
import numpy as np

# One-hot vectors are orthogonal
V = np.eye(4)
assert np.allclose(V @ V.T, np.eye(4))

def cosine_sim_matrix(A, B):
    A_norm = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    B_norm = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return A_norm @ B_norm.T

# Scale invariance of cosine similarity
u = np.array([[1.0, 2.0, 3.0]])
v = np.array([[2.0, 4.0, 6.0]])
w = np.array([[-1.0, -2.0, -3.0]])
assert np.isclose(cosine_sim_matrix(u, v)[0, 0], 1.0)
assert np.isclose(cosine_sim_matrix(u, w)[0, 0], -1.0)
assert np.isclose(cosine_sim_matrix(u, 5.0 * v)[0, 0], 1.0)

# Masked mean pooling ignores padding tokens (mask == 0)
token_embs = np.array([
    [[1.0, 0.0], [1.0, 0.0], [99.0, 99.0]],  # 3rd token is padding
    [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
])
mask = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])[..., None]
sent_embs = (token_embs * mask).sum(axis=1) / mask.sum(axis=1)
assert np.allclose(sent_embs[0], [1.0, 0.0])
sims = cosine_sim_matrix(np.array([[0.9, 0.1]]), sent_embs)[0]
assert int(np.argmax(sims)) == 0
```

## Best practices, common errors and troubleshooting

- **Including padding tokens in mean pooling:** Always weight token embeddings by the attention mask before averaging; unmasked padding corrupts sentence vectors.
- **Using raw dot product without checking normalization:** Dot product equals cosine similarity only when vectors are \(L_2\)-normalized.
- **Evaluating embeddings only on word-analogy benchmarks:** Intrinsic similarity/analogy scores correlate weakly with downstream task performance; always evaluate on the target task (retrieval MRR/Recall@K or classification F1).

## Evaluation and validation

Verify attention-masked pooling on padded vs unpadded inputs (identical outputs), check embedding norm statistics, and evaluate downstream retrieval or semantic textual similarity (Spearman rank correlation).

## References

- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781) — arXiv:1301.3781v3 (ICLR Workshop 2013); accessed 2026-12-21.
- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805) — arXiv:1810.04805 (NAACL 2019); accessed 2026-12-21.

## Related knowledge entries

- `math-projections`
- `nlp-text-foundations`
- `nlp-pretrained-transformers`
- `nlp-generation-retrieval`
- `cv-tracking-video-multimodal`
