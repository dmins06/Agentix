---
{
  "id": "nlp-text-foundations",
  "title": "NLP text preprocessing, tokenization, Bag of Words and TF-IDF",
  "domain": "nlp",
  "subdomain": "NLP foundations",
  "tags": [
    "text-preprocessing",
    "tokenization",
    "tf-idf",
    "bag-of-words",
    "n-grams",
    "unicode"
  ],
  "aliases": [
    "sparse text representations",
    "stemming lemmatization",
    "TfidfVectorizer",
    "vocabulary construction"
  ],
  "difficulty": "beginner",
  "prerequisites": [
    "ml-feature-engineering",
    "ml-leakage-pipelines"
  ],
  "related_entries": [
    "nlp-vietnamese-processing",
    "nlp-embeddings-similarity",
    "nlp-classification-ner",
    "ml-leakage-pipelines"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "scikit-learn": [
      "1.9.0"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "8.2. Feature extraction — scikit-learn 1.9.1 documentation",
      "url": "https://scikit-learn.org/1.9/modules/feature_extraction.html",
      "version": "1.9.1 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Bag-of-Words count vectorization, N-gram extraction, smooth IDF weighting and L2 normalization in TfidfVectorizer."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    },
    {
      "title": "unicodedata — Unicode Database — Python 3.15.3 documentation",
      "url": "https://docs.python.org/3/library/unicodedata.html",
      "version": "3.15.3 documentation (executed on Python 3.13.15)",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Canonical Unicode normalization forms (NFC, NFD, NFKC, NFKD) for consistent text preprocessing."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, scikit-learn 1.9.0; synthetic local documents."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative Unicode NFC normalization, n-gram vocabulary construction, and scikit-learn smooth TF-IDF exact calculation executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# NLP text preprocessing, tokenization, Bag of Words and TF-IDF

## Summary

Normalize Unicode and tokenize text consistently, build vocabularies strictly on training splits to prevent leakage, and represent documents as sparse Bag-of-Words or TF-IDF vectors for fast, interpretable classical NLP baselines.

## Definition and mathematical foundations

Given a corpus \(\mathcal{D}\) of \(N\) documents and vocabulary \(V\):
- **Bag of Words (BoW):** Maps document \(d\) to a count vector \(c(d) \in \mathbb{N}^{|V|}\) where \(c_t(d) = \operatorname{tf}(t, d)\) is the count of term (or word/character \(n\)-gram) \(t\) in \(d\).
- **TF-IDF (scikit-learn smooth variant):** Weights term frequency by smooth inverse document frequency:
\[
\operatorname{idf}(t) = \ln\!\left(\frac{1 + N}{1 + \operatorname{df}(t)}\right) + 1, \quad
w_{t, d} = \frac{\operatorname{tf}(t, d)\,\operatorname{idf}(t)}{\|\operatorname{tf}(\cdot, d) \odot \operatorname{idf}(\cdot)\|_2},
\]
where \(\operatorname{df}(t)\) is the number of documents containing term \(t\) and \(L_2\) normalization removes document-length bias.

## Mechanism and assumptions

- **Normalization & segmentation:** Unicode normalization (`NFC` or `NFKC`), case folding, and sentence/word tokenization establish canonical token boundaries.
- **Stop words, stemming & lemmatization:** Stop-word removal drops high-frequency function words (helpful for topic modeling/BoW, harmful when negation like `"not"` flips sentiment). Stemming strips suffixes heuristically (fast, crude); lemmatization maps words to dictionary roots using morphology/POS.
- **Bag-of-Words assumption:** Ignores word order beyond local \(n\)-grams and treats distinct surface forms as orthogonal dimensions (no semantic synonym sharing).

## When to use and when not to use

- **Use TF-IDF + linear models (Logistic Regression / Linear SVM)** as the first baseline for text classification, spam filtering, and keyword-driven retrieval—often competitive on small/medium datasets at minimal CPU cost.
- **Do not** rely on BoW/TF-IDF when compositional syntax, negation scope, paraphrase matching, or cross-lingual semantics are critical (use contextual embeddings/Transformers instead).
- **Computational requirements:** Sparse CSR matrices store only non-zero entries (`O(nnz)` memory and time), scaling easily to tens of thousands of documents on CPU.

## Implementation

Executable CPU example verifying Unicode NFC canonicalization, unigram+bigram TF-IDF exact smooth IDF calculation, and train-only vocabulary fitting:

```python
import unicodedata
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# Unicode NFC normalizes decomposed 'e' + combining acute accent to single codepoint
decomposed = "cafe\u0301"
composed = "caf\u00e9"
assert decomposed != composed
assert unicodedata.normalize("NFC", decomposed) == composed

train_docs = [
    "deep learning vision model",
    "deep learning language model",
    "classical statistics regression model",
]
test_docs = ["vision language unseenword"]

vec = TfidfVectorizer(ngram_range=(1, 2), norm="l2", smooth_idf=True)
X_train = vec.fit_transform(train_docs)
X_test = vec.transform(test_docs)

# Vocabulary is fixed on training split; unseen words are ignored without leakage
assert "unseenword" not in vec.vocabulary_
assert X_train.shape[0] == 3 and X_test.shape == (1, X_train.shape[1])

# Verify scikit-learn smooth IDF formula for term 'model' (df=3, N=3) and 'vision' (df=1, N=3)
idx_model = vec.vocabulary_["model"]
idx_vision = vec.vocabulary_["vision"]
assert np.isclose(vec.idf_[idx_model], np.log((1 + 3) / (1 + 3)) + 1.0)
assert np.isclose(vec.idf_[idx_vision], np.log((1 + 3) / (1 + 1)) + 1.0)
# Each non-empty row has unit L2 norm
assert np.allclose(np.asarray(X_train.multiply(X_train).sum(axis=1)).ravel(), 1.0)
```

## Best practices, common errors and troubleshooting

- **Fitting `TfidfVectorizer` on train+test:** Leaks test document frequencies and vocabulary into training; always wrap vectorization inside a scikit-learn `Pipeline` (see `ml-leakage-pipelines`).
- **Blindly removing stop words for sentiment analysis:** Stripping `"not"`, `"no"`, or `"never"` turns `"not good"` into `"good"`.
- **Unbounded \(n\)-gram vocabulary explosion:** Set `min_df` and `max_features` when using bigrams/trigrams or character \(n\)-grams.

## Evaluation and validation

Inspect out-of-vocabulary (OOV) rate on validation text, verify pipeline train-only fitting, and benchmark TF-IDF + LinearSVC/LogisticRegression before moving to neural models.

## References

- [8.2. Feature extraction — scikit-learn 1.9.1 documentation](https://scikit-learn.org/1.9/modules/feature_extraction.html) — 1.9.1 documentation; accessed 2026-12-21.
- [unicodedata — Unicode Database — Python 3.15.3 documentation](https://docs.python.org/3/library/unicodedata.html) — 3.15.3 documentation; accessed 2026-12-21.

## Related knowledge entries

- `nlp-vietnamese-processing`
- `nlp-embeddings-similarity`
- `nlp-classification-ner`
- `ml-leakage-pipelines`
