---
{
  "id": "nlp-classification-ner",
  "title": "Text classification, sentiment analysis, NER and information extraction",
  "domain": "nlp",
  "subdomain": "NLP applications",
  "tags": [
    "text-classification",
    "sentiment-analysis",
    "ner",
    "information-extraction",
    "keyword-extraction",
    "bio-tagging"
  ],
  "aliases": [
    "Named Entity Recognition",
    "token classification",
    "BIO span extraction"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "nlp-text-foundations",
    "nlp-pretrained-transformers",
    "ml-classification-metrics"
  ],
  "related_entries": [
    "nlp-text-foundations",
    "nlp-pretrained-transformers",
    "nlp-evaluation-leakage",
    "ml-classification-metrics"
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
        "TF-IDF text vectorization for linear text classification and keyword weighting."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    },
    {
      "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
      "url": "https://arxiv.org/abs/1810.04805",
      "version": "arXiv:1810.04805 (NAACL 2019)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Sequence classification and token-level BIO Named Entity Recognition formulations."
      ],
      "reuse": "Original summary only; no paper redistribution."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, scikit-learn 1.9.0; synthetic local text classification and BIO span fixtures."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative TF-IDF + LogisticRegression classification pipeline and exact BIO span decoding/F1 checks executed on CPU.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Text classification, sentiment analysis, NER and information extraction

## Summary

Formulate document-level tasks (sentiment analysis, topic classification) with train-only vectorization or sequence-pooled encoders, and token-level Named Entity Recognition (NER) with BIO span tagging evaluated at the entity-span level rather than raw token accuracy.

## Definition and mathematical foundations

- **Text classification / sentiment analysis:** Maps document \(x\) to one label \(y \in \{1, \dots, K\}\) (multiclass, softmax + cross-entropy) or a subset \(y \in \{0, 1\}^K\) (multilabel, independent sigmoids + binary cross-entropy).
- **Named Entity Recognition (NER) via BIO tagging:** Assigns each token \(x_t\) a tag in \(\{\text{O}\} \cup \{\text{B-}c, \text{I-}c\}_{c \in \mathcal{C}}\), where `B-c` begins a span of entity type \(c\), `I-c` continues it, and `O` is outside any entity. Entity-level precision, recall, and F1 require **exact boundary and type match** of decoded `(type, start, end)` spans.
- **Keyword & information extraction:** Ranges from unsupervised TF-IDF / phrase-graph ranking to supervised span extraction and relation classification between extracted entities.

## Mechanism and assumptions

- **Escalation ladder:** Start with TF-IDF (word + char n-grams) + regularized linear classifier (`LogisticRegression` / `LinearSVC`) in a leak-free `Pipeline`; escalate to fine-tuned encoder Transformers (RoBERTa / DistilBERT / PhoBERT) only when contextual semantics or negation justify the compute.
- **BIO transition validity:** Independent token softmaxes can emit invalid transitions like `O -> I-PER`; decoding rules or a Conditional Random Field (CRF) layer enforce valid BIO sequences.

## When to use and when not to use

- **Use TF-IDF + linear models** for rapid prototyping, interpretable feature weights, and high-throughput CPU classification.
- **Use fine-tuned bidirectional encoders** for NER, nuanced sentiment (sarcasm/negation), and structured information extraction.
- **Do not** evaluate NER with raw token accuracy: because 80–95% of tokens are `O`, a model predicting all `O` gets >85% token accuracy with 0.0 entity F1.
- **Computational requirements:** Linear TF-IDF models train in milliseconds on CPU; NER encoders scale linearly with batch size and quadratically with sequence length.

## Implementation

Executable CPU example verifying a leak-free TF-IDF + LogisticRegression text classification pipeline and exact BIO entity-span decoding + span-level F1:

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# 1. Leak-free text classification pipeline
texts = [
    "great product fast shipping", "love this excellent quality",
    "wonderful service very happy", "terrible broken item awful",
    "worst experience slow rude", "bad quality disappointed",
]
labels = [1, 1, 1, 0, 0, 0]
clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=2.0, random_state=0))
clf.fit(texts, labels)
preds = clf.predict(["excellent fast quality", "awful broken experience"])
assert list(preds) == [1, 0]

# 2. BIO span decoder and exact entity-level F1
def decode_bio(tags):
    spans, cur_type, start = [], None, None
    for i, tag in enumerate(tags):
        if tag.startswith("B-"):
            if cur_type is not None:
                spans.append((cur_type, start, i))
            cur_type, start = tag[2:], i
        elif tag.startswith("I-") and cur_type == tag[2:]:
            continue
        else:
            if cur_type is not None:
                spans.append((cur_type, start, i))
                cur_type, start = None, None
    if cur_type is not None:
        spans.append((cur_type, start, len(tags)))
    return set(spans)

gold_tags = ["B-PER", "I-PER", "O", "B-ORG", "I-ORG", "O"]
pred_tags = ["B-PER", "I-PER", "O", "B-ORG", "O", "O"]  # partial ORG miss
gold_spans, pred_spans = decode_bio(gold_tags), decode_bio(pred_tags)
assert gold_spans == {("PER", 0, 2), ("ORG", 3, 5)}
assert pred_spans == {("PER", 0, 2), ("ORG", 3, 4)}
tp = len(gold_spans & pred_spans)
span_f1 = 2 * tp / (len(gold_spans) + len(pred_spans))
assert span_f1 == 0.5  # exact span match penalizes truncated ORG span
```

## Best practices, common errors and troubleshooting

- **Evaluating NER with token-level accuracy:** Always decode BIO tags to exact entity spans and report span-level micro/macro F1.
- **Duplicate/near-duplicate documents across train and test:** Leads to inflated classification scores; deduplicate and group by author/source before splitting (see `nlp-evaluation-leakage`).
- **Ignoring class imbalance in sentiment/moderation:** Report macro-F1 and per-class precision/recall.

## Evaluation and validation

Report stratified macro-F1 for text classification and exact-span entity F1 (plus per-entity-type breakdown) for NER.

## References

- [8.2. Feature extraction — scikit-learn 1.9.1 documentation](https://scikit-learn.org/1.9/modules/feature_extraction.html) — 1.9.1 documentation; accessed 2026-12-21.
- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805) — arXiv:1810.04805 (NAACL 2019); accessed 2026-12-21.

## Related knowledge entries

- `nlp-text-foundations`
- `nlp-pretrained-transformers`
- `nlp-evaluation-leakage`
- `ml-classification-metrics`
