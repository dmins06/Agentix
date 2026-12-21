---
{
  "id": "nlp-vietnamese-processing",
  "title": "Vietnamese NLP: Unicode normalization, word segmentation and PhoBERT",
  "domain": "nlp",
  "subdomain": "NLP foundations",
  "tags": [
    "vietnamese-nlp",
    "unicode",
    "word-segmentation",
    "diacritics",
    "phobert",
    "multilingual"
  ],
  "aliases": [
    "Vietnamese text classification",
    "Vietnamese tokenization",
    "PhoBERT Vietnamese",
    "Vietnamese Unicode NFC"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "nlp-text-foundations",
    "nlp-pretrained-transformers"
  ],
  "related_entries": [
    "nlp-text-foundations",
    "nlp-pretrained-transformers",
    "nlp-classification-ner"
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
      "title": "PhoBERT: Pre-trained language models for Vietnamese",
      "url": "https://arxiv.org/abs/2003.00744",
      "version": "arXiv:2003.00744 (Findings of EMNLP 2020)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Monolingual Vietnamese RoBERTa pretraining using word-level segmentation (compound words joined by underscores) before BPE tokenization."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "unicodedata — Unicode Database — Python 3.15.3 documentation",
      "url": "https://docs.python.org/3/library/unicodedata.html",
      "version": "3.15.3 documentation (executed on Python 3.13.15)",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Canonical NFC normalization resolving precomposed vs combining-diacritic Vietnamese Unicode variants."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, scikit-learn 1.9.0; synthetic local Vietnamese text fixtures."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative Vietnamese NFC normalization, diacritic preservation, and character/word n-gram TF-IDF baseline executed on CPU; PhoBERT weights not downloaded.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Vietnamese NLP: Unicode normalization, word segmentation and PhoBERT

## Summary

Handle Vietnamese text by normalizing Unicode to NFC, preserving tone diacritics, aligning word segmentation with model expectations (underscore-joined compound words for PhoBERT versus syllable/subword splits for multilingual models), and benchmarking TF-IDF word/character n-grams before fine-tuning Transformers.

## Definition and mathematical foundations

Vietnamese is an isolating, tonal language written in the Latin script with stacked vowel and tone diacritics. Unlike English, whitespace delimits **syllables** (*tiếng*), not necessarily lexical words: ~80% of Vietnamese words are multi-syllable compounds (e.g., `"học sinh"` → `"học_sinh"` for student, `"sinh viên"` → `"sinh_viên"` for university student).

The same visual Vietnamese character can be encoded in multiple Unicode sequences:
- **NFC (precomposed):** `"ế"` = `U+1EBF` (1 code point).
- **NFD (decomposed):** `"e"` + combining circumflex `U+0302` + combining acute `U+0301` (3 code points).
Additionally, old vs new tone placement orthography (e.g., `"hòa"` vs `"hoà"`, `"thúy"` vs `"thuý"`) creates distinct surface strings for the same word unless normalized consistently.

## Mechanism and assumptions

- **Word segmentation:** Monolingual word-level models like PhoBERT expect pre-segmented input where multi-syllable words are joined with underscores (`"học_sinh đi học"`) before BPE subword encoding. Feeding unsegmented text to PhoBERT causes train/inference tokenization mismatch.
- **Diacritics:** Stripping diacritics collapses distinct lexical meanings (`"ma"`, `"má"`, `"mà"`, `"mả"`, `"mã"`, `"mạ"`). Never strip diacritics unless specifically building a diacritic-restoration or accent-insensitive search index.
- **Multilingual vs monolingual models:** Multilingual encoders (mBERT, XLM-RoBERTa) handle code-switching (Vietnamese + English) without external word segmentation, but share vocabulary capacity across ~100 languages; PhoBERT dedicates its entire vocabulary to Vietnamese and typically yields stronger accuracy on pure Vietnamese tasks when properly word-segmented.

## When to use and when not to use

- **Use TF-IDF (word + character n-grams) + Linear SVM / Logistic Regression** as a fast, strong baseline for Vietnamese text classification on small datasets or CPU-only budgets.
- **Use PhoBERT (with consistent word segmentation)** for pure Vietnamese classification, NER, or sentiment analysis when GPU fine-tuning is available.
- **Use XLM-RoBERTa / multilingual models** when text mixes Vietnamese and English heavily or external word segmentation is unavailable.
- **Computational requirements:** Character/word n-gram TF-IDF runs in milliseconds on CPU; PhoBERT-base (~135M params) fits comfortably on a 4GB GPU for inference (`batch_size <= 16`, `max_len <= 256`) and fine-tuning with small batches + gradient accumulation.

## Implementation

Executable CPU example verifying Vietnamese NFC canonicalization, diacritic distinctiveness, and a character+word n-gram TF-IDF representation on Vietnamese text:

```python
import unicodedata
from sklearn.feature_extraction.text import TfidfVectorizer

# Decomposed NFD vs precomposed NFC for "tiếng Việt"
nfd = unicodedata.normalize("NFD", "tiếng Việt")
nfc = unicodedata.normalize("NFC", "tiếng Việt")
assert nfd != nfc and len(nfd) > len(nfc)
assert unicodedata.normalize("NFC", nfd) == nfc

# Tone diacritics distinguish completely different words
minimal_pair = [unicodedata.normalize("NFC", w) for w in ["ma", "má", "mà", "mả", "mã", "mạ"]]
assert len(set(minimal_pair)) == 6

# Word+bigram TF-IDF captures multi-syllable Vietnamese compounds even without external segmenter
docs = [
    unicodedata.normalize("NFC", "học sinh học tốt môn toán"),
    unicodedata.normalize("NFC", "sinh viên nghiên cứu trí tuệ nhân tạo"),
]
vec = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
X = vec.fit_transform(docs)
assert "học sinh" in vec.vocabulary_
assert "trí tuệ" in vec.vocabulary_
assert X.shape[0] == 2
```

## Best practices, common errors and troubleshooting

- **Mixed NFC/NFD corpora:** Copy-pasted web/PDF text often mixes NFD and NFC; apply `unicodedata.normalize("NFC", text)` at ingestion before any tokenization or regex matching.
- **Regex `\w` without Unicode flag or ASCII-only tokenizers:** Naive `[a-zA-Z]+` regexes split Vietnamese words right in the middle of accented characters (`"tiếng"` → `"ti"`, `"ng"`).
- **PhoBERT without word segmentation:** Always apply the exact same word segmenter (e.g., RDRSegmenter/VnCoreNLP-style underscore joining) during both fine-tuning and inference.

## Evaluation and validation

Check NFC normalization idempotency, verify vocabulary contains intact accented syllables/compounds, and compare word+bigram TF-IDF against Transformer models on stratified Vietnamese validation splits using macro-F1.

## References

- [PhoBERT: Pre-trained language models for Vietnamese](https://arxiv.org/abs/2003.00744) — arXiv:2003.00744 (Findings of EMNLP 2020); accessed 2026-12-21.
- [unicodedata — Unicode Database — Python 3.15.3 documentation](https://docs.python.org/3/library/unicodedata.html) — 3.15.3 documentation; accessed 2026-12-21.

## Related knowledge entries

- `nlp-text-foundations`
- `nlp-pretrained-transformers`
- `nlp-classification-ner`
