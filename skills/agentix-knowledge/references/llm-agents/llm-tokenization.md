---
{
  "id": "llm-tokenization",
  "title": "LLM tokenization: BPE, WordPiece, Unigram, chat templates and Vietnamese token inflation",
  "domain": "llm-agents",
  "subdomain": "Tokenization",
  "tags": [
    "tokenization",
    "bpe",
    "wordpiece",
    "sentencepiece",
    "chat-templates",
    "vietnamese-tokens"
  ],
  "aliases": [
    "Byte Pair Encoding BPE",
    "characters vs tokens",
    "tokenizer-dependent token counts",
    "LLM token vs auth token"
  ],
  "difficulty": "beginner",
  "prerequisites": [
    "nlp-text-foundations",
    "nlp-vietnamese-processing"
  ],
  "related_entries": [
    "nlp-text-foundations",
    "nlp-vietnamese-processing",
    "context-engineering-assembly"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Neural Machine Translation of Rare Words with Subword Units",
      "url": "https://arxiv.org/abs/1508.07909",
      "version": "arXiv:1508.07909 (ACL 2016)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Iterative frequency-based Byte Pair Encoding (BPE) subword merge vocabulary construction."
      ],
      "reuse": "Original summary and local BPE implementation; no paper redistributed."
    },
    {
      "title": "Transformers — Hugging Face Documentation",
      "url": "https://huggingface.co/docs/transformers/index",
      "version": "latest accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Subword tokenizers (BPE, WordPiece, Unigram/SentencePiece), special tokens and chat template formatting."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; self-contained BPE merge and UTF-8 byte vs character ratio fixture (tiktoken/tokenizers not installed)."
  ],
  "verification_notes": "Sources verified 2026-12-22. Representative BPE iterative pair-merging algorithm and English vs Vietnamese UTF-8 byte-to-character ratio check executed on CPU.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# LLM tokenization: BPE, WordPiece, Unigram, chat templates and Vietnamese token inflation

## Summary

Tokenizers segment raw Unicode/bytes into subword integer IDs (BPE, Byte-level BPE, WordPiece, Unigram/SentencePiece) with special control tokens and chat templates—making actual token counts strictly tokenizer-dependent, with non-English/Vietnamese text often consuming more tokens per word than English.

## Definition and mechanism

- **Subword algorithms:**
  - **BPE / Byte-level BPE (GPT, Llama 3, Qwen):** Starts from characters or raw UTF-8 bytes (zero `<UNK>` tokens!) and iteratively merges the most frequent adjacent symbol pair until reaching vocabulary size \(|V|\) (e.g., 32k–128k).
  - **WordPiece (BERT):** Merges pairs maximizing language-model likelihood rather than raw frequency.
  - **Unigram / SentencePiece (T5, Llama 1/2, PhoBERT-style):** Starts with a large vocabulary and prunes subwords minimizing unigram log-likelihood loss; SentencePiece operates directly on raw Unicode text without language-specific pre-tokenization.
- **Special tokens & chat templates:** Control tokens (`<|system|>`, `<|user|>`, `<|assistant|>`, `<|eot_id|>`) delimit roles and tool calls; mismatched chat templates severely degrade instruction following.
- **Vietnamese & approximate token counts:** English prose averages ~4 UTF-8 bytes (~4 ASCII chars) per token, so `ceil(bytes / 4)` is a rough rule of thumb. Vietnamese diacritics encode as 2–3 UTF-8 bytes per accented character (NFC vs NFD further alters code points!), and English-heavy vocabularies split Vietnamese syllables into multiple byte/subword pieces—inflating context consumption and API cost. Always use the **exact target model tokenizer** when billing or enforcing hard context limits, and label `ceil(bytes / 4)` explicitly as an approximation.
- **Disambiguation:** An LLM **token** is a subword sequence unit, completely distinct from an OAuth/JWT **authentication token** (`cloud-security-finops`).

## Implementation

Executable CPU example implementing a minimal BPE merge trainer/encoder and verifying UTF-8 byte expansion for Vietnamese NFC vs ASCII English text:

```python
from collections import Counter
import math
import unicodedata

# 1. Minimal iterative BPE pair-merge algorithm
def train_bpe(words, num_merges):
    vocab = Counter({" ".join(list(w)) + " </w>": cnt for w, cnt in words.items()})
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for word, freq in vocab.items():
            syms = word.split()
            for a, b in zip(syms, syms[1:]):
                pairs[(a, b)] += freq
        if not pairs:
            break
        best = pairs.most_common(1)[0][0]
        merges.append(best)
        bigram, joined = " ".join(best), "".join(best)
        vocab = Counter({w.replace(bigram, joined): f for w, f in vocab.items()})
    return merges, vocab

merges, final_vocab = train_bpe({"low": 5, "lower": 2, "newest": 6, "widest": 3}, num_merges=3)
assert merges[0] == ("e", "s") and merges[1] == ("es", "t")

# 2. Byte-to-char ratio difference: English ASCII vs Vietnamese NFC vs NFD
en = "machine learning"
vi_nfc = unicodedata.normalize("NFC", "học máy tiếng Việt")
vi_nfd = unicodedata.normalize("NFD", vi_nfc)
assert len(en.encode("utf-8")) == len(en)
assert len(vi_nfc.encode("utf-8")) > len(vi_nfc)
assert len(vi_nfd.encode("utf-8")) > len(vi_nfc.encode("utf-8"))
assert math.ceil(len(vi_nfc.encode("utf-8")) / 4) >= math.ceil(len(en.encode("utf-8")) / 4)
```

## Validation

Normalize Vietnamese inputs to NFC before tokenization, verify round-trip `decode(encode(text))` on multilingual/code strings, and never treat `bytes / 4` as an exact model token count.

## References

- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) — arXiv:1508.07909 (ACL 2016); accessed 2026-12-22.
- [Transformers — Hugging Face Documentation](https://huggingface.co/docs/transformers/index) — latest accessed 2026-12-22.

## Related knowledge entries

- `nlp-text-foundations`
- `nlp-vietnamese-processing`
- `context-engineering-assembly`
