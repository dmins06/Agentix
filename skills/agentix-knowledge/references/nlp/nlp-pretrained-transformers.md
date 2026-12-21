---
{
  "id": "nlp-pretrained-transformers",
  "title": "Pretrained NLP Transformer families: BERT, RoBERTa, GPT, T5 and PhoBERT",
  "domain": "nlp",
  "subdomain": "NLP model families",
  "tags": [
    "bert",
    "roberta",
    "gpt",
    "t5",
    "phobert",
    "fine-tuning"
  ],
  "aliases": [
    "BERT vs GPT",
    "DistilBERT",
    "masked language modeling",
    "multilingual Transformers"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "nlp-sequence-modeling",
    "dl-transformer"
  ],
  "related_entries": [
    "nlp-sequence-modeling",
    "nlp-vietnamese-processing",
    "nlp-classification-ner",
    "dl-transformer"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "pytorch": [
      "2.9.1+cu128"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
      "url": "https://arxiv.org/abs/1810.04805",
      "version": "arXiv:1810.04805 (NAACL 2019)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Encoder-only bidirectional Transformer pretrained with Masked Language Modeling (MLM) and fine-tuned for sequence and token classification."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer",
      "url": "https://arxiv.org/abs/1910.10683",
      "version": "arXiv:1910.10683 (JMLR 2020)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Encoder-decoder text-to-text T5 formulation pretrained with span corruption."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "PhoBERT: Pre-trained language models for Vietnamese",
      "url": "https://arxiv.org/abs/2003.00744",
      "version": "arXiv:2003.00744 (Findings of EMNLP 2020)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "RoBERTa-based monolingual Vietnamese pretrained encoder."
      ],
      "reuse": "Original summary only; no paper redistribution."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.9.1+cu128 / CUDA 12.8; small randomly initialized Transformer heads (no pretrained weights downloaded)."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative randomly initialized sequence-classification and token-classification head forward passes executed on CPU and CUDA; no pretrained quality claimed.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# Pretrained NLP Transformer families: BERT, RoBERTa, GPT, T5 and PhoBERT

## Summary

Choose pretrained NLP Transformer families by pretraining objective and attention direction: bidirectional encoders (BERT, RoBERTa, DistilBERT, PhoBERT) for classification and token labeling, causal decoders (GPT) for open-ended generation, and encoder-decoders (T5) for conditional sequence-to-sequence tasks.

## Definition and mathematical foundations

- **Masked Language Modeling (MLM — BERT, RoBERTa, DistilBERT, PhoBERT):** Masks a subset \(\mathcal{M}\) of input positions and maximizes bidirectional log-likelihood \(\sum_{i \in \mathcal{M}} \log P_\theta(x_i \mid x_{\setminus \mathcal{M}})\).
- **Causal Language Modeling (CLM — GPT family):** Factorizes joint sequence probability autoregressively with left-to-right causal masking:
\[
\log P_\theta(x_1, \dots, x_T) = \sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t}).
\]
- **Span Corruption (T5):** Replaces contiguous text spans in the encoder input with sentinel tokens and trains the decoder to generate the missing spans autoregressively.

## Mechanism and assumptions

- **BERT vs RoBERTa vs DistilBERT:** RoBERTa removes Next Sentence Prediction, uses dynamic masking, and trains longer on larger batches/corpora. DistilBERT applies knowledge distillation to halve depth (~40% fewer parameters, ~60% faster inference) while retaining most downstream accuracy.
- **BERT vs GPT:** BERT attends bidirectionally to both left and right context, making it naturally suited for understanding/labeling tasks (classification, NER, extractive QA). GPT attends causally to left context only, making it naturally suited for text generation and prompting.
- **Fine-tuning heads:** Sequence classification pools token states (e.g., `[CLS]` or masked mean) into a linear head \(\mathbb{R}^d \to \mathbb{R}^K\); token classification (NER/POS) applies a shared linear head to every token state \(\mathbb{R}^{B \times T \times d} \to \mathbb{R}^{B \times T \times K}\).
- **Scope boundary:** Advanced LLM serving, RAG pipelines, LoRA/QLoRA, and agent orchestration belong to planned Phase 2.7 (`llm-agents`).

## When to use and when not to use

- **Use DistilBERT / RoBERTa / PhoBERT** for supervised text classification, sentiment analysis, and NER on limited VRAM (4GB GPU).
- **Use T5** for structured text-to-text tasks like summarization or translation where an explicit input-to-output mapping is required.
- **Use GPT-style causal decoders** for open-ended generation and autoregressive language modeling.
- **Computational requirements:** Full fine-tuning of base models (~110M–135M params) on a 4GB GPU requires small batch sizes (e.g., 4–8), capped sequence length (128–256), gradient accumulation, and `AdamW` with linear warmup + decay.

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) demonstrating randomly initialized encoder-only sequence classification and token classification heads with `ignore_index=-100` for masked/special tokens (does not evaluate pretrained quality):

```python
import os
import torch
from torch import nn

torch.manual_seed(29)
device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))

class MiniEncoderModel(nn.Module):
    def __init__(self, vocab=50, d=16, seq_classes=3, tok_classes=5):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=0)
        self.enc = nn.TransformerEncoderLayer(d_model=d, nhead=2, dim_feedforward=32, dropout=0.0, batch_first=True)
        self.seq_head = nn.Linear(d, seq_classes)
        self.tok_head = nn.Linear(d, tok_classes)

    def forward(self, ids, pad_mask):
        h = self.enc(self.emb(ids), src_key_padding_mask=pad_mask)
        keep = (~pad_mask).unsqueeze(-1).float()
        pooled = (h * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)
        return self.seq_head(pooled), self.tok_head(h)

model = MiniEncoderModel().to(device)
ids = torch.tensor([[2, 5, 8, 0, 0], [3, 9, 4, 6, 0]], device=device)
pad_mask = ids.eq(0)
seq_logits, tok_logits = model(ids, pad_mask)
assert seq_logits.shape == (2, 3) and tok_logits.shape == (2, 5, 5)

# Token classification loss ignores special/pad positions labeled -100
tok_labels = torch.tensor([[1, 2, 0, -100, -100], [0, 1, 2, 0, -100]], device=device)
loss = nn.CrossEntropyLoss(ignore_index=-100)(tok_logits.view(-1, 5), tok_labels.view(-1))
loss.backward()
assert torch.isfinite(loss)
```

## Best practices, common errors and troubleshooting

- **High learning rate during Transformer fine-tuning:** Using `1e-3` destabilizes pretrained weights; standard fine-tuning uses `1e-5` to `5e-5` with AdamW and warmup.
- **Tokenizer-model mismatch:** Never pair a tokenizer from one model family (e.g., BERT WordPiece) with embeddings from another (e.g., RoBERTa/PhoBERT BPE).
- **Subword label misalignment in NER:** When a word splits into multiple subwords, assign the entity label to the first subword and `-100` to continuation subwords (or align explicitly during decoding).

## Evaluation and validation

Compare fine-tuned Transformers against a TF-IDF linear baseline on the same split; verify that subword alignment and `ignore_index=-100` are unit-tested before training.

## References

- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805) — arXiv:1810.04805 (NAACL 2019); accessed 2026-12-21.
- [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683) — arXiv:1910.10683 (JMLR 2020); accessed 2026-12-21.
- [PhoBERT: Pre-trained language models for Vietnamese](https://arxiv.org/abs/2003.00744) — arXiv:2003.00744 (Findings of EMNLP 2020); accessed 2026-12-21.

## Related knowledge entries

- `nlp-sequence-modeling`
- `nlp-vietnamese-processing`
- `nlp-classification-ner`
- `dl-transformer`
