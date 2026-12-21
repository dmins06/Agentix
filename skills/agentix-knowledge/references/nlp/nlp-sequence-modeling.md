---
{
  "id": "nlp-sequence-modeling",
  "title": "NLP sequence modeling: seq2seq, teacher forcing and attention masks",
  "domain": "nlp",
  "subdomain": "Sequence modeling",
  "tags": [
    "sequence-modeling",
    "seq2seq",
    "teacher-forcing",
    "attention-mask",
    "padding-mask",
    "transformer"
  ],
  "aliases": [
    "attention masking diagnostics",
    "sequence padding and masking",
    "encoder-decoder NLP",
    "causal mask padding mask"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "dl-recurrent-networks",
    "dl-attention",
    "dl-transformer"
  ],
  "related_entries": [
    "dl-recurrent-networks",
    "dl-attention",
    "dl-transformer",
    "nlp-pretrained-transformers"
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
      "title": "Attention Is All You Need",
      "url": "https://arxiv.org/abs/1706.03762",
      "version": "arXiv:1706.03762 (NeurIPS 2017)",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Encoder-decoder Transformer architecture, sinusoidal positional encoding, scaled dot-product self-attention and causal decoder masking."
      ],
      "reuse": "Original summary only; no paper redistribution."
    },
    {
      "title": "Transformer — PyTorch 2.9 documentation",
      "url": "https://docs.pytorch.org/docs/2.9/generated/torch.nn.Transformer.html",
      "version": "2.9 documentation",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Key padding mask and additive/boolean causal attention mask conventions in PyTorch."
      ],
      "reuse": "Original summary and examples; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.9.1+cu128 / CUDA 12.8; synthetic token sequences."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative padding-mask invariance and causal-mask future-independence checks executed on CPU and CUDA.",
  "promotion_approval": "User Phase 2.5 brief authorizes source-verified specialized AI entries; human acceptance pending."
}
---

# NLP sequence modeling: seq2seq, teacher forcing and attention masks

## Summary

Model variable-length text sequences with RNN/LSTM/GRU or Transformer architectures while enforcing strict padding masks, causal masks, and loss ignore-indices so padded or future tokens never corrupt representations or gradients.

## Definition and mathematical foundations

For a padded batch of token sequences of length \(T\), masked scaled dot-product attention computes:
\[
\operatorname{Attn}(Q, K, V; M) = \operatorname{softmax}\!\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V,
\]
where \(M_{ij} = 0\) for permitted positions and \(M_{ij} = -\infty\) (or a large negative value) for blocked positions:
- **Padding mask:** Blocks keys \(j\) that are `<PAD>` tokens so real queries assign zero attention weight to padding.
- **Causal (look-ahead) mask:** Sets \(M_{ij} = -\infty\) for \(j > i\) in autoregressive decoders so position \(i\) depends only on \(\le i\).
- **Teacher forcing:** During seq2seq training, feeds the ground-truth shifted prefix \(y_{<t}\) into the decoder at step \(t\) instead of the model's own prediction \(\hat{y}_{t-1}\), accelerating convergence at the cost of exposure bias at inference.

## Mechanism and assumptions

- **RNN/LSTM/GRU vs Transformer:** Recurrent models (`dl-recurrent-networks`) process sequentially in \(O(T)\) time with \(O(1)\) per-step memory but struggle with very long dependencies and lack parallel training across \(T\). Transformers (`dl-transformer`) parallelize across \(T\) with \(O(T^2)\) attention memory and require explicit positional encoding (sinusoidal, learned, or rotary).
- **Three Transformer topologies:**
  - **Encoder-only (BERT):** Bidirectional self-attention with padding mask only; best for classification, NER, and embeddings.
  - **Decoder-only (GPT):** Causal + padding mask; best for autoregressive generation.
  - **Encoder-decoder (T5):** Bidirectional encoder + causal decoder with cross-attention; natural for translation and summarization.

## When to use and when not to use

- **Use Transformers** as the default for NLP sequence modeling when pretrained checkpoints or moderate compute are available.
- **Use lightweight GRU/LSTM or 1D-CNN** when ultra-low-latency CPU inference or tiny datasets without pretrained models make Transformers overkill.
- **Computational requirements:** Attention memory scales as \(O(B \cdot H \cdot T^2)\); cap sequence length `max_len` (e.g., 128–512) on 4GB GPUs and use dynamic per-batch padding to the longest sequence in the batch rather than a global maximum.

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) verifying that padding tokens have zero effect on non-padded outputs and that causal masking prevents future-token leakage:

```python
import os
import torch
from torch import nn

torch.manual_seed(23)
device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))

# Embedding (padding_idx=0) + TransformerEncoderLayer
emb = nn.Embedding(20, 8, padding_idx=0).to(device)
enc = nn.TransformerEncoderLayer(d_model=8, nhead=2, dim_feedforward=16, dropout=0.0, batch_first=True).to(device).eval()

# Sequence with 3 real tokens and 2 padding tokens (True = ignore in src_key_padding_mask)
toks_a = torch.tensor([[3, 5, 7, 0, 0]], device=device)
toks_b = torch.tensor([[3, 5, 7, 12, 15]], device=device)  # garbage in padded slots
pad_mask = torch.tensor([[False, False, False, True, True]], device=device)

with torch.inference_mode():
    out_a = enc(emb(toks_a), src_key_padding_mask=pad_mask)
    out_b = enc(emb(toks_b), src_key_padding_mask=pad_mask)
# Real token outputs must be invariant to values inside masked padding slots
torch.testing.assert_close(out_a[:, :3], out_b[:, :3], rtol=1e-5, atol=1e-6)

# Causal mask: perturbing last token must not change earlier token outputs
causal = nn.Transformer.generate_square_subsequent_mask(4, device=device)
seq1 = torch.randn(1, 4, 8, device=device)
seq2 = seq1.clone()
seq2[:, -1] += 50.0
with torch.inference_mode():
    c1 = enc(seq1, src_mask=causal)
    c2 = enc(seq2, src_mask=causal)
torch.testing.assert_close(c1[:, :-1], c2[:, :-1], rtol=1e-5, atol=1e-6)
```

## Best practices, common errors and troubleshooting

- **Inverted boolean mask convention:** In PyTorch `nn.MultiheadAttention` / `nn.Transformer`, `key_padding_mask=True` means **ignore/mask out**, whereas Hugging Face `attention_mask=1` means **attend/keep**. Inverting them silently attends only to padding or causes all-`-inf` softmax `NaN`s!
- **All-masked row causing `NaN`:** If an entire sequence is masked out, `softmax(-inf, ..., -inf)` produces `NaN`; ensure every sequence has at least one unmasked token.
- **Computing cross-entropy over padding:** Always set `ignore_index=pad_id` (typically `-100` in Hugging Face) in `nn.CrossEntropyLoss`.

## Evaluation and validation

Always run two unit tests on any custom Transformer/attention module: (1) perturb masked padding tokens and assert non-padded outputs remain unchanged; (2) perturb future tokens and assert earlier causal outputs remain unchanged.

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — arXiv:1706.03762 (NeurIPS 2017); accessed 2026-12-21.
- [Transformer — PyTorch 2.9 documentation](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Transformer.html) — 2.9 documentation; accessed 2026-12-21.

## Related knowledge entries

- `dl-recurrent-networks`
- `dl-attention`
- `dl-transformer`
- `nlp-pretrained-transformers`
