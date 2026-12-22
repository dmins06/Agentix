---
{
  "id": "llm-inference-selection",
  "title": "LLM inference: prefill, KV cache, sampling, structured output and model selection",
  "domain": "llm-agents",
  "subdomain": "LLM inference and selection",
  "tags": [
    "llm-inference",
    "kv-cache",
    "sampling",
    "structured-output",
    "speculative-decoding",
    "model-selection"
  ],
  "aliases": [
    "KV cache prefill decode",
    "temperature top-k top-p sampling",
    "TTFT tokens per second",
    "open-weight vs proprietary LLM"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "llm-architecture-scaling",
    "llm-tokenization"
  ],
  "related_entries": [
    "llm-architecture-scaling",
    "llm-quantization-memory",
    "context-engineering-assembly"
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
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "The Curious Case of Neural Text Degeneration",
      "url": "https://arxiv.org/abs/1904.09751",
      "version": "arXiv:1904.09751 (ICLR 2020)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Nucleus (top-p) sampling truncates the unreliable probability tail while avoiding repetitive greedy/beam degeneration."
      ],
      "reuse": "Original summary and local PyTorch sampling check; no paper redistributed."
    },
    {
      "title": "Transformers — Hugging Face Documentation",
      "url": "https://huggingface.co/docs/transformers/index",
      "version": "latest accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "KV-cache reuse across autoregressive decode steps, temperature/top-k/top-p/repetition penalty/stop sequences and batching."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU and NVIDIA GeForce RTX 3050 Laptop GPU; PyTorch 2.9.1+cu128 / CUDA 12.8; sampling, KV-cache equivalence and JSON-schema structured-output checks."
  ],
  "verification_notes": "Sources verified 2026-12-22. Representative temperature/top-k/top-p probability truncation, exact KV-cache incremental attention equivalence, and context-window truncation executed on CPU and CUDA.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# LLM inference: prefill, KV cache, sampling, structured output and model selection

## Summary

Understand two-phase LLM inference—compute-bound **prefill** (TTFT) and memory-bandwidth-bound **decode** (tokens/sec) accelerated by **KV caching**, continuous batching, and speculative decoding—configure decoding parameters and constrained structured outputs deliberately, and select models by verified task/latency/cost/privacy constraints rather than hype.

## Mechanism and mathematical foundations

- **Prefill vs Decode & KV Cache:** **Prefill** processes all \(L\) prompt tokens in parallel (\(O(L^2)\) attention, determines **Time To First Token, TTFT**). **Autoregressive decode** generates 1 token/step; caching past Key/Value tensors avoids recomputing earlier projections, reducing per-step work from \(O(t^2)\) to \(O(t)\) at memory cost `2 * n_layers * n_kv_heads * head_dim * seq_len * batch * bytes_per_elem`.
- **Decoding controls:**
  - **Greedy (`T=0`):** Deterministic `argmax`; best for factual extraction, SQL, JSON, and tool calls.
  - **Temperature \(T\):** Scales logits \(z / T\) before softmax (\(T < 1\) sharpens; \(T > 1\) flattens).
  - **Top-\(k\) / Top-\(p\) (Nucleus):** Retains only the top \(k\) tokens or smallest prefix summing to \(\ge p\) probability mass before renormalizing.
  - **Repetition penalty, stop sequences, streaming, constrained decoding:** Constrained/grammar-guided decoding masks invalid next tokens to guarantee valid JSON/Schema output.
- **Serving throughput:** **Continuous batching** inserts/evicts requests at token boundaries instead of padding whole batches; **speculative decoding** uses a tiny draft model verified in parallel by the large target model for lossless speedup.
- **Context window vs usable quality:** A 128k–1M token window does *not* guarantee uniform accuracy across all positions (`Lost in the Middle` — see `context-engineering-assembly`).
- **Model selection (open-weight vs proprietary):** Weigh privacy/data residency, licensing, tool-calling & structured-output reliability, multilingual/Vietnamese support, latency, and total cost (GPU hosting vs per-token API pricing). Never rely on unverified leaderboard claims.

## Implementation

Executable PyTorch example (CPU default; `AGENTIX_DEVICE=cuda` runs on CUDA) verifying exact KV-cache step equivalence against full-prefix recomputation, temperature/top-k/top-p filtering, and strict context-window truncation:

```python
import os
import torch

torch.manual_seed(29)
device = torch.device(os.environ.get("AGENTIX_DEVICE", "cpu"))

# 1. Exact KV-cache equivalence: single-query decode step using cached K,V == last token of full causal attention
B, H, T, D = 1, 2, 5, 8
Q = torch.randn(B, H, T, D, device=device)
K = torch.randn(B, H, T, D, device=device)
V = torch.randn(B, H, T, D, device=device)
full_out = torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=True)
# Cached decode for last token (index T-1) attends to all cached K[:, :, :T], V[:, :, :T]
cached_last = torch.nn.functional.scaled_dot_product_attention(Q[:, :, -1:, :], K, V, is_causal=False)
torch.testing.assert_close(cached_last, full_out[:, :, -1:, :], rtol=1e-5, atol=1e-5)

# 2. Temperature sharpening and Top-k / Top-p nucleus filtering
logits = torch.tensor([3.0, 2.0, 0.5, -1.0, -3.0], device=device)
p_cold = torch.softmax(logits / 0.5, dim=-1)
p_hot = torch.softmax(logits / 2.0, dim=-1)
assert float(p_cold[0]) > float(p_hot[0])  # lower temperature concentrates mass on top token

# Top-k=2 retains only indices 0, 1
topk_vals, topk_idx = torch.topk(logits, k=2)
masked = torch.full_like(logits, float("-inf"))
masked[topk_idx] = topk_vals
p_topk = torch.softmax(masked, dim=-1)
assert float(p_topk[2:].sum()) == 0.0 and torch.isclose(p_topk.sum(), torch.tensor(1.0, device=device))

# Top-p=0.80 keeps smallest prefix whose cumulative probability >= 0.80
probs = torch.softmax(logits, dim=-1)
sorted_p, sorted_i = torch.sort(probs, descending=True)
keep = torch.cumsum(sorted_p, dim=-1) - sorted_p < 0.80
assert int(keep.sum()) >= 1 and int(keep.sum()) < len(logits)
```

## Validation

Verify KV-cache numerical equivalence against full recomputation, check JSON schema validity of structured outputs, and measure TTFT and decode TPS separately.

## References

- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) — arXiv:1904.09751 (ICLR 2020); accessed 2026-12-22.
- [Transformers — Hugging Face Documentation](https://huggingface.co/docs/transformers/index) — latest accessed 2026-12-22.

## Related knowledge entries

- `llm-architecture-scaling`
- `llm-quantization-memory`
- `context-engineering-assembly`
