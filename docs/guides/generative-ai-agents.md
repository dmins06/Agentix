# Generative AI, LLM, RAG & Agent Engineering coverage (Phase 2.7)

This guide indexes the 26 source-verified entries added in Phase 2.7 across `generative-ai` (4), `llm-agents` (19), and `responsible-ai` (3).

## Generative AI (`generative-ai`, 4 entries)

| Entry ID | Focus | Execution |
| --- | --- | --- |
| `genai-foundations-vae` | Generative vs discriminative, Autoencoders, VAE, ELBO, KL, reparameterization, CVAE, \(\beta\)-VAE | CPU + CUDA |
| `genai-gans` | Minimax game, DCGAN, cGAN, WGAN-GP, instability, mode collapse, FID | CPU + CUDA |
| `genai-diffusion` | Forward/reverse diffusion, noise schedules, DDPM, DDIM, Latent Diffusion, CFG, ControlNet/DiT | CPU + CUDA |
| `genai-multimodal` | Text/image/audio/video generation, CLIP cross-modal alignment, VLMs, multimodal evaluation | CPU |

## Large Language Models, Retrieval, RAG, Fine-Tuning, Agents, MCP & Context (`llm-agents`, 19 entries)

| Entry ID | Milestone | Focus | Execution |
| --- | --- | --- | --- |
| `llm-architecture-scaling` | 2.7.2 | Causal MHA/MQA/GQA, RMSNorm, RoPE, ALiBi, SwiGLU, sparse MoE | CPU + CUDA |
| `llm-tokenization` | 2.7.2 | BPE, WordPiece, Unigram/SentencePiece, chat templates, Vietnamese token inflation | CPU |
| `llm-training-alignment` | 2.7.2 | Pretraining, SFT, RLHF, RLAIF, DPO, contamination, scaling laws | CPU + CUDA |
| `llm-inference-selection` | 2.7.2 | Prefill/decode, KV cache, temperature/top-k/top-p, constrained decoding, TTFT/TPS, model selection | CPU + CUDA |
| `llm-embeddings-ann` | 2.7.3 | Dense/sparse vectors, cosine/dot/L2, HNSW, IVF, PQ, metadata pre-filtering, index migration | CPU |
| `llm-lexical-hybrid-retrieval` | 2.7.3 | Inverted index, TF-IDF, BM25, Agentix lexical matcher, hybrid RRF, cross-encoder, MMR | CPU |
| `rag-architecture-chunking` | 2.7.4 | End-to-end RAG, fixed/recursive/structure-aware/code/parent-child chunking, citation metadata | CPU |
| `rag-advanced-vectordb` | 2.7.4 | Query rewriting/decomposition, CRAG/Self-RAG/GraphRAG/Agentic RAG, FAISS/pgvector/Qdrant/Milvus | CPU |
| `rag-evaluation-grounding` | 2.7.4 | Precision/Recall/MRR/nDCG, faithfulness, abstention, LLM-judge bias, miniature RAG fixture | CPU |
| `llm-peft-lora` | 2.7.5 | Full FT vs SFT, catastrophic forgetting, PEFT, LoRA, QLoRA, adapter merging & versioning | CPU + CUDA |
| `llm-quantization-memory` | 2.7.5 | FP32/FP16/BF16/INT8/INT4/NF4, QAT/PTQ, gradient checkpointing/accumulation, 4GB VRAM budgeting | CPU + CUDA |
| `agent-foundations-patterns` | 2.7.6 | LLM apps vs Agents, ReAct, Plan-and-Execute, Router/Supervisor/Reflection, deterministic vs agentic | CPU sim |
| `agent-multi-agent-frameworks` | 2.7.6 | Multi-agent roles, handoff, deadlock prevention, LangGraph/AutoGen/CrewAI/OpenAI SDK/Google ADK/PydanticAI | CPU sim |
| `agent-reliability-controls` | 2.7.6 | Retry/step/token/cost budgets, timeouts, idempotent tools, checkpoint/resume, human approval gates | CPU sim |
| `mcp-tool-calling-protocol` | 2.7.7 | Function calling, JSON Schema, MCP Host/Client/Server, JSON-RPC 2.0, stdio & Streamable HTTP | CPU sim |
| `mcp-integration-security` | 2.7.7 | MCP tool patterns, read-only allowlists, tool poisoning, confused deputy, path traversal, SSRF | CPU guard |
| `context-engineering-assembly` | 2.7.8 | Prompt vs context engineering, Lost-in-the-Middle, progressive disclosure, Context Budget Allocator | CPU |
| `context-compression-recovery` | 2.7.8 | Extractive/structured compaction, tool compression, FlowMap recovery & Git freshness checks | CPU |
| `agent-memory-architectures` | 2.7.8 | Working/episodic/semantic/procedural memory, provenance, TTL, conflicts, memory poisoning | CPU |

## Agent Evaluation, AI Safety & Security (`responsible-ai`, 3 entries)

| Entry ID | Focus | Execution |
| --- | --- | --- |
| `safety-agent-evaluation` | Task/tool/argument accuracy, pass@k vs pass^k, cost-per-success, paired CIs, LLM-judge bias | CPU |
| `safety-hallucination-injection` | Evidence-first grounding, abstention, direct & indirect prompt injection defense in depth | CPU fixture |
| `safety-security-responsible-ai` | Sandboxing, secret redaction, denial-of-wallet caps, audit logs, OWASP LLM Top 10, NIST AI RMF | CPU fixture |
