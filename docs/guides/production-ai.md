# Production AI, Model Optimization & HPC Guide

Coverage guide for the **18 Phase 2.8 entries** spanning `mlops` (8), `model-optimization` (5), and `high-performance-computing` (5).

## 1. MLOps & LLMOps (`mlops/`)

- [`mlops-lifecycle-governance`](../../skills/agentix-knowledge/references/mlops/mlops-lifecycle-governance.md): ML lifecycle, CI/CD/CT, training-serving skew, hidden technical debt, and governance readiness.
- [`mlops-experiment-versioning`](../../skills/agentix-knowledge/references/mlops/mlops-experiment-versioning.md): Experiment/artifact tracking, MLflow/DVC/W&B concepts, deterministic SHA-256 fingerprinting, model registries, model cards, and rollback.
- [`mlops-feature-stores`](../../skills/agentix-knowledge/references/mlops/mlops-feature-stores.md): Offline/online feature stores, Feast concepts, point-in-time joins, TTL freshness, and training-serving consistency.
- [`mlops-model-serving`](../../skills/agentix-knowledge/references/mlops/mlops-model-serving.md): Batch/online/streaming inference, FastAPI 0.165.0 request/response validation, dynamic batching, and Triton/BentoML/KServe concepts.
- [`mlops-deployment-strategies`](../../skills/agentix-knowledge/references/mlops/mlops-deployment-strategies.md): Blue-green, canary, shadow, rolling updates, rollback gates, health probes, and HPA scaling concepts.
- [`mlops-drift-monitoring`](../../skills/agentix-knowledge/references/mlops/mlops-drift-monitoring.md): Data/concept/prediction drift, PSI, KL/JS divergence, KS test, Wasserstein distance, delayed ground truth, and retraining triggers.
- [`llmops-observability-routing`](../../skills/agentix-knowledge/references/mlops/llmops-observability-routing.md): Prompt versioning, regression tests, token/cost/latency/RAG/injection monitoring, caching, and fallback routing.
- [`mlops-production-reliability`](../../skills/agentix-knowledge/references/mlops/mlops-production-reliability.md): SLI/SLO/error budgets, p50/p95/p99 percentiles, circuit breakers, load shedding, and privacy-aware log redaction.

## 2. Model Optimization (`model-optimization/`)

- [`opt-compression-pruning`](../../skills/agentix-knowledge/references/model-optimization/opt-compression-pruning.md): Parameter/MAC/FLOP accounting, unstructured vs structured magnitude pruning, and sparse execution reality.
- [`opt-quantization-calibration`](../../skills/agentix-knowledge/references/model-optimization/opt-quantization-calibration.md): FP16/BF16/INT8/INT4, per-tensor vs per-channel, symmetric vs asymmetric, scale/zero-point, calibration, PTQ/QAT.
- [`opt-knowledge-distillation`](../../skills/agentix-knowledge/references/model-optimization/opt-knowledge-distillation.md): Teacher-student distillation with temperature-scaled KL divergence and hard-label CE loss.
- [`opt-inference-compilation`](../../skills/agentix-knowledge/references/model-optimization/opt-inference-compilation.md): Operator fusion, constant folding, `torch.inference_mode`, `torch.compile`, TorchScript legacy note, ONNX/ORT/TensorRT/OpenVINO concepts.
- [`opt-edge-ai-deployment`](../../skills/agentix-knowledge/references/model-optimization/opt-edge-ai-deployment.md): Edge memory/latency/power/offline budgeting and architecture trade-offs.

## 3. High Performance Computing (`high-performance-computing/`)

- [`hpc-cpu-gpu-architecture`](../../skills/agentix-knowledge/references/high-performance-computing/hpc-cpu-gpu-architecture.md): SIMD/SIMT, cache hierarchy, Roofline model, Amdahl's and Gustafson's laws.
- [`hpc-cuda-execution-memory`](../../skills/agentix-knowledge/references/high-performance-computing/hpc-cuda-execution-memory.md): Warps, thread blocks, shared memory, coalescing efficiency, pinned memory, streams, and CUDA events.
- [`hpc-gpu-memory-profiling`](../../skills/agentix-knowledge/references/high-performance-computing/hpc-gpu-memory-profiling.md): Caching allocator, fragmentation, OOM diagnosis, gradient checkpointing, AMP mixed precision, PyTorch Profiler, and Nsight concepts.
- [`hpc-python-parallelism`](../../skills/agentix-knowledge/references/high-performance-computing/hpc-python-parallelism.md): GIL, threading vs multiprocessing vs asyncio, NumPy vectorization, and C/F-order cache locality.
- [`hpc-distributed-training`](../../skills/agentix-knowledge/references/high-performance-computing/hpc-distributed-training.md): DP vs DDP, ring all-reduce, FSDP, ZeRO-1/2/3 memory/communication math, and tensor/pipeline parallelism.

## Verification boundaries

- **Executed locally:** All 18 Python snippets on CPU; PyTorch/CUDA benchmarks on NVIDIA GeForce RTX 3050 Laptop GPU (`PyTorch 2.9.1+cu128`, `CUDA 12.8`). See [phase-2.8-performance-results.json](../evaluation/phase-2.8-performance-results.json).
- **Conceptual/simulated only (not installed):** MLflow, DVC, Feast, Triton, BentoML, KServe, Kubernetes, OpenTelemetry, Prometheus, ONNX, ONNX Runtime, TensorRT, OpenVINO, Numba, Nsight, and multi-GPU NCCL clusters.
