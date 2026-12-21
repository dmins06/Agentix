# Agentix project context

Agentix (P07), owned by Diminn, combines a preserved development workflow, local knowledge retrieval and manual project maps. Repository: `https://github.com/dmins06/Agentix`. Target integration is Antigravity; live invocation remains unverified.

Phase 2.5 adds 33 reviewed Specialized AI entries across Computer Vision (+10), Natural Language Processing (+8, including Vietnamese NLP), Reinforcement Learning (+8) and Time Series (+7) to the 56-entry Phase 2.4 library. All 89 entries are verified within recorded source-review scope; zero drafts. Schema and taxonomy remain unchanged (44 nodes, 23 groups). All 56 prior reference bodies remain byte-identical. Local deterministic retrieval remains Python standard-library-only; metadata filters, selective reads and byte budgets remain supported.

Optional numerical execution uses NumPy/SciPy/scikit-learn/statsmodels/pandas and project-local PyTorch 2.9.1+cu128 (OpenCV, TorchVision and Gymnasium were not installed globally or locally without approval). CPU executes all 83 authored examples; CUDA additionally executes 21 PyTorch examples (11 Phase 2.4 DL + 10 Phase 2.5 CV/NLP/RL/TS) plus 3 synchronized CV/NLP/TS inference microbenchmarks on RTX 3050. Source documentation versions and runtime versions are recorded separately.

The search matcher was preserved unchanged. Catalog growth from 56 to 89 entries, dev/held-out Specialized AI scenarios, cross-domain disambiguation, MRR and unsupported-query behavior are evaluated in `docs/evaluation/phase-2.5-results.json`. Labels remain implementation-authored; no end-to-end agent task correctness or token savings was measured.

Git HEAD remains `bd37e2a`; preexisting uncommitted Phase 2.3 and Phase 2.4 work is preserved alongside Phase 2.5 changes. No stage/reset/commit/push occurred. Workflow v1.2 and its global copy remain unchanged. Maps are manually synchronized, not automatically fresh. Human content acceptance remains pending. Next: Phase 2.6 — Data Engineering, Databases, Big Data, Distributed Systems and Cloud Computing.
