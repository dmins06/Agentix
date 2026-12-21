# Phase 2.4 — Machine Learning & Deep Learning

Completed 2026-12-21 within the documented foundation scope. Added 30 source-reviewed entries; all 56 catalog entries are verified, with zero drafts. Human acceptance remains pending. The original 26 entries and workflow v1.2 remain unchanged. No staging, reset, commit or push was performed.

## Baseline versus final state

| Item | Reproduced baseline | Final |
| --- | --- | --- |
| Verified / draft | 26 / 0 | 56 / 0 |
| Taxonomy / groups | 44 / 23 | 44 / 23, unchanged |
| Knowledge tests | 36 | 42 |
| Integration tests | 12 | 12 |
| Authored CPU numerical tests | 20 | 50 |
| Standard total | 68 | 104, no skips |
| Additional CUDA executions | None recorded | Same 11 DL examples passed |
| Retrieval matcher | Phase 2.3 topical lexical gate | Unchanged |
| FlowMap | Manual | Manual |

Baseline recovery reproduced all 68 tests, checked the 26-entry catalog and byte-identical regeneration, and recorded actual Git/environment state. PyTorch was initially absent. The user approved a local CPU installation and subsequently requested GPU acceleration. The baseline manifest records those approvals and the preexisting uncommitted work; its original blocker field is historical.

## Coverage and source evidence

| Batch | Entries | Coverage |
| --- | ---: | --- |
| A | 4 | Learning paradigms/generalization; missing data; scaling/encoding; leakage/pipelines |
| B | 4 | Linear/logistic implementations; SVM/kernels; KNN; Naive Bayes |
| C | 4 | Decision trees; random forest; bagging; gradient boosting/XGBoost mechanisms |
| D | 3 | Clustering; PCA workflow; anomaly/novelty detection |
| E | 4 | Classification; regression diagnostics; CV/search; imbalance/calibration |
| F | 6 | MLP; CNN; RNN/LSTM/GRU; attention; Transformer; AE/VAE |
| G | 5 | Tensors/autograd/devices; loaders/loops; initialization/normalization/regularization; numerical debugging; checkpoints/inference |

The [coverage guide](guides/machine-learning-deep-learning.md) lists all 30 IDs, domains and links. Related-entry IDs resolve to real entries; mathematical foundations are reused. No taxonomy/schema change or artificial count inflation was required. Three additions reside in data-science, sixteen in machine-learning and eleven in deep-learning.

The [source ledger](evaluation/phase-2.4-sources.json) contains **47 claim-mapped source records across 40 unique URLs**. Records include actual access date (2026-12-21), checked sections, version labels and fetched-response SHA-256. Sources are official sklearn/PyTorch/XGBoost documentation and the original VAE preprint. No source text was mirrored into the repository. A failed raw-GitHub fetch was replaced by accessible authoritative alternatives. No promoted entry retains an unresolved source-access gap.

Documentation versions are distinct from execution versions: sklearn sources resolve to 1.9.1 while runtime is 1.9.0; PyTorch API docs are 2.9 and runtime is 2.9.1+cu128. The checkpoint tutorial site reports 2.16.0+cu132 with its own page update date, and the XGBoost source reports 3.4.2. Those packages/tutorial environments were not all executed. Source review and representative fixtures are not proofs of every mathematical claim; human content acceptance is pending.

## Numerical, regression and runtime validation

Thirty new fixtures check explicit arithmetic, invariants, shape contracts and expected failures. Examples include train-only imputation/scaling, group-disjoint CV, hand-computed metric counts, independent NB probabilities, tree impurity, forest averaging, PCA reconstruction, gradients, stable extreme-logit loss, loss reduction, causal-mask independence, train/eval behavior and optimizer-state continuation. CPU tests execute all 50 authored foundation/ML/DL examples; the original six seed snippets remain unexecuted.

Final standard suite: **42 knowledge + 12 integration + 50 numerical = 104 passing tests**. Six new retrieval contract tests cover titles, aliases, budgets/determinism, metadata-only reads, combined filters and baseline-manifest tampering. Existing assertions are preserved. The scaffold-copy fixture now shares the validator's ignored-directory set so it does not copy `.venv-ml`; an initial oversized copy was interrupted and then the suite passed after that repair.

All **11 DL examples also passed on CUDA** with explicit device selection. This is 11 additional executions of existing examples, not 11 new independent tests. Final commands, environment, output and preservation checks are in [validation evidence](evaluation/phase-2.4-validation.json); [batch evidence](evaluation/phase-2.4-batches.json) records each A–G checkpoint, and [GPU evidence](evaluation/phase-2.4-gpu-validation.json) records the separate CUDA run.

Runtime: Python 3.13.15, NumPy 2.5.1, SciPy 1.18.0, sklearn 1.9.0, PyTorch 2.9.1+cu128, CUDA 12.8 on NVIDIA GeForce RTX 3050 Laptop GPU (about 3.68 GiB exposed memory), driver 595.99.02. The project venv reuses installed system packages; it is not a fully hermetic lock. The approved local CUDA installation used checksum-verified official wheels after two interrupted streaming downloads. Existing host driver libraries are exposed only to the wrapper through ignored local symlinks; no system driver was replaced. See [runtime inventory](evaluation/phase-2.4-runtime.json) and setup in the coverage guide.

## GPU timing

Synchronized float32 matrix multiplication, 10 repeats after three warmups, CPU with four threads, TF32 disabled. Interpreter startup is excluded. The GPU-resident and transfer-inclusive measurements answer different questions.

| Matrix | CPU median ms | GPU resident ms | GPU including input/output transfers ms | Resident speedup | Transfer-inclusive speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128×128 | 0.1106 | 0.0402 | 0.1731 | 2.75× | 0.64× |
| 1024×1024 | 22.0787 | 0.9418 | 9.4838 | 23.44× | 2.33× |

The small transfer-inclusive case is slower on GPU. The 1024×1024 case is faster, but these are microbenchmarks, not a claim that the full phase, sklearn or every small training loop accelerates. Hardware contention and thermal state are uncontrolled. [Raw device results](evaluation/phase-2.4-device-results.json) include timing ranges and correctness comparisons.

## Retrieval results

| Catalog / queries | Covered / gaps | Top-1 | P@3 | Precision returned | Recall@3 | Gap FPR | Correct gap no-result | Median ms | Mean bytes / tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 / legacy 10 | 8 / 2 | 1.000 | 0.333 | 1.000 | 1.000 | 0.000 | 2/2 | 20.732 | 2675.3 / 669.3 |
| 56 / legacy 10 | 8 / 2 | 0.875 | 0.333 | 0.938 | 1.000 | 0.000 | 2/2 | 43.019 | 2936.1 / 734.5 |
| 26 / foundation 24 | 17 / 7 | 1.000 | 0.333 | 0.971 | 0.950 | 0.000 | 7/7 | 21.314 | 3435.5 / 859.4 |
| 56 / foundation 24 | 17 / 7 | 0.941 | 0.314 | 0.853 | 0.941 | 0.000 | 7/7 | 39.433 | 3681.1 / 920.8 |
| 26 / ML-DL 32 (projected gold) | 3 / 29 | 1.000 | 0.333 | 0.667 | 0.733 | 0.138 | 25/29 | 20.133 | 1419.2 / 355.5 |
| 56 / ML-DL 32 | 25 / 7 | 0.880 | 0.307 | 0.841 | 0.783 | 0.000 | 7/7 | 39.498 | 3167.4 / 792.3 |
| 56 / generated titles+aliases 104 | 104 / 0 | 1.000 | 0.333 | 0.768 | 1.000 | — | 0/0 | 38.830 | 4797.3 / 1199.7 |

The engine is unchanged, so these results measure catalog growth. Legacy/foundation labels and budgets are frozen. “Detect data leakage” now ranks the new general pipeline entry ahead of the old time-series seed; broad “variance” now ranks new ML entries outside the frozen old gold set. Thus strict old-label Top-1 declines without showing that those new answers are irrelevant. Independent expanded judgments are needed.

The expanded new set answers 22/25 supported queries with a relevant first result and returns no result for all seven unsupported/under-specified queries. The three false negatives are body-only out-of-bag wording, Vietnamese leakage wording and an indirect temporal paraphrase. MAP/mAP ambiguity remains. All 104 generated exact-title/alias checks rank their intended entry first. See [methodology and detailed limitations](evaluation/phase-2.4-retrieval.md), [raw comparisons](evaluation/phase-2.4-results.json) and the [baseline manifest](evaluation/phase-2.4-baseline.json). No held-out human labels, agent task evaluation or agent token savings were measured.

## FlowMap and Git

All seven required root maps and affected numerical-validation flow navigation reflect final state. Batch evidence and decision logs preserve the sequential A–G checkpoints. Synchronization was manual; no FlowMap automation engine, live Antigravity integration or full Mermaid rendering was implemented.

Git HEAD remains `bd37e2a828e6b43b0f82214fce4bdfadaf468897`. Phase 2.3 already had tracked modifications and untracked files; those were preserved. Phase 2.4 adds further tracked/untracked changes. The actual index remains empty; no stage, reset, discard, commit, push or history rewrite occurred. Both workflow files retain SHA-256 `f7331279c307cf865fd09336281c46a40cb381607e0bb62eac2c1aae5d324105`. Baseline entry/parser/matcher preservation and deterministic artifacts are checked in final evidence.

## Complete Phase 2.4 file inventory

The following inventory covers Phase 2.4 repository changes, separating them from preexisting Phase 2.3 changes by the recovery manifest. `.gitignore` and the static validator were modified while preparing the environment just before that manifest; they are included explicitly. Ignored venv packages/driver links and temporary authoring/download helpers are machine-local and not repository deliverables.

### Created

- `.agentix/flows/ml-dl-validation.mmd`
- `docs/evaluation/phase-2.4-baseline.json`
- `docs/evaluation/phase-2.4-batches.json`
- `docs/evaluation/phase-2.4-device-results.json`
- `docs/evaluation/phase-2.4-gpu-validation.json`
- `docs/evaluation/phase-2.4-results.json`
- `docs/evaluation/phase-2.4-retrieval.md`
- `docs/evaluation/phase-2.4-runtime.json`
- `docs/evaluation/phase-2.4-sources.json`
- `docs/evaluation/phase-2.4-validation.json`
- `docs/guides/machine-learning-deep-learning.md`
- `docs/phase-2.4-report.md`
- `requirements-ml.txt`
- `scripts/benchmark_devices.py`
- `scripts/compare_ml_dl.py`
- `scripts/ml_python.sh`
- `skills/agentix-knowledge/references/data-science/ml-feature-engineering.md`
- `skills/agentix-knowledge/references/data-science/ml-leakage-pipelines.md`
- `skills/agentix-knowledge/references/data-science/ml-preprocessing-missing.md`
- `skills/agentix-knowledge/references/deep-learning/dl-attention.md`
- `skills/agentix-knowledge/references/deep-learning/dl-autoencoders.md`
- `skills/agentix-knowledge/references/deep-learning/dl-checkpoints-inference.md`
- `skills/agentix-knowledge/references/deep-learning/dl-convolution.md`
- `skills/agentix-knowledge/references/deep-learning/dl-initialization-regularization.md`
- `skills/agentix-knowledge/references/deep-learning/dl-mlp-backprop.md`
- `skills/agentix-knowledge/references/deep-learning/dl-recurrent-networks.md`
- `skills/agentix-knowledge/references/deep-learning/dl-tensors-autograd.md`
- `skills/agentix-knowledge/references/deep-learning/dl-training-diagnostics.md`
- `skills/agentix-knowledge/references/deep-learning/dl-training-loops.md`
- `skills/agentix-knowledge/references/deep-learning/dl-transformer.md`
- `skills/agentix-knowledge/references/machine-learning/ml-anomaly-detection.md`
- `skills/agentix-knowledge/references/machine-learning/ml-bagging.md`
- `skills/agentix-knowledge/references/machine-learning/ml-classification-metrics.md`
- `skills/agentix-knowledge/references/machine-learning/ml-clustering.md`
- `skills/agentix-knowledge/references/machine-learning/ml-cross-validation.md`
- `skills/agentix-knowledge/references/machine-learning/ml-decision-trees.md`
- `skills/agentix-knowledge/references/machine-learning/ml-gradient-boosting.md`
- `skills/agentix-knowledge/references/machine-learning/ml-imbalance-calibration.md`
- `skills/agentix-knowledge/references/machine-learning/ml-learning-foundations.md`
- `skills/agentix-knowledge/references/machine-learning/ml-linear-logistic.md`
- `skills/agentix-knowledge/references/machine-learning/ml-naive-bayes.md`
- `skills/agentix-knowledge/references/machine-learning/ml-nearest-neighbors.md`
- `skills/agentix-knowledge/references/machine-learning/ml-pca-workflow.md`
- `skills/agentix-knowledge/references/machine-learning/ml-random-forest.md`
- `skills/agentix-knowledge/references/machine-learning/ml-regression-metrics.md`
- `skills/agentix-knowledge/references/machine-learning/ml-svm-kernels.md`
- `tests/knowledge/scenarios-ml-dl.json`
- `tests/knowledge/test_ml_dl.py`
- `tests/numerical/ml-dl-examples.json`
- `tests/numerical/test_ml_dl.py`

### Modified

- `.agentix/ARCHITECTURE.mmd`
- `.agentix/DECISIONS.md`
- `.agentix/FILE_MAP.json`
- `.agentix/HANDOFF.md`
- `.agentix/INDEX.md`
- `.agentix/PROJECT_CONTEXT.md`
- `.agentix/STATE.json`
- `.gitignore`
- `AI_USAGE.md`
- `CHANGELOG.md`
- `README.md`
- `docs/architecture/knowledge-library.md`
- `docs/guides/validation.md`
- `docs/roadmap.md`
- `scripts/validate_scaffold.py`
- `skills/agentix-knowledge/COVERAGE.md`
- `skills/agentix-knowledge/INDEX.md`
- `skills/agentix-knowledge/catalog.json`
- `tests/integration/test_scaffold.py`

## Limitations and remaining scope

These are mechanism-level foundations with small fixtures, not comprehensive framework courses, formal proofs or production model benchmarks. XGBoost/LightGBM/CatBoost packages, large datasets, distributed training, mixed-precision training, production serving, real-world calibration and general exact-resume behavior remain untested. Original seed snippets remain unexecuted. Only the recorded runtime and one GPU were tested. GPU examples do not guarantee cross-device bitwise identity.

Search is lexical, metadata-only and English-oriented; the documented acronym, paraphrase and budget limits remain. Source labels and relevance judgments are implementation-authored, with human acceptance pending. Full Mermaid rendering, live Antigravity integration and automatic map freshness remain unverified. No agent efficiency guarantee is inferred from returned bytes or tokens.

## Suggested atomic Conventional Commits

No approval to stage or commit is implied. Keep the existing Phase 2.3 work distinct first using its report and recovery manifest; do not stage all files indiscriminately.

1. `feat(knowledge): add machine learning and deep learning foundations` — 30 entries, allowlisted examples, source evidence, optional requirements and generated artifacts.
2. `test(knowledge): compare expanded retrieval against preserved baseline` — new scenarios/contracts, baseline snapshot checks, comparison runner and evaluation evidence.
3. `feat(validation): support optional CUDA example checks` — project wrapper, device runner/evidence and environment exclusions; do not commit the venv or driver links.
4. `docs(agentix): record phase 2.4 completion and handoff` — coverage/report, complete inventory, README/usage/changelog/roadmap and manual maps.

Review cross-file dependencies when staging so each commit remains valid; existing Phase 2.3 commits need explicit approval as well.

## Next milestone

**Phase 2.5 — Specialized AI: Reinforcement Learning, Computer Vision, NLP and Time Series.** Extend real task recipes on the tested foundations, keep CPU execution available, use GPU only where measured work benefits, and obtain independent relevance/content review before interpreting the current small evaluation as general quality evidence.
