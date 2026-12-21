# Phase 2.3 — Mathematics & Statistics Knowledge Foundation

Implemented 2026-12-20; final validation and handoff completed 2026-12-21, within the documented foundation scope. Human acceptance remains pending. Workflow v1.2 and the global installation are unchanged; no commit or push was performed.

## Implementation and coverage

Added 20 modular entries, bringing the library to **26 verified, zero draft** entries. The taxonomy remains **44 nodes and 23 groups**. All new entries define notation and assumptions, connect formulas to mechanisms/applications, include an executable Python example, explain mistakes/limitations, and carry source and related-entry metadata.

| Batch | New entries | Coverage |
|---|---:|---|
| A | 4 | Linear maps/tensors/rank; norms/projections/inverse/pseudoinverse; eig/SVD/PCA; QR/Cholesky/SPD/conditioning |
| B | 3 | Calculus/chain rule/Jacobian/Hessian/Taylor/backprop; GD/SGD/minibatch/momentum/RMSProp/Adam/AdamW; convex/Newton/constrained optimization |
| C | 3 | Entropy/cross-entropy/KL/MI; floating-point/stable softmax/logsumexp/differences; sets/counting/graphs/traversal/DAGs |
| D | 3 | Probability/Bayes/moments/LLN/CLT; four discrete and eight continuous distributions with parameters and limitations |
| E | 2 | Descriptive/robust summaries; sampling/MLE/MAP/bias/variance/confidence intervals/bootstrap |
| F | 2 | Hypothesis tests/power/effects/multiplicity; Bayesian conjugacy/prediction/decisions |
| G | 3 | OLS/logistic/residual assumptions; experiments/A-B/power/sample size; Monte Carlo/RNG/reproducibility |

Ten entries belong to Mathematics and ten to Probability & Statistics. The original six cross-domain seeds are preserved. [Detailed coverage and planned links](guides/mathematics-statistics.md) complements the generated [domain tracker](../skills/agentix-knowledge/COVERAGE.md). Related-entry IDs resolve; planned ML, VAE, Naive Bayes, GNN and deeper time-series material remains in the coverage guide instead of broken links.

## Source verification evidence

The 20 new entries contain **76 source records across 74 distinct URLs**, with actual access date 2026-12-20. The [source-review ledger](evaluation/foundation-source-review.json) maps checked sections and claims to entry IDs. Evidence comes from NumPy/SciPy/Python/scikit-learn/PyTorch documentation, NIST, MIT, Stanford, Berkeley, OpenStax and the Pishro-Nik textbook. Explanations and examples are original; no textbook or documentation mirror was added.

Versioned documentation includes NumPy 2.4, SciPy 1.16.2, scikit-learn 1.6.1 and PyTorch 2.9. Source versions are separate from the executed environment: **Python 3.13.15, NumPy 2.5.1, SciPy 1.18.0**, CPU/float64 examples. No packages were installed; numerical dependencies were already present. The optional requirements file records tested versions and does not change retrieval dependencies.

Some direct source requests failed with HTTP 403 or PDF extraction errors. Accessible browser extraction or alternate authoritative sources supplied the sections actually cited. There are no unresolved access gaps for the cited entries; broad source correctness, reuse rights and future availability are not automatically certified. No entry was promoted solely because metadata validated. The current user brief authorizes these reviewed foundation promotions; human content acceptance and future promotions remain separate.

## Mathematical validation

**20 numerical example tests passed**, separate from retrieval tests. The suite executes the single authored Python block in each foundation entry. It does not execute arbitrary retrieved references.

| Evidence type | Representative checks |
|---|---|
| Linear algebra | Hand-computed rectangular product; rank; minimum-norm least squares; residual orthogonality; projector symmetry/idempotence; eigen/SVD/PCA reconstruction; QR/Cholesky; known condition number and indefinite rejection |
| Calculus/optimization | Analytical neuron/logistic gradients versus central differences; quadratic Taylor identity; GD convergence; first AdamW step; Newton and equality-constrained known solutions |
| Numerics/information | Extreme-logit normalized softmax and finite log loss; entropy/KL/cross-entropy identities and disjoint support; floating-point rounding |
| Probability/statistics | Bayes arithmetic; expected value/variance; finite mass sums; seven density integrals and quantile inversions; mean CI against independent numeric values; Welch test and BH correction |
| Bayesian/simulation | Conjugate posterior versus numerical quadrature; predictive mean/credible mass; power calculation; repeatable bootstrap and Monte Carlo streams; analytical simulation uncertainty |
| Discrete mathematics | Combinatorial counts, BFS distances, unreachable vertex, topological precedence and cycle rejection |

Tolerances are explicit in examples: typically 1e-12 for small algebraic identities, looser finite-difference/integration tolerances, and a stated statistical tolerance for Monte Carlo. These representative checks do **not** prove every formula, convergence theorem, confidence procedure, sampling assumption or end-to-end application. Original seed snippets remain unexecuted.

## Regression and artifact validation

- 36 knowledge tests passed, preserving all 28 baseline tests and adding seven relevance tests plus one metric-summary test.
- 12 integration tests passed, preserving the ten original scaffold regressions and two real-library CLI checks.
- 20 numerical tests passed: **68 tests total**, with no skips.
- Knowledge validation, deterministic index checks and scaffold validation passed. Catalog rebuilds produce byte-identical generated files; selected-body digest checks, exact filters, aliases, ordering and byte budgets remain covered.
- Workflow/global byte comparison and recorded SHA-256 passed. Git whitespace review and final artifact-digest comparison passed.

Executed commands are recorded in [STATE.json](../.agentix/STATE.json) and [validation evidence](evaluation/phase-2.3-validation.json). No full Mermaid rendering, Python-version matrix, live Antigravity integration or complete agent task evaluation was run.

## Retrieval investigation and results

Root cause: any positive token score admitted an entry, so “model” in a summary was enough for an unsupported deployment/monitoring request. Multiword queries now require topical title/alias/tag evidence and either two focused token matches, half-query coverage or a complete alias phrase. Whole-query title/alias matches and single-word exploration are preserved. Ranking weights and tie-breaking are unchanged.

Synthetic orchard fixtures test the rule independently of the actual library vocabulary. The ten original relevance sets are unchanged; 24 additional scenarios were declared before matcher edits. They are implementation-agent judgments, not independent held-out labels. [Evaluation methodology and results](evaluation/phase-2.3-retrieval.md) and [raw comparisons](evaluation/phase-2.3-results.json) distinguish matcher changes from catalog growth.

| Comparison | Top-1 | P@3 | Precision returned | Recall@3 | Unsupported FPR | Gap no-results | Median ms | Mean bytes | Estimated tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original matcher / 6 entries / legacy 10 | 1.000 | 0.333 | 0.646 | 1.000 | 0.500 | 1/2 | 6.225 | 4774.8 | 1194.0 |
| Revised matcher / 6 entries / legacy 10 | 1.000 | 0.333 | 1.000 | 1.000 | 0.000 | 2/2 | 5.727 | 2675.3 | 669.3 |
| Original matcher / 26 entries / legacy 10 | 1.000 | 0.333 | 0.583 | 1.000 | 0.500 | 1/2 | 21.260 | 5497.8 | 1374.8 |
| Revised matcher / 26 entries / legacy 10 | 1.000 | 0.333 | 1.000 | 1.000 | 0.000 | 2/2 | 22.234 | 2675.3 | 669.3 |
| Original matcher / 26 entries / foundation 24 | 1.000 | 0.333 | 0.824 | 0.950 | 0.429 | 4/7 | 22.626 | 4842.7 | 1211.3 |
| Revised matcher / 26 entries / foundation 24 | 1.000 | 0.333 | 0.971 | 0.950 | 0.000 | 7/7 | 25.042 | 3435.5 | 859.4 |

All ten requested foundation questions return their relevant entry first. The unsupported monitoring query now clearly returns no match. Remaining measured limitations include the MAP/mAP acronym collision and broad “variance” recall of 1/7 under the fixed budget and metadata-only index. Precision@3 deliberately counts unfilled slots, whereas precision returned does not. Historical reports remain unchanged; the original matcher/catalog rerun reproduces output sizes, with timing variation. No controlled agent token savings are claimed.

## Created and modified files

- Created 20 entry files under `skills/agentix-knowledge/references/mathematics/` and `references/probability-statistics/`; regenerated `catalog.json`, `INDEX.md` and `COVERAGE.md`.
- Added `tests/numerical/test_foundation.py`, `requirements-numerical.txt`, `tests/knowledge/test_relevance.py` and `tests/knowledge/scenarios-foundation.json`; extended `tests/knowledge/test_benchmark.py`.
- Modified `skills/agentix-knowledge/scripts/search.py` and `scripts/benchmark_knowledge.py`; added `scripts/compare_retrieval.py`. The parser, schema, taxonomy and original seed bodies remain unchanged.
- Added this report, the foundation guide, retrieval evaluation/raw results, source-review ledger and validation evidence under `docs/`. Updated README, AI_USAGE, CHANGELOG, roadmap, search/validation guides and knowledge architecture.
- Manually synchronized all seven required `.agentix` root maps, ingestion/search/source-verification flows and a new foundation-validation flow. No FlowMap automation engine was implemented.

## FlowMap and Git state

Each completed content batch rebuilt/validated the catalog, tested title retrieval and updated maps/handoff; the checkpoints below record that progression. Final maps describe actual content, tests, gaps, matcher behavior and next steps. Freshness is manually reviewed, not automatically proven.

At recovery the working tree was clean on `main`, tracking `origin/main`, with existing foundation commit `bd37e2a828e6b43b0f82214fce4bdfadaf468897`. Earlier unborn-branch statements were stale. Current work consists of tracked modifications and new untracked Phase 2.3 files; the real staging index is unchanged. No user changes were discarded, no reset/rewrite occurred, and no commit/push was made.

## Limitations and remaining gaps

The foundation covers every requested topic at an introductory/intermediate mechanism level, not textbook completeness. Formal proofs, deep autodiff/framework implementations, general optimizer convergence, high-dimensional inference, dependent-data methods, sequential testing, causal identification, MCMC and graph neural networks remain planned. SQL optimization and model serving/monitoring still have no task entry.

Search remains lexical and English-oriented; aliases may collide, summary-only requests may be rejected and body-only knowledge may be missed. Whole-record metadata can consume the output budget. Source verification is scoped and mathematical examples are representative. No general retrieval-quality or agent-efficiency guarantee follows from these small tests. Human review is pending.

## Suggested atomic Conventional Commits

The existing foundation is already committed; it does not need another initial commit. Subject to later explicit approval, separate the new work as:

1. `feat(knowledge): add mathematics and statistics foundations` — entries, numerical suite/optional requirements, generated artifacts, coverage/source evidence and associated documentation.
2. `fix(search): require topical evidence for multiword queries` — matcher, relevance/metric regressions, scenarios, comparison runner and evaluation evidence.
3. `docs(agentix): record phase 2.3 completion and handoff` — final maps, report, README/AI_USAGE/changelog and next milestone. Check references against the prior two commits when staging.

No staging, commit or push approval is implied by these suggestions.

## Recommended next milestone

**Phase 2.4 — Machine Learning & Deep Learning.** Build on the tested foundation with regression/classification workflows, PCA, validation/model selection, MLP/backpropagation and training/evaluation examples. Use real tasks, independently judged retrieval queries and explicit source/runtime evidence. Defer end-to-end token-saving claims until a controlled agent comparison.

## Batch evidence

- Batch A: 4 foundation entries verified cumulatively; 4 numerical example tests passed; metadata, generated artifacts and exact-title retrieval passed. Next: calculus and optimization.
- Batch B: 7 foundation entries verified cumulatively; 7 numerical example tests passed; metadata, generated artifacts and exact-title retrieval passed. Next: information theory, stable numerics and graphs.
- Batch C: 10 foundation entries verified cumulatively; 10 numerical example tests passed; metadata, generated artifacts and exact-title retrieval passed. Next: probability and distribution assumptions.
- Batch D: 13 foundation entries verified cumulatively; 13 numerical example tests passed; metadata, generated artifacts and exact-title retrieval passed. Next: descriptive statistics and estimation.
- Batch E: 15 foundation entries verified cumulatively; 15 numerical example tests passed; metadata, generated artifacts and exact-title retrieval passed. Next: hypothesis tests and Bayesian inference.
- Batch F: 17 foundation entries verified cumulatively; 17 numerical example tests passed; metadata, generated artifacts and exact-title retrieval passed. Next: regression, randomized experiments and simulation.
- Batch G: 20 foundation entries verified cumulatively; 20 numerical example tests passed; metadata, generated artifacts and exact-title retrieval passed. Next: retrieval relevance regression and benchmark comparison.
