# Mathematics and statistics foundation

Phase 2.3 coverage plan, 2026-12-20. Existing taxonomy nodes remain unchanged. A populated domain is not an exhaustive curriculum. Entry IDs below become retrievable only after source review, example execution and catalog generation; planned IDs are not related-entry references.

| Batch | Modular entries | Coverage |
|---|---|---|
| A | math-linear-maps; math-projections; math-svd-pca; math-factorization-conditioning | Scalars/vectors/matrices/tensors; operations, independence/basis/rank/maps; inverse/pseudoinverse/norms/orthogonality; eig/SVD/PCA; QR/Cholesky/SPD/conditioning |
| B | math-calculus-backprop; math-gradient-optimizers; math-constrained-optimization | Limits/continuity/derivatives/partials/chain rule/gradient/Jacobian/Hessian/Taylor/autodiff; objective/convexity/GD/SGD/minibatch/momentum/RMSProp/Adam/AdamW/Newton/constraints/Lagrange/rates/stability |
| C | math-information-theory; math-stable-numerics; math-graphs | Information/entropy/cross-entropy/KL/MI; floats/precision/overflow/underflow/logsumexp/softmax/differences/error/vectorization; sets/relations/counting/graphs/adjacency/traversal/connectivity/DAGs |
| D | stats-probability; stats-discrete-distributions; stats-continuous-distributions | Events/Bayes/independence/RVs/PMF/PDF/CDF/moments/covariance/correlation/LLN/CLT; all twelve requested distributions |
| E | stats-descriptive; stats-estimation | Location/spread/quantiles/shape/robust/outliers; population/sample/sampling/estimator/MLE/MAP/bias/variance/CI/bootstrap |
| F | stats-hypothesis-tests; stats-bayesian | Null/alternative/p/errors/power/effect/z/t/chi-square/ANOVA/ranks/multiplicity; prior/likelihood/posterior/predictive/conjugacy/decisions |
| G | stats-regression; stats-experiments; stats-monte-carlo | OLS/logistic/residuals/multicollinearity/confounding; randomization/A-B/power/sample size/causality; RNG/seed/reproducibility/uncertainty |

## Notation and evidence conventions

Entries define symbols before formulas. Real-valued arrays and natural logarithms are the default; each exception is explicit. Vectors are mathematical columns, while examples state NumPy axis conventions. Probability distribution parameterizations explicitly distinguish rates from scales. Sample variance uses `ddof=1` when estimating population variance.

Source metadata records exact checked sections, URL, version/edition, access date and claim mapping. Documentation scope and tested runtime scope are different: NumPy 2.4 / SciPy 1.16.2 sources do not establish all-version compatibility. Optional numerical tests run with the installed NumPy 2.5.1 and SciPy 1.18.0. Retrieval remains standard-library-only. Examples are educational calculations, not production training recipes.

Run `python3 -m unittest discover -s tests/numerical -v` separately from search regressions. This executes the single Python block in each repository-authored foundation entry. Do not execute code from untrusted retrieved references. A passing example establishes its assertions under the recorded environment, not a proof of the full entry or a successful end-to-end application.

## Planned connections and depth gaps

The generated [coverage tracker](../../skills/agentix-knowledge/COVERAGE.md) remains the domain-level source of truth. This topic-level companion records missing depth without inventing related-entry IDs:

- Machine Learning: full PCA workflow, Naive Bayes, statistical learning, decision trees and model selection.
- Deep Learning: MLP/backpropagation framework implementation, optimizer recipes, classification calibration and VAE KL objectives. The existing CNN seed is a valid foundation link.
- Reinforcement Learning: returns/expectation and policy KL constraints connect to the existing PPO/DQN seed; derivations and training remain future work.
- Time Series: lagged covariance motivates autocorrelation, but stationarity tests and dependent-sample inference require dedicated entries. Existing temporal validation remains the retrieval target for leakage.
- Graph ML: GNN message passing and spectral graph methods remain planned. DAG foundations connect to the existing ETL seed.
- Advanced mathematics/statistics: formal convergence proofs, measure theory, matrix calculus conventions beyond real arrays, high-dimensional inference, sequential testing, causal identification, MCMC and variance reduction.
- SQL optimization and ML deployment/monitoring remain unsupported retrieval topics.

## Batch checkpoints

See the Phase 2.3 report and current `.agentix/STATE.json` for completed batches and executed checks. FlowMap synchronization is manual.
