# Machine Learning & Deep Learning coverage

Phase 2.4 adds 30 reviewed entries: three in data-science, sixteen in machine-learning and eleven in deep-learning. The catalog now contains 56 verified entries, zero drafts; taxonomy/schema remain unchanged (44 nodes, 23 groups). Human acceptance is separate.

## Batch inventory

| Batch | Entry | Scope |
| --- | --- | --- |
| A | [ml-learning-foundations](../../skills/agentix-knowledge/references/machine-learning/ml-learning-foundations.md) | Learning paradigms, generalization and bias-variance |
| A | [ml-preprocessing-missing](../../skills/agentix-knowledge/references/data-science/ml-preprocessing-missing.md) | Data preprocessing and missing values |
| A | [ml-feature-engineering](../../skills/agentix-knowledge/references/data-science/ml-feature-engineering.md) | Feature engineering, scaling and encoding |
| A | [ml-leakage-pipelines](../../skills/agentix-knowledge/references/data-science/ml-leakage-pipelines.md) | Data leakage and reproducible pipelines |
| B | [ml-linear-logistic](../../skills/agentix-knowledge/references/machine-learning/ml-linear-logistic.md) | Linear and logistic regression implementation |
| B | [ml-svm-kernels](../../skills/agentix-knowledge/references/machine-learning/ml-svm-kernels.md) | Support Vector Machines and kernel methods |
| B | [ml-nearest-neighbors](../../skills/agentix-knowledge/references/machine-learning/ml-nearest-neighbors.md) | K-Nearest Neighbors classification and regression |
| B | [ml-naive-bayes](../../skills/agentix-knowledge/references/machine-learning/ml-naive-bayes.md) | Naive Bayes and conditional independence |
| C | [ml-decision-trees](../../skills/agentix-knowledge/references/machine-learning/ml-decision-trees.md) | Decision Trees and splitting criteria |
| C | [ml-random-forest](../../skills/agentix-knowledge/references/machine-learning/ml-random-forest.md) | Random Forest training and evaluation |
| C | [ml-bagging](../../skills/agentix-knowledge/references/machine-learning/ml-bagging.md) | Bagging and ensemble variance reduction |
| C | [ml-gradient-boosting](../../skills/agentix-knowledge/references/machine-learning/ml-gradient-boosting.md) | Gradient Boosting, XGBoost and histogram implementations |
| D | [ml-clustering](../../skills/agentix-knowledge/references/machine-learning/ml-clustering.md) | K-Means, hierarchical clustering and DBSCAN |
| D | [ml-pca-workflow](../../skills/agentix-knowledge/references/machine-learning/ml-pca-workflow.md) | PCA and dimensionality reduction workflows |
| D | [ml-anomaly-detection](../../skills/agentix-knowledge/references/machine-learning/ml-anomaly-detection.md) | Anomaly detection and novelty scoring |
| E | [ml-classification-metrics](../../skills/agentix-knowledge/references/machine-learning/ml-classification-metrics.md) | Classification metrics and decision thresholds |
| E | [ml-regression-metrics](../../skills/agentix-knowledge/references/machine-learning/ml-regression-metrics.md) | Regression metrics and residual diagnostics |
| E | [ml-cross-validation](../../skills/agentix-knowledge/references/machine-learning/ml-cross-validation.md) | Cross-validation and hyperparameter optimization |
| E | [ml-imbalance-calibration](../../skills/agentix-knowledge/references/machine-learning/ml-imbalance-calibration.md) | Imbalanced learning, calibration and sampling |
| F | [dl-mlp-backprop](../../skills/agentix-knowledge/references/deep-learning/dl-mlp-backprop.md) | MLP forward propagation and backpropagation |
| F | [dl-convolution](../../skills/agentix-knowledge/references/deep-learning/dl-convolution.md) | CNN convolution, padding, stride and pooling |
| F | [dl-recurrent-networks](../../skills/agentix-knowledge/references/deep-learning/dl-recurrent-networks.md) | RNN, LSTM and GRU sequence modeling |
| F | [dl-attention](../../skills/agentix-knowledge/references/deep-learning/dl-attention.md) | Attention and self-attention mechanisms |
| F | [dl-transformer](../../skills/agentix-knowledge/references/deep-learning/dl-transformer.md) | Transformer architecture and sequence masks |
| F | [dl-autoencoders](../../skills/agentix-knowledge/references/deep-learning/dl-autoencoders.md) | Autoencoders and Variational Autoencoders |
| G | [dl-tensors-autograd](../../skills/agentix-knowledge/references/deep-learning/dl-tensors-autograd.md) | PyTorch tensors, autograd and device management |
| G | [dl-training-loops](../../skills/agentix-knowledge/references/deep-learning/dl-training-loops.md) | Dataset, DataLoader and training loops |
| G | [dl-initialization-regularization](../../skills/agentix-knowledge/references/deep-learning/dl-initialization-regularization.md) | Initialization, normalization and regularization |
| G | [dl-training-diagnostics](../../skills/agentix-knowledge/references/deep-learning/dl-training-diagnostics.md) | Training diagnostics and numerical debugging |
| G | [dl-checkpoints-inference](../../skills/agentix-knowledge/references/deep-learning/dl-checkpoints-inference.md) | Reproducibility, checkpoints and inference correctness |

## Connections and scope

Entries link to existing mathematics/statistics foundations and earlier entries in their batch order; all related IDs resolve. Linear algebra feeds PCA, kernels and tensor shapes; probability supports NB and calibration; calculus supports autograd; information theory supports losses and VAE; experimental design supports leakage-free evaluation. The original CNN seed remains unchanged. Future task depth in CV/NLP/Time Series/RL, large-model training, distributed execution, production serving and causal inference remains planned through the existing taxonomy/roadmap rather than nonexistent related IDs.

Every new entry contains a problem/mechanism explanation, notation and equations, decision guidance, pitfalls, one authored executable example and source claim mappings. Examples use tiny synthetic data with explicit assertions; no dataset was downloaded. XGBoost's objective is reviewed, but its package and LightGBM/CatBoost are not executed. The examples do not establish dataset-level model quality or prove every theorem.

## Runtime and execution

Tested: Python 3.13.15, NumPy 2.5.1, SciPy 1.18.0, scikit-learn 1.9.0 and PyTorch 2.9.1+cu128. PyTorch documentation is version 2.9; sklearn documentation resolves to 1.9.1. Other source versions appear in the ledger. These labels are not interchangeable with runtime versions.

The project environment `.venv-ml` reuses installed numerical packages through `--system-site-packages`; it is not a fully isolated dependency lock. PyTorch CPU installation was approved first, then the user requested CUDA. The installed CUDA 12.8 build also supports CPU. Packages remain local to the ignored environment; no system driver change occurred. The original 26 entries and both workflow copies remain unchanged.

```sh
# All 50 authored numerical examples on CPU (20 foundation + 30 new).
AGENTIX_DEVICE=cpu scripts/ml_python.sh -m unittest discover -s tests/numerical -v

# The same 11 DL examples on CUDA; an unavailable GPU fails explicitly.
AGENTIX_DEVICE=cuda CUBLAS_WORKSPACE_CONFIG=:4096:8 scripts/ml_python.sh -m unittest discover -s tests/numerical -p test_ml_dl.py -k test_dl_ -v

# Synchronized compute-only and transfer-inclusive device timing.
scripts/ml_python.sh scripts/benchmark_devices.py
```

The wrapper uses the project Python and bounds BLAS/OpenMP threads. In this sandbox, NVIDIA device nodes existed but the default loader did not expose libcuda. Local symlinks in `.venv-ml/lib/nvidia-driver` point to the matching host driver libraries under `/run/host/usr/lib/x86_64-linux-gnu`; the wrapper adds only that local directory to its child loader path. On a normally configured machine no links are needed. Do not copy driver libraries from an unrelated driver version.

For a fresh environment, obtain approval before installing dependencies. Create a venv, choose the official PyTorch CPU or CUDA wheel appropriate to the machine, then install the optional packages in `requirements-ml.txt`. A CPU-only wheel suffices for the standard suite; CUDA is an explicitly selected extra. No automatic driver discovery/installation service was added.

## Evidence and limits

See [sources](../evaluation/phase-2.4-sources.json), [batch checks](../evaluation/phase-2.4-batches.json), [GPU checks](../evaluation/phase-2.4-gpu-validation.json), [runtime inventory](../evaluation/phase-2.4-runtime.json), [device measurements](../evaluation/phase-2.4-device-results.json) and the [final report](../phase-2.4-report.md). Original seed snippets, full Mermaid rendering, live Antigravity integration, independent human labels and controlled agent savings remain untested. Reproducibility is scoped to the recorded runtime and explicit assertions, not bitwise identity between CPU and CUDA.
