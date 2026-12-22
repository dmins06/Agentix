# Research, Scientific Computing, Visualization & Advanced Data Science Guide

Coverage guide for the **24 Phase 2.9 entries** spanning `research` (5), `data-visualization` (2), 12 `specialized/*` sub-domains (12), `data-science` (+1), and 4 `software-engineering/*` sub-domains (4).

## 1. Research & Scientific Computing (`research/`)

- [`research-methodology-reproducibility`](../../skills/agentix-knowledge/references/research/research-methodology-reproducibility.md): Research lifecycle, falsifiability, validity threats, provenance, and reproducibility checklists.
- [`research-experimental-design`](../../skills/agentix-knowledge/references/research/research-experimental-design.md): Controls, ablations, factorial/sensitivity analysis, leakage traps, and multi-seed fairness.
- [`research-statistical-evaluation`](../../skills/agentix-knowledge/references/research/research-statistical-evaluation.md): Cohen's $d$, Cliff's delta, bootstrap CIs, Wilcoxon, Friedman, McNemar, Holm, and Benjamini-Hochberg FDR.
- [`research-scientific-computing-arrays`](../../skills/agentix-knowledge/references/research/research-scientific-computing-arrays.md): NumPy broadcasting/dtypes, SciPy sparse formats, direct/iterative solvers, and conditioning.
- [`research-numerical-integration-odes`](../../skills/agentix-knowledge/references/research/research-numerical-integration-odes.md): Quadrature (`quad`), cubic splines, `brentq`, nonlinear optimization, and RK45 vs stiff BDF (`solve_ivp`).

## 2. Data Visualization (`data-visualization/`)

- [`viz-principles-chart-selection`](../../skills/agentix-knowledge/references/data-visualization/viz-principles-chart-selection.md): Perceptual encoding, chart selection, Simpson's paradox, truncated axes, and colorblind-safe palettes.
- [`viz-python-matplotlib-dashboards`](../../skills/agentix-knowledge/references/data-visualization/viz-python-matplotlib-dashboards.md): Headless Matplotlib 3.11.1 (`Agg`) OO API, error bands, small multiples, plus conceptual Seaborn/Plotly/BI trade-offs.

## 3. Specialized AI, Data Science & Engineering Domains

- **Graph ML & GNNs:** [`graph-ml-foundations`](../../skills/agentix-knowledge/references/graph-machine-learning/graph-ml-foundations.md), [`gnn-message-passing`](../../skills/agentix-knowledge/references/graph-neural-networks/gnn-message-passing.md)
- **RecSys, Causal & Survival:** [`recsys-collaborative-ranking`](../../skills/agentix-knowledge/references/recommender-systems/recsys-collaborative-ranking.md), [`causal-inference-methods`](../../skills/agentix-knowledge/references/causal-inference/causal-inference-methods.md), [`survival-kaplan-meier-cox`](../../skills/agentix-knowledge/references/survival-analysis/survival-kaplan-meier-cox.md)
- **Geospatial, OR & Anomaly:** [`geospatial-crs-spatial-analysis`](../../skills/agentix-knowledge/references/geospatial-data-science/geospatial-crs-spatial-analysis.md), [`or-linear-integer-routing`](../../skills/agentix-knowledge/references/operations-research/or-linear-integer-routing.md), [`anomaly-detection-advanced`](../../skills/agentix-knowledge/references/anomaly-detection/anomaly-detection-advanced.md)
- **Interdisciplinary & Business Analytics:** [`robotics-state-estimation-control`](../../skills/agentix-knowledge/references/robotics/robotics-state-estimation-control.md), [`multimodal-alignment-fusion`](../../skills/agentix-knowledge/references/multimodal-ai/multimodal-alignment-fusion.md), [`edge-computing-federated-iot`](../../skills/agentix-knowledge/references/edge-computing/edge-computing-federated-iot.md), [`bioinformatics-omics-ml`](../../skills/agentix-knowledge/references/bioinformatics/bioinformatics-omics-ml.md), [`ds-business-analytics-uplift`](../../skills/agentix-knowledge/references/data-science/ds-business-analytics-uplift.md)
- **Software Engineering Foundations:** [`se-python-ds-packaging`](../../skills/agentix-knowledge/references/programming/se-python-ds-packaging.md), [`se-testing-data-ml-systems`](../../skills/agentix-knowledge/references/testing/se-testing-data-ml-systems.md), [`se-git-cicd-reproducible-builds`](../../skills/agentix-knowledge/references/devops/se-git-cicd-reproducible-builds.md), [`se-debugging-ml-data-pipelines`](../../skills/agentix-knowledge/references/troubleshooting/se-debugging-ml-data-pipelines.md)

## Verification boundaries

- **Executed locally:** All 24 self-contained CPU Python examples using stdlib, NumPy 2.5.1, SciPy 1.18.0, scikit-learn 1.9.0, statsmodels 0.15.0, pandas 3.0.3, and Matplotlib 3.11.1 (`Agg`).
- **Conceptual only (not installed):** Seaborn, Plotly, Jupyter, NetworkX, PyTorch Geometric, lifelines, GeoPandas, OR-Tools, Biopython, SHAP, and pytest.
