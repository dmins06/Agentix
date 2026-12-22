# Phase 2.9 — Research, Scientific Computing, Visualization & Advanced Data Science

Completed **2026-12-22**. Added **24 source-verified entries**, populating `research` (5), `data-visualization` (2), all **12 `specialized/*` sub-domains** (12), `data-science` (+1), and 4 priority `software-engineering/*` sub-domains (`programming`, `testing`, `devops`, `troubleshooting`).

## 1. Delivered Entries (24)

- **Research & Scientific Computing (5):** `research-methodology-reproducibility`, `research-experimental-design`, `research-statistical-evaluation` (Wilcoxon, Friedman, McNemar, Holm, BH-FDR), `research-scientific-computing-arrays` (SciPy sparse CSR/CSC, `spsolve`/`cg`, conditioning), `research-numerical-integration-odes` (`quad`, splines, `brentq`, `minimize`, `solve_ivp` RK45 vs stiff BDF).
- **Data Visualization (2):** `viz-principles-chart-selection`, `viz-python-matplotlib-dashboards` (headless Matplotlib 3.11.1 `Agg` → PNG bytes verified in memory).
- **Specialized AI & DS (12 + 1):** `graph-ml-foundations`, `gnn-message-passing`, `recsys-collaborative-ranking`, `causal-inference-methods`, `survival-kaplan-meier-cox`, `geospatial-crs-spatial-analysis`, `or-linear-integer-routing`, `anomaly-detection-advanced`, `robotics-state-estimation-control`, `multimodal-alignment-fusion`, `edge-computing-federated-iot`, `bioinformatics-omics-ml`, `ds-business-analytics-uplift`.
- **Software Engineering Priority Gaps (4):** `se-python-ds-packaging`, `se-testing-data-ml-systems`, `se-git-cicd-reproducible-builds`, `se-debugging-ml-data-pipelines`.

See [Research & Advanced Data Science guide](guides/research-advanced-data-science.md) and source ledger [phase-2.9-sources.json](evaluation/phase-2.9-sources.json) (**49 claim-mapped records, 36 unique verified HTTPS URLs**).

## 2. Validation Results

- `tests/numerical/test_phase_2_9.py`: **24/24 CPU tests PASS** covering PageRank, GCN/GAT/GraphSAGE, ALS/BPR nDCG, IPW/DiD, Kaplan-Meier/log-rank/Cox/c-index, Haversine/Moran's I, HiGHS LP/assignment/2-opt TSP, IsolationForest/LOF/Mahalanobis, Kalman/PID anti-windup, CLIP InfoNCE, FedAvg, k-mer/BH-FDR, RFM/uplift, headless Matplotlib `Agg`, `pyproject.toml`, testing, CI/CD, and debugging.
- Phase 2.9 retrieval group (24 frozen scenarios in [final-retrieval-results.json](evaluation/final-retrieval-results.json)): Top-1 **1.000**, MRR **1.000**, nDCG@3 **1.000**, Recall@3 **1.000**.

## 3. Conceptual vs. Executed Boundaries

Uninstalled libraries (`Seaborn`, `Plotly`, `Jupyter`, `NetworkX`, `PyTorch Geometric`, `lifelines`, `GeoPandas`, `OR-Tools`, `Biopython`, `SHAP`, `pytest`) are referenced conceptually only; executable snippets rely strictly on Python 3.13.15 stdlib, NumPy 2.5.1, SciPy 1.18.0, scikit-learn 1.9.0, statsmodels 0.15.0, pandas 3.0.3, and Matplotlib 3.11.1.
