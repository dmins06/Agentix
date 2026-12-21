# Phase 2.5 — Specialized AI Knowledge Library

## 1. Executive summary

Completed **2026-12-21** across all four sequential milestones: Computer Vision (2.5.1), Natural Language Processing (2.5.2, including Vietnamese NLP), Reinforcement Learning (2.5.3), and Time Series Analysis & Forecasting (2.5.4). Added **33 source-verified entries** to the preserved 56-entry Phase 2.4 library, bringing the catalog to **89 verified entries and 0 draft entries** across the unchanged 44-node, 23-group taxonomy.

All 56 preexisting entries, the lexical search engine, the metadata schema, and both repository and global copies of **Diminn Development Workflow v1.2** remain unchanged. Standard CPU tests increased from 104 to **142 passing tests (0 failures, 0 skips)**, plus **21 passing CUDA PyTorch example executions** (10 new Phase 2.5 + 11 preserved Phase 2.4) and **3 synchronized CPU vs CUDA inference microbenchmarks** on the local NVIDIA GeForce RTX 3050 Laptop GPU. No staging, commit, push, package installation, or dataset download was performed. Human content acceptance remains pending.

## 2. Completed milestones

| Milestone | Domain | New entries | Preserved seeds | Domain total | Core coverage |
| --- | --- | ---: | ---: | ---: | --- |
| 2.5.1 | `computer-vision` | 10 | 1 (`cv-coco-metrics`) | 11 | Image tensors/color spaces/Otsu; filtering/edges/morphology; augmentation/pinhole geometry; CNN families & ViT; transfer learning/imbalance; boxes/IoU/NMS/AP; Faster R-CNN/SSD/YOLO/DETR (4GB VRAM); FCN/U-Net/DeepLab/Mask R-CNN/SAM; Dice/mIoU/Boundary F1; SORT/Kalman/optical flow/pose/OCR/CLIP/edge CV |
| 2.5.2 | `nlp` | 8 | 0 | 8 | Unicode/tokenization/BoW/TF-IDF; Vietnamese NFC/word segmentation/PhoBERT; Word2Vec/GloVe/FastText/contextual embeddings/cosine; seq2seq/teacher forcing/padding & causal masks; BERT/RoBERTa/DistilBERT/GPT/T5/PhoBERT; classification/sentiment/BIO NER; translation/summarization/QA/RRF retrieval; F1/perplexity/BLEU/ROUGE/BERTScore/EM/MRR/leakage |
| 2.5.3 | `reinforcement-learning` | 8 | 1 (`rl-ppo-dqn`) | 9 | MDPs/POMDPs/returns/Bellman equations; bandits/\(\epsilon\)-greedy/Policy & Value Iteration; Monte Carlo/TD(0)/SARSA/Expected SARSA/Q-Learning; DQN/replay/target/Double/Dueling/PER; Policy Gradient/REINFORCE/Actor-Critic/GAE/A2C/clipped surrogate; DDPG/TD3/SAC/algorithm selection; potential shaping/reward hacking/offline/model-based/MARL/safe RL; Gymnasium `terminated` vs `truncated`/SB3/seeding |
| 2.5.4 | `time-series` | 7 | 1 (`ts-temporal-validation`) | 8 | Decomposition/stationarity/ADF/KPSS/differencing/ACF/PACF/UTC resampling; Naive/Seasonal Naive/SES/Holt/Holt-Winters/ETS; AR/MA/ARMA/ARIMA/SARIMAX/VAR/Kalman state-space/Prophet; causal lags/rolling/calendar/direct vs recursive/boosting; LSTM/GRU/TCN/N-BEATS/TFT/patch models; pinball loss/quantiles/causal MAD anomaly/CUSUM drift/hierarchical/intermittent; rolling-origin backtesting/MAE/RMSE/MAPE/sMAPE/MASE |

See [Specialized AI coverage guide](guides/specialized-ai.md) and generated [COVERAGE.md](../skills/agentix-knowledge/COVERAGE.md).

## 3. Updated knowledge coverage

| Metric | Phase 2.4 baseline | Phase 2.5 final |
| --- | ---: | ---: |
| Total entries | 56 | 89 |
| Verified entries | 56 | 89 |
| Draft entries | 0 | 0 |
| Taxonomy nodes / groups | 44 / 23 | 44 / 23 (unchanged) |
| Domains with \(\ge 1\) entry | 10 | 11 (`nlp` populated) |
| Standard CPU tests | 104 | 142 (0 failures, 0 skips) |
| Additional CUDA PyTorch executions | 11 | 21 (11 Phase 2.4 + 10 Phase 2.5) |

## 4. Verified and draft entry counts

- **Total verified:** 89 (6 Phase 2.2 seeds + 20 Phase 2.3 Math/Stats + 30 Phase 2.4 ML/DL + 33 Phase 2.5 Specialized AI).
- **Total draft:** 0.
- **Note:** Source verification reflects manual review of accessible authoritative sources on `2026-12-21` and execution of authored local fixtures; it does not replace independent human review or prove every claim across all datasets/hardware.

## 5. Source verification evidence

The [Phase 2.5 source ledger](evaluation/phase-2.5-sources.json) records **72 claim-mapped source entries across 46 unique HTTPS URLs**, all verified directly via HTTP fetch on `2026-12-21` (or preserved from `2026-12-20` seed records).

- **Accessible authoritative sources verified:** SciPy `scipy.ndimage` (1.18.0), TorchVision 0.29 (`models`, `transforms`, `ops`), PyTorch 2.9 (`nn.Transformer`), scikit-learn 1.9.1 (`feature_extraction`, `model_evaluation`) & 1.6.1 (`TimeSeriesSplit`), Python `unicodedata` (3.15.3 docs), OpenAI Spinning Up, Gymnasium `Env`, Stable-Baselines3 (2.10.0a0 docs), statsmodels 0.15.0 (`tsa`, `statespace`), pandas 3.1.2 (`timeseries`), Hyndman & Athanasopoulos *Forecasting: Principles and Practice* (3rd ed., `otexts.com/fpp3/`), and peer-reviewed/preprint arXiv papers (ResNet, MobileNets, EfficientNet, ViT, Faster R-CNN, YOLO, DETR, U-Net, DeepLabv3, Mask R-CNN, SAM, V-Net, SORT, CLIP, Word2Vec, Transformer, BERT, PhoBERT, T5, BERTScore, Double DQN, GAE, PPO, DQN, SAC, TD3, Offline RL, N-BEATS, TFT).
- **Source access gap handled transparently:** `docs.opencv.org` returned `HTTP 403 Forbidden` to automated requests; rather than bypassing the block or fabricating citations, image processing claims were verified against accessible SciPy `scipy.ndimage`, TorchVision 0.29, and peer-reviewed arXiv sources.
- **Documentation vs runtime versions:** Recorded distinctly in metadata (e.g., TorchVision 0.29, Gymnasium, Stable-Baselines3 are documented conceptually without being installed locally; scikit-learn docs 1.9.1 vs runtime 1.9.0; pandas docs 3.1.2 vs runtime 3.0.3).

## 6. Created and modified files

### Created (45 files)

- **Computer Vision (10):** `cv-image-foundations.md`, `cv-filtering-morphology.md`, `cv-augmentation-geometry.md`, `cv-classification-architectures.md`, `cv-transfer-learning.md`, `cv-detection-foundations.md`, `cv-detection-architectures.md`, `cv-segmentation-architectures.md`, `cv-segmentation-metrics.md`, `cv-tracking-video-multimodal.md` in `skills/agentix-knowledge/references/computer-vision/`.
- **Natural Language Processing (8):** `nlp-text-foundations.md`, `nlp-vietnamese-processing.md`, `nlp-embeddings-similarity.md`, `nlp-sequence-modeling.md`, `nlp-pretrained-transformers.md`, `nlp-classification-ner.md`, `nlp-generation-retrieval.md`, `nlp-evaluation-leakage.md` in `skills/agentix-knowledge/references/nlp/`.
- **Reinforcement Learning (8):** `rl-mdp-bellman.md`, `rl-dynamic-programming-bandits.md`, `rl-monte-carlo-td.md`, `rl-dqn-variants.md`, `rl-policy-gradients-ppo.md`, `rl-continuous-control.md`, `rl-reward-advanced.md`, `rl-environments-reproducibility.md` in `skills/agentix-knowledge/references/reinforcement-learning/`.
- **Time Series (7):** `ts-foundations-stationarity.md`, `ts-exponential-smoothing.md`, `ts-arima-state-space.md`, `ts-ml-forecasting.md`, `ts-dl-forecasting.md`, `ts-advanced-probabilistic.md`, `ts-forecast-evaluation.md` in `skills/agentix-knowledge/references/time-series/`.
- **Tests & scripts (6):** `tests/numerical/specialized-ai-examples.json`, `tests/numerical/test_specialized_ai.py`, `tests/knowledge/scenarios-specialized-ai.json`, `tests/knowledge/test_specialized_ai.py`, `scripts/compare_specialized_ai.py`, `scripts/benchmark_specialized_gpu.py`.
- **FlowMap, guides & evaluation (6):** `.agentix/flows/specialized-ai-validation.mmd`, `docs/guides/specialized-ai.md`, `docs/evaluation/phase-2.5-baseline.json`, `docs/evaluation/phase-2.5-sources.json`, `docs/evaluation/phase-2.5-results.json`, `docs/evaluation/phase-2.5-gpu-results.json`, `docs/phase-2.5-report.md`.

### Removed empty-directory marker (1 file)

- `skills/agentix-knowledge/references/nlp/.gitkeep` (replaced by 8 NLP entries).

### Modified (13 files)

- Generated catalog artifacts: `skills/agentix-knowledge/catalog.json`, `skills/agentix-knowledge/INDEX.md`, `skills/agentix-knowledge/COVERAGE.md`.
- Manual FlowMap: `.agentix/INDEX.md`, `.agentix/PROJECT_CONTEXT.md`, `.agentix/ARCHITECTURE.mmd`, `.agentix/FILE_MAP.json`, `.agentix/STATE.json`, `.agentix/DECISIONS.md`, `.agentix/HANDOFF.md`.
- Project docs: `README.md`, `CHANGELOG.md`, `AI_USAGE.md`.

## 7. CPU test results

- `python3 skills/agentix-knowledge/scripts/validate.py` — **PASS** (89 entries, taxonomy, schema, template, relationships, freshness).
- `python3 skills/agentix-knowledge/scripts/index.py --check` — **PASS** (89 entries, deterministic byte-identical artifacts).
- `python3 scripts/validate_scaffold.py` — **PASS** (paths, links, JSON, metadata, maps, diagrams, whitespace).
- `python3 -m unittest discover -s tests/knowledge` — **47 tests passed** (42 preserved + 5 new Phase 2.5 contract/ambiguity/filter/budget tests).
- `python3 -m unittest discover -s tests/integration` — **12 tests passed** (all 6 original seed retrieval regressions + scaffold tests preserved).
- `AGENTIX_DEVICE=cpu scripts/ml_python.sh -m unittest discover -s tests/numerical` — **83 tests passed** (20 foundation + 30 ML/DL + 33 Specialized AI).
- **Total standard CPU suite: 142 passed, 0 failed, 0 skipped.**

## 8. GPU test and example results

- `AGENTIX_DEVICE=cuda CUBLAS_WORKSPACE_CONFIG=:4096:8 scripts/ml_python.sh -m unittest discover -s tests/numerical -p test_specialized_ai.py -k test_cuda_` — **10 passed** (4 CV: `cv-classification-architectures`, `cv-transfer-learning`, `cv-detection-architectures`, `cv-segmentation-architectures`; 2 NLP: `nlp-sequence-modeling`, `nlp-pretrained-transformers`; 3 RL: `rl-dqn-variants`, `rl-policy-gradients-ppo`, `rl-continuous-control`; 1 TS: `ts-dl-forecasting`).
- `AGENTIX_DEVICE=cuda CUBLAS_WORKSPACE_CONFIG=:4096:8 scripts/ml_python.sh -m unittest discover -s tests/numerical -p test_ml_dl.py -k test_dl_` — **11 passed** (all Phase 2.4 DL examples preserved on CUDA).
- **Total CUDA example executions: 21 passed, 0 failed.**

## 9. Skipped and failed tests

- **Failed tests:** 0.
- **Skipped tests in standard runs:** 0 (note: when running `test_specialized_ai.py` unfiltered with `AGENTIX_DEVICE=cuda`, the 23 CPU-only entries explicitly skip rather than falsely reporting CUDA execution; the filtered `-k test_cuda_` run executes all 10 CUDA-capable tests with 0 skips).
- **Untested snippets:** The original six Phase 2.2 seed snippets remain source-checked only (unexecuted).

## 10. Runtime environment

- **OS:** Linux (64-bit)
- **Python:** 3.13.15
- **Installed packages used:** NumPy 2.5.1, SciPy 1.18.0, scikit-learn 1.9.0, statsmodels 0.15.0, pandas 3.0.3, PyTorch 2.9.1+cu128 (in ignored `.venv-ml` via `scripts/ml_python.sh`).
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (3.68 GiB / 3,953,393,664 bytes VRAM), CUDA runtime 12.8.
- **Not installed (left untouched per policy):** `cv2` (OpenCV), `torchvision`, `gymnasium`.

## 11. Retrieval benchmark results

Executed with `python3 scripts/compare_specialized_ai.py --repeats 10` (top-K 3, 8192-byte JSON summary budget, lexical matcher unchanged). Raw results in [phase-2.5-results.json](evaluation/phase-2.5-results.json).

| Catalog / query set | Covered / gaps | Top-1 | MRR | P@3 | Precision returned | Recall@3 | Gap FPR | Gap no-result | Median ms | Mean bytes / approx tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 56 / legacy 10 | 8 / 2 | 0.875 | 0.938 | 0.333 | 0.938 | 1.000 | 0.000 | 2/2 | 42.01 | 2936.1 / 734.5 |
| 89 / legacy 10 | 8 / 2 | 0.750 | 0.813 | 0.292 | 0.688 | 0.875 | 0.000 | 2/2 | 73.20 | 4178.0 / 1045.1 |
| 56 / foundation 24 | 17 / 7 | 0.941 | 0.941 | 0.314 | 0.853 | 0.941 | 0.000 | 7/7 | 42.96 | 3681.1 / 920.8 |
| 89 / foundation 24 | 17 / 7 | 0.941 | 0.941 | 0.314 | 0.794 | 0.941 | 0.000 | 7/7 | 71.88 | 3941.5 / 985.8 |
| 56 / ml_dl 32 | 25 / 7 | 0.880 | 0.880 | 0.307 | 0.841 | 0.783 | 0.000 | 7/7 | 38.75 | 3167.4 / 792.3 |
| 89 / ml_dl 32 | 25 / 7 | 0.880 | 0.880 | 0.307 | 0.795 | 0.783 | 0.000 | 7/7 | 67.42 | 3369.7 / 842.9 |
| 56 / specialized_ai 33 *(projected)* | 6 / 27 | 1.000 | 1.000 | 0.333 | 1.000 | 1.000 | 0.222 | 21/27 | 37.77 | 1477.8 / 370.0 |
| **89 / specialized_ai 33 (all)** | **28 / 5** | **0.964** | **0.982** | **0.417** | **0.804** | **0.929** | **0.000** | **5/5** | **67.64** | **5044.7 / 1261.6** |
| 89 / specialized_ai dev (20) | 20 / 0 | 0.950 | 0.975 | 0.400 | 0.800 | 0.942 | — | 0/0 | 67.76 | 5785.9 / 1446.9 |
| 89 / specialized_ai held-out (13) | 8 / 5 | 1.000 | 1.000 | 0.458 | 0.813 | 0.896 | 0.000 | 5/5 | 66.95 | 3904.5 / 976.6 |

- **Source verification coverage:** 100% (89/89 verified).
- **Important caveats:** Labels are implementation-authored; dev vs held-out splits separate authoring queries from additional evaluation/ambiguous/negative queries, but independent human relevance judgment is still pending. No end-to-end agent token-savings claim is made.

## 12. GPU performance measurements

Synchronized `float32` inference microbenchmarks (3 warmups, 10 repeats, `tf32=False`, CPU 4 threads, numerical agreement verified with `rtol=1e-4, atol=1e-4`). Raw results in [phase-2.5-gpu-results.json](evaluation/phase-2.5-gpu-results.json).

| Workload | Batch / input shape | CPU median ms | CUDA resident ms | CUDA transfer-inclusive ms | Peak GPU MiB | Resident speedup | Transfer-inclusive speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cv-cnn-inference` | 16 / `(16, 3, 64, 64)` | 23.20 | 1.28 | 1.50 | 26.8 | 18.07× | 15.47× |
| `nlp-transformer-encoder-inference` | 16 / `(16, 64, 128)` | 3.89 | 0.65 | 1.38 | 13.8 | 5.95× | 2.81× |
| `ts-lstm-forecast-inference` | 32 / `(32, 64, 16)` | 13.81 | 1.72 | 2.52 | 35.7 | 8.02× | 5.49× |

These microbenchmarks exclude Python startup and data loading, and apply only to the tested batch/tensor dimensions on one laptop GPU.

## 13. Cross-domain knowledge links

All 33 new entries link to valid catalog IDs across domains (validated by `validate.py` with zero broken references), including:
- `math-linear-maps` → `cv-image-foundations`, `cv-augmentation-geometry`
- `dl-convolution` → `cv-filtering-morphology`, `cv-classification-architectures`, `cv-segmentation-architectures`
- `dl-transformer` & `dl-attention` → `cv-classification-architectures`, `cv-detection-architectures`, `nlp-sequence-modeling`, `nlp-pretrained-transformers`, `ts-dl-forecasting`
- `math-projections` → `nlp-embeddings-similarity` → `nlp-generation-retrieval`, `cv-tracking-video-multimodal`
- `math-information-theory` → `nlp-evaluation-leakage`, `rl-policy-gradients-ppo`, `rl-continuous-control`
- `stats-probability` & `stats-monte-carlo` → `rl-mdp-bellman`, `rl-monte-carlo-td`, `rl-environments-reproducibility`, `ts-foundations-stationarity`
- `cv-tracking-video-multimodal` ↔ `ts-arima-state-space` (Kalman filtering)
- `ml-leakage-pipelines` → `nlp-text-foundations`, `ts-ml-forecasting`

## 14. FlowMap synchronization status

Manually synchronized all seven root maps (`.agentix/INDEX.md`, `PROJECT_CONTEXT.md`, `ARCHITECTURE.mmd`, `FILE_MAP.json`, `STATE.json`, `DECISIONS.md`, `HANDOFF.md`) plus new `.agentix/flows/specialized-ai-validation.mmd`. FlowMap remains manually maintained; Phase 3 automation was not implemented.

## 15. Git status

- Git `HEAD` remains `bd37e2a828e6b43b0f82214fce4bdfadaf468897`.
- Preexisting uncommitted Phase 2.3 and Phase 2.4 changes are preserved alongside Phase 2.5 changes.
- Staging index is untouched; no reset, discard, commit, push, or history rewrite occurred.
- Workflow v1.2 SHA-256 remains unchanged (`f7331279c307cf865fd09336281c46a40cb381607e0bb62eac2c1aae5d324105`).

## 16. Known limitations

- Authored examples test mathematical/contract invariants on synthetic fixtures; they do not train production CV/NLP/RL/TS models or prove pretrained checkpoint accuracy.
- OpenCV, TorchVision, and Gymnasium APIs are documented from official docs/papers rather than executed locally because those packages are not installed.
- Retrieval remains lexical and metadata-only; catalog growth from 56 → 89 entries increased median search latency from ~42 ms to ~68–73 ms (still well within interactive local budgets) and introduced mild ranking dilution on frozen single-seed legacy labels.
- No independent human evaluation, full Mermaid rendering, live Antigravity invocation, or controlled agent token-savings experiment has been run.

## 17. Remaining knowledge gaps

Domains still at zero verified entries (planned for upcoming phases): `database`, `big-data`, `mlops`, `model-optimization`, `generative-ai`, `llm-agents`, `high-performance-computing`, `data-visualization`, `research`, `responsible-ai`, `software-engineering` sub-domains, and `specialized` sub-domains. Within existing domains, `cloud-computing` and `data-engineering` remain at 1 seed entry each.

## 18. Suggested Conventional Commits

Keep preexisting Phase 2.3 and Phase 2.4 work separate when staging (no commit or push is performed without explicit approval):

1. `feat(knowledge): add computer vision foundation and task entries` — 10 CV entries, CPU/CUDA examples, source evidence.
2. `feat(knowledge): add NLP and Vietnamese processing entries` — 8 NLP entries, remove `nlp/.gitkeep`.
3. `feat(knowledge): add reinforcement learning foundation and deep RL entries` — 8 RL entries.
4. `feat(knowledge): add time series forecasting and evaluation entries` — 7 TS entries and regenerated catalog/index/coverage.
5. `test(knowledge): add Phase 2.5 numerical, retrieval and GPU benchmarks` — `specialized-ai-examples.json`, `test_specialized_ai.py`, `scenarios-specialized-ai.json`, `compare_specialized_ai.py`, `benchmark_specialized_gpu.py` and evaluation JSONs.
6. `docs(agentix): synchronize Phase 2.5 FlowMap, guides and report` — `.agentix/*`, `docs/guides/specialized-ai.md`, `docs/phase-2.5-report.md`, `README.md`, `CHANGELOG.md`, `AI_USAGE.md`.

## 19. Recommended next milestone

**Phase 2.6 — Data Engineering, Databases, Big Data, Distributed Systems and Cloud Computing.**
