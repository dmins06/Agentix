# Specialized AI knowledge coverage (Phase 2.5)

This guide indexes the 33 source-verified Specialized AI entries added in Phase 2.5 across Computer Vision (10 new + 1 preserved seed = 11), Natural Language Processing (8 new), Reinforcement Learning (8 new + 1 preserved seed = 9), and Time Series (7 new + 1 preserved seed = 8).

## Computer Vision (`computer-vision`)

| Entry ID | Focus | Execution |
| --- | --- | --- |
| `cv-image-foundations` | Image tensors, RGB/BGR/HSV/grayscale, normalization, resizing, Otsu thresholding | CPU |
| `cv-filtering-morphology` | Convolution kernels, Gaussian/median/bilateral filtering, Sobel/Canny edges, morphology | CPU |
| `cv-augmentation-geometry` | Affine/homography transforms, joint box/mask augmentation, pinhole camera model | CPU |
| `cv-classification-architectures` | LeNet/AlexNet/VGG/ResNet/DenseNet/MobileNet/EfficientNet/ViT trade-offs | CPU + CUDA |
| `cv-transfer-learning` | Frozen-backbone probing, discriminative fine-tuning, class imbalance, overfitting | CPU + CUDA |
| `cv-detection-foundations` | `xyxy`/`xywh`/`cxcywh` boxes, IoU, greedy NMS, precision-recall, AP/mAP | CPU |
| `cv-detection-architectures` | Anchor-based vs anchor-free, RPN, Faster R-CNN, SSD, YOLO, DETR, 4GB VRAM selection | CPU + CUDA |
| `cv-segmentation-architectures` | Semantic/instance/panoptic segmentation, FCN, U-Net, DeepLabv3, Mask R-CNN, SAM | CPU + CUDA |
| `cv-segmentation-metrics` | Dice coefficient, soft Dice loss, IoU/mIoU, pixel accuracy pitfalls, Boundary F1 | CPU |
| `cv-tracking-video-multimodal` | Kalman + Hungarian tracking (SORT/DeepSORT), optical flow, pose, OCR, CLIP, edge CV | CPU |
| `cv-coco-metrics` *(preserved seed)* | COCO AP/AP50/AP75 evaluation settings | Source-checked only |

## Natural Language Processing (`nlp`)

| Entry ID | Focus | Execution |
| --- | --- | --- |
| `nlp-text-foundations` | Unicode NFC, tokenization, stop words, stemming/lemmatization, n-grams, BoW, TF-IDF | CPU |
| `nlp-vietnamese-processing` | Vietnamese NFC/diacritics, multi-syllable word segmentation, PhoBERT vs multilingual | CPU |
| `nlp-embeddings-similarity` | One-hot, Word2Vec, GloVe, FastText, contextual/sentence embeddings, cosine similarity | CPU |
| `nlp-sequence-modeling` | Seq2seq, teacher forcing, RNN/LSTM/GRU vs Transformer, padding & causal masks | CPU + CUDA |
| `nlp-pretrained-transformers` | BERT, RoBERTa, DistilBERT, GPT, T5, PhoBERT, MLM/CLM/span corruption, fine-tuning | CPU + CUDA |
| `nlp-classification-ner` | Sentiment/text classification pipelines, BIO tagging, exact-span NER F1, extraction | CPU |
| `nlp-generation-retrieval` | Machine translation, summarization, extractive QA span decoding, hybrid RRF retrieval | CPU |
| `nlp-evaluation-leakage` | Macro/micro/weighted F1, perplexity, BLEU, ROUGE, BERTScore, EM/Token-F1, MRR, leakage | CPU |

## Reinforcement Learning (`reinforcement-learning`)

| Entry ID | Focus | Execution |
| --- | --- | --- |
| `rl-mdp-bellman` | MDPs, POMDPs, returns, discount factor, V/Q functions, Bellman expectation & optimality | CPU |
| `rl-dynamic-programming-bandits` | Multi-armed bandits, \(\epsilon\)-greedy, Policy Evaluation/Improvement, Policy & Value Iteration | CPU |
| `rl-monte-carlo-td` | Monte Carlo, TD(0), SARSA, Expected SARSA, Q-Learning, on-policy vs off-policy | CPU |
| `rl-dqn-variants` | Experience replay, target networks, Double DQN, Dueling DQN, Prioritized Replay | CPU + CUDA |
| `rl-policy-gradients-ppo` | Policy gradients, REINFORCE, Actor-Critic, GAE, A2C/A3C, clipped surrogate objective | CPU + CUDA |
| `rl-continuous-control` | DDPG, TD3, SAC (tanh-squashed Gaussian + twin critics), RL algorithm selection | CPU + CUDA |
| `rl-reward-advanced` | Potential-based reward shaping, reward hacking, offline/model-based/imitation/MARL/safe RL | CPU |
| `rl-environments-reproducibility` | Gymnasium `reset`/`step`, `terminated` vs `truncated` TD targets, Stable-Baselines3, seeding | CPU |
| `rl-ppo-dqn` *(preserved seed)* | Original PPO vs DQN algorithm comparison | Source-checked only |

## Time Series (`time-series`)

| Entry ID | Focus | Execution |
| --- | --- | --- |
| `ts-foundations-stationarity` | Decomposition, weak stationarity, ADF/KPSS, differencing, ACF/PACF, UTC resampling | CPU |
| `ts-exponential-smoothing` | Naive/seasonal naive, moving averages, SES, Holt damped trend, Holt-Winters, ETS | CPU |
| `ts-arima-state-space` | AR/MA/ARMA/ARIMA/SARIMAX, VAR, Kalman state-space models, Prophet, ARIMA vs LSTM | CPU |
| `ts-ml-forecasting` | Causal lag/rolling/calendar features, direct/recursive/multi-output, boosting extrapolation | CPU |
| `ts-dl-forecasting` | LSTM/GRU, causal TCN, N-BEATS, TFT, patch-based & TS foundation model concepts | CPU + CUDA |
| `ts-advanced-probabilistic` | Pinball loss, quantile/prediction intervals, causal MAD anomaly detection, CUSUM drift | CPU |
| `ts-forecast-evaluation` | Expanding/sliding rolling-origin backtesting, MAE/RMSE/MAPE/sMAPE/MASE, residual checks | CPU |
| `ts-temporal-validation` *(preserved seed)* | `TimeSeriesSplit` chronological splitting and leakage prevention | Source-checked only |
