"""Deterministic, zero-LLM task-aware knowledge router (stdlib only).

Reads `skills/agentix-knowledge/taxonomy.json` and `catalog.json` strictly
read-only to classify tasks across 19 categories, map signals to verified
taxonomy domains, construct focused byte-bounded queries, and deduplicate
retrieved reference entries tagged with `TRUST_LABEL`.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

from integration.contracts import (
    IntegrationError,
    TRUST_LABEL,
    redact_sensitive,
    safe_repo_path,
    utf8_bytes,
)

DEFAULT_KNOWLEDGE_ROOT = Path(__file__).resolve().parent.parent / "skills" / "agentix-knowledge"

TASK_CATEGORIES: tuple[str, ...] = (
    "architecture-design",
    "feature-implementation",
    "debugging",
    "refactoring",
    "testing",
    "data-engineering",
    "sql",
    "machine-learning",
    "deep-learning",
    "computer-vision",
    "nlp",
    "reinforcement-learning",
    "time-series",
    "cloud-computing",
    "mlops",
    "llm-agents",
    "security",
    "research",
    "performance-optimization",
)

# Ordered primary -> secondary taxonomy domain IDs for each task category.
CATEGORY_DOMAINS: dict[str, tuple[str, ...]] = {
    "architecture-design": ("architecture", "software-engineering"),
    "feature-implementation": ("programming", "software-engineering"),
    "debugging": ("troubleshooting",),
    "refactoring": ("programming", "software-engineering"),
    "testing": ("testing",),
    "data-engineering": ("data-engineering", "big-data"),
    "sql": ("database",),
    "machine-learning": ("machine-learning", "data-science"),
    "deep-learning": ("deep-learning",),
    "computer-vision": ("computer-vision",),
    "nlp": ("nlp",),
    "reinforcement-learning": ("reinforcement-learning",),
    "time-series": ("time-series",),
    "cloud-computing": ("cloud-computing",),
    "mlops": ("mlops", "devops"),
    "llm-agents": ("llm-agents", "generative-ai"),
    "security": ("responsible-ai", "security"),
    "research": ("research", "probability-statistics", "mathematics"),
    "performance-optimization": ("model-optimization", "high-performance-computing"),
}

_SEARCH_STOP_WORDS = frozenset(
    "a an and are as at be by for from in is it of on or that the this to use using with".split()
)

_QUERY_STOP_WORDS = _SEARCH_STOP_WORDS | frozenset(
    "about add build check configure create debug deploy design do fix help how implement "
    "into make me my need optimize please run setup show update write your "
    "các cho của có để giúp hãy không là một với và trong từ về".split()
)

_KNOWN_TECH_ALIASES: dict[str, str] = {
    "airflow": "apache-airflow",
    "apache-airflow": "apache-airflow",
    "cocoapi": "cocoapi",
    "fastapi": "fastapi",
    "matplotlib": "matplotlib",
    "numpy": "numpy",
    "pandas": "pandas",
    "pyarrow": "pyarrow",
    "pydantic": "pydantic",
    "python": "python",
    "pytorch": "pytorch",
    "pyyaml": "pyyaml",
    "scikit-learn": "scikit-learn",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "sqlite": "sqlite",
    "statsmodels": "statsmodels",
    "torch": "pytorch",
    "torchvision": "torchvision",
    "yaml": "pyyaml",
}

_TECH_DOMAIN_AFFINITY: dict[str, tuple[str, ...]] = {
    "apache-airflow": ("data-engineering",),
    "cocoapi": ("computer-vision",),
    "fastapi": ("mlops", "backend", "programming"),
    "matplotlib": ("data-visualization", "research"),
    "numpy": ("research", "machine-learning", "deep-learning", "data-science"),
    "pandas": ("data-science", "data-engineering", "research", "time-series"),
    "pyarrow": ("data-engineering", "big-data"),
    "pydantic": ("mlops", "backend", "programming", "llm-agents"),
    "python": ("programming", "software-engineering"),
    "pytorch": ("deep-learning", "computer-vision", "nlp", "model-optimization", "high-performance-computing"),
    "pyyaml": ("programming", "devops"),
    "scikit-learn": ("machine-learning", "data-science"),
    "scipy": ("research", "probability-statistics", "mathematics"),
    "sqlite": ("database",),
    "statsmodels": ("time-series", "probability-statistics", "research"),
    "torchvision": ("computer-vision", "deep-learning"),
}

# Explicit Vietnamese phrase -> English search keyword mappings (NFC-normalized, casefolded).
_VIETNAMESE_PHRASES: tuple[tuple[str, str], ...] = (
    ("tối ưu hóa truy vấn sql", "sql query optimization"),
    ("toi uu hoa truy van sql", "sql query optimization"),
    ("tối ưu hóa sql", "sql query optimization"),
    ("toi uu hoa sql", "sql query optimization"),
    ("tối ưu sql", "sql query optimization"),
    ("truy vấn sql", "sql query"),
    ("truy van sql", "sql query"),
    ("cơ sở dữ liệu", "database sql"),
    ("co so du lieu", "database sql"),
    ("chỉ mục", "index"),
    ("huấn luyện cnn", "pytorch cnn training"),
    ("huan luyen cnn", "pytorch cnn training"),
    ("phân loại văn bản tiếng việt", "vietnamese text classification"),
    ("phan loai van ban tieng viet", "vietnamese text classification"),
    ("xử lý văn bản tiếng việt", "vietnamese nlp"),
    ("xu ly van ban tieng viet", "vietnamese nlp"),
    ("văn bản tiếng việt", "vietnamese nlp"),
    ("van ban tieng viet", "vietnamese nlp"),
    ("phân loại văn bản", "text classification"),
    ("tách từ tiếng việt", "vietnamese word segmentation tokenization"),
    ("tiếng việt", "vietnamese"),
    ("bảo mật prompt injection", "prompt injection defense"),
    ("bao mat prompt injection", "prompt injection defense"),
    ("bảo mật", "security"),
    ("phân tích chuỗi thời gian", "time series forecasting"),
    ("phan tich chuoi thoi gian", "time series forecasting"),
    ("dự báo chuỗi thời gian", "time series forecasting"),
    ("du bao chuoi thoi gian", "time series forecasting"),
    ("chuỗi thời gian", "time series"),
    ("chuoi thoi gian", "time series"),
    ("học tăng cường", "reinforcement learning"),
    ("hoc tang cuong", "reinforcement learning"),
    ("học sâu", "deep learning"),
    ("hoc sau", "deep learning"),
    ("học máy", "machine learning"),
    ("hoc may", "machine learning"),
    ("thị giác máy tính", "computer vision"),
    ("thi giac may tinh", "computer vision"),
    ("nhận diện vật thể", "object detection"),
    ("phát hiện đối tượng", "object detection"),
    ("điện toán đám mây", "cloud computing"),
    ("dien toan dam may", "cloud computing"),
    ("kỹ thuật dữ liệu", "data engineering"),
    ("ky thuat du lieu", "data engineering"),
    ("đường ống dữ liệu", "data pipeline"),
    ("giám sát drift", "drift monitoring"),
    ("kiến trúc hệ thống", "system architecture"),
    ("kiem thu", "testing"),
    ("kiểm thử", "testing"),
    ("gỡ lỗi", "debugging"),
    ("tái cấu trúc", "refactoring"),
    ("tối ưu hiệu năng", "performance optimization"),
    ("nghiên cứu", "research"),
)

# Patterns for trivial / non-technical tasks that should skip retrieval.
_TRIVIAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(?:fix|correct)\s+(?:a\s+|the\s+)?(?:typo|typos|spelling|grammar)(?:\s+(?:in|on|of)\s+[\w./-]+)?\s*\.?\s*$", re.I),
    re.compile(r"^\s*rename\s+(?:the\s+)?(?:variable|var|param|parameter|field|identifier|local|arg|argument)\s+\w+(?:\s+to\s+\w+)?(?:\s+in\s+[\w./-]+)?\s*\.?\s*$", re.I),
    re.compile(r"^\s*update\s+(?:the\s+)?(?:copyright|license)\s*(?:year|header|notice|date)?(?:\s+in\s+[\w./-]+)?\s*\.?\s*$", re.I),
    re.compile(r"^\s*(?:format|strip|remove|fix|clean(?:\s+up)?)\s+(?:trailing\s+)?(?:whitespace|blank\s+lines?|indentation|tabs?|spaces?|newlines?|line\s+endings?)(?:\s+in\s+[\w./-]+)?\s*\.?\s*$", re.I),
    re.compile(r"^\s*(?:add|remove)\s+(?:a\s+)?(?:blank\s+line|trailing\s+newline|comment\s+divider)\s*\.?\s*$", re.I),
    re.compile(r"^\s*(?:bump|update)\s+(?:the\s+)?version\s+string(?:\s+to\s+[\w.+-]+)?\s*\.?\s*$", re.I),
    re.compile(r"^\s*sort\s+imports(?:\s+in\s+[\w./-]+)?\s*\.?\s*$", re.I),
    re.compile(r"^\s*sửa\s+lỗi\s+chính\s+tả(?:\s+trong\s+[\w./-]+)?\s*\.?\s*$", re.I),
)

# Category detection rules:
# - strong_terms: unambiguous phrases, explicit tech names, acronyms, Vietnamese technical phrases.
# - weak_terms: ambiguous single words; NEVER activate a category alone without corroboration.
# - extensions: file suffixes or exact filenames (lowercased).
# - symbol_terms: strong sub-tokens extracted from symbol identifiers.
# - default_query: concise fallback English query aligned with the knowledge catalog.
_CATEGORY_RULES: dict[str, dict[str, Any]] = {
    "sql": {
        "strong_terms": (
            "sql", "postgresql", "postgres", "mysql", "sqlite", "duckdb",
            "explain plan", "query optimization", "query plan", "b-tree", "btree",
            "covering index", "recursive cte", "window function", "window functions",
            "acid", "normalization", "stored procedure", "upsert", "join algorithm",
            "n+1", "database migration", "connection pooling", "sqli", "sql injection",
            "phân tích truy vấn", "truy vấn sql", "toi uu hoa sql", "tối ưu hóa sql",
            "cơ sở dữ liệu", "co so du lieu", "database index", "sql index", "with index",
        ),
        "weak_terms": ("query", "index", "table", "join", "database", "schema", "cte", "transaction"),
        "extensions": (".sql",),
        "symbol_terms": ("sql", "query", "postgres", "sqlite", "mysql", "duckdb", "explain", "upsert"),
        "default_query": "sql query optimization",
    },
    "data-engineering": {
        "strong_terms": (
            "data engineering", "etl", "elt", "airflow", "apache airflow", "kafka",
            "spark", "pyspark", "flink", "dbt", "lakehouse", "medallion", "data warehouse",
            "data lake", "change data capture", "cdc", "dimensional modeling", "star schema",
            "data vault", "snowflake schema", "idempotent", "idempotency", "backfill",
            "data ingestion", "data contract", "data contracts", "data lineage",
            "stream processing", "batch processing", "parquet", "avro", "bigquery",
            "redshift", "dag", "dags", "kỹ thuật dữ liệu", "ky thuat du lieu",
            "đường ống dữ liệu", "data pipeline", "data pipelines", "oltp", "olap",
        ),
        "weak_terms": ("pipeline", "batch", "stream", "ingestion", "schema", "warehouse", "data"),
        "extensions": (".parquet", ".avro", ".orc"),
        "symbol_terms": ("etl", "elt", "airflow", "kafka", "spark", "flink", "dbt", "cdc", "ingest", "backfill", "dag"),
        "default_query": "etl pipeline airflow",
    },
    "machine-learning": {
        "strong_terms": (
            "machine learning", "scikit-learn", "sklearn", "xgboost", "lightgbm",
            "catboost", "random forest", "gradient boosting", "decision tree",
            "decision trees", "logistic regression", "linear regression", "svm",
            "knn", "naive bayes", "k-means", "clustering", "pca", "hyperparameter",
            "cross-validation", "cross validation", "feature engineering",
            "feature selection", "class imbalance", "data leakage", "ensemble learning",
            "supervised learning", "unsupervised learning", "tabular", "roc-auc",
            "học máy", "hoc may",
        ),
        "weak_terms": ("model", "regression", "classification", "feature", "training", "train", "metric", "predict"),
        "extensions": (),
        "symbol_terms": ("sklearn", "xgboost", "lightgbm", "catboost", "kmeans", "pca", "svm", "regressor", "classifier"),
        "default_query": "gradient boosting xgboost",
    },
    "deep-learning": {
        "strong_terms": (
            "deep learning", "pytorch", "torch", "torchvision", "tensorflow", "keras",
            "jax", "cnn", "convolutional", "rnn", "lstm", "gru", "mlp",
            "backpropagation", "self-attention", "attention mechanism", "autoencoder",
            "vae", "variational autoencoder", "batch norm", "batch normalization",
            "layer norm", "layernorm", "dropout", "weight initialization", "checkpoint",
            "gradient descent", "adamw", "learning rate schedule", "neural network",
            "neural networks", "transfer learning", "huấn luyện cnn", "huan luyen cnn",
            "học sâu", "hoc sau", "conv2d", "nn.module",
        ),
        "weak_terms": ("model", "layer", "epoch", "loss", "train", "training", "tensor", "gradient", "weights"),
        "extensions": (".pt", ".pth", ".ckpt", ".safetensors"),
        "symbol_terms": ("pytorch", "torch", "tensorflow", "keras", "cnn", "lstm", "gru", "rnn", "autoencoder", "conv2d", "backprop"),
        "default_query": "pytorch cnn training",
    },
    "computer-vision": {
        "strong_terms": (
            "computer vision", "opencv", "object detection", "image classification",
            "image segmentation", "semantic segmentation", "instance segmentation",
            "object tracking", "pose estimation", "ocr", "optical flow", "resnet",
            "efficientnet", "mobilenet", "yolo", "yolov8", "faster r-cnn", "r-cnn",
            "detr", "u-net", "unet", "vision transformer", "vit", "coco", "iou",
            "nms", "map", "bounding box", "bounding boxes", "image augmentation",
            "homography", "camera geometry", "thị giác máy tính", "thi giac may tinh",
            "nhận diện vật thể", "phát hiện đối tượng", "cocoapi",
        ),
        "weak_terms": ("image", "video", "pixel", "frame", "vision", "detection", "segmentation", "cv"),
        "extensions": (),
        "symbol_terms": ("opencv", "yolo", "resnet", "efficientnet", "unet", "detr", "coco", "iou", "nms", "bbox"),
        "default_query": "object detection yolo iou",
    },
    "nlp": {
        "strong_terms": (
            "nlp", "natural language processing", "tokenization", "tokenizer",
            "word segmentation", "tf-idf", "tfidf", "bag of words", "word2vec",
            "fasttext", "glove", "bert", "roberta", "phobert", "t5",
            "text classification", "sentiment analysis", "named entity recognition",
            "ner", "machine translation", "text summarization", "bleu", "rouge",
            "bertscore", "perplexity", "seq2seq", "vietnamese nlp", "spacy", "nltk",
            "diacritics", "xử lý văn bản", "xu ly van ban", "phân loại văn bản",
            "phan loai van ban", "tách từ", "văn bản tiếng việt", "van ban tieng viet",
        ),
        "weak_terms": ("text", "token", "corpus", "embedding", "embeddings", "language", "document", "word"),
        "extensions": (),
        "symbol_terms": ("tokenizer", "tokenize", "tfidf", "word2vec", "fasttext", "bert", "phobert", "ner", "bleu", "rouge", "nlp"),
        "default_query": "text classification tokenization",
    },
    "reinforcement-learning": {
        "strong_terms": (
            "reinforcement learning", "markov decision process", "mdp", "pomdp",
            "bellman", "bellman equation", "q-learning", "q learning", "sarsa",
            "dqn", "double dqn", "dueling dqn", "policy gradient", "actor-critic",
            "actor critic", "a2c", "a3c", "ppo", "sac", "ddpg", "td3",
            "multi-armed bandit", "multi-armed bandits", "dynamic programming",
            "policy iteration", "value iteration", "replay buffer", "experience replay",
            "gymnasium", "offline rl", "multi-agent rl", "temporal difference",
            "học tăng cường", "hoc tang cuong", "rl agent", "rl environment",
        ),
        "weak_terms": ("reward", "policy", "episode", "agent", "environment", "exploration", "rl"),
        "extensions": (),
        "symbol_terms": ("mdp", "bellman", "sarsa", "dqn", "ppo", "sac", "ddpg", "td3", "gymnasium", "bandit", "qlearning"),
        "default_query": "reinforcement learning ppo",
    },
    "time-series": {
        "strong_terms": (
            "time series", "time-series", "timeseries", "stationarity", "adf test",
            "autocorrelation", "acf", "pacf", "exponential smoothing", "holt-winters",
            "ets", "arima", "sarima", "sarimax", "prophet", "kalman filter",
            "kalman filtering", "n-beats", "temporal fusion transformer", "tcn",
            "backtesting", "rolling-origin", "rolling origin", "mase", "smape",
            "seasonality", "forecasting", "forecast evaluation", "quantile loss",
            "prediction interval", "chuỗi thời gian", "chuoi thoi gian",
            "dự báo chuỗi thời gian", "phân tích chuỗi thời gian", "statsmodels",
        ),
        "weak_terms": ("forecast", "trend", "seasonal", "temporal", "lag", "window", "series"),
        "extensions": (),
        "symbol_terms": ("arima", "sarima", "sarimax", "prophet", "kalman", "acf", "pacf", "mase", "ets", "backtest", "forecast"),
        "default_query": "time series forecasting arima",
    },
    "cloud-computing": {
        "strong_terms": (
            "cloud computing", "cloud-native", "cloud native", "aws", "amazon s3",
            "aws glue", "athena", "emr", "kinesis", "azure", "gcp", "google cloud",
            "kubernetes", "k8s", "docker", "container", "containers", "dockerfile",
            "serverless", "aws lambda", "terraform", "infrastructure as code", "iac",
            "vpc", "subnet", "subnets", "nat gateway", "iam", "iaas", "paas", "saas",
            "multi-cloud", "cross-cloud", "cloud architecture", "cloud security",
            "điện toán đám mây", "dien toan dam may",
        ),
        "weak_terms": ("cloud", "deploy", "deployment", "cluster", "region", "storage", "network", "scaling"),
        "extensions": (".tf", ".tfvars"),
        "symbol_terms": ("kubernetes", "k8s", "docker", "terraform", "aws", "gcp", "azure", "vpc", "iam", "s3", "glue"),
        "default_query": "kubernetes docker serverless",
    },
    "mlops": {
        "strong_terms": (
            "mlops", "llmops", "mlflow", "dvc", "model registry", "model serving",
            "feature store", "feature stores", "point-in-time join", "data drift",
            "concept drift", "drift monitoring", "monitor drift", "prediction drift",
            "population stability index", "psi drift", "kl divergence", "ks test",
            "training-serving skew", "canary rollout", "blue-green", "shadow deployment",
            "dynamic batching", "inference server", "fastapi", "sli", "slo",
            "error budget", "ci/cd", "cicd", "github actions", "automated retraining",
            "experiment tracking", "model card", "model versioning", "dataset versioning",
            "giám sát drift", "serve model", "deploy model", "production inference",
        ),
        "weak_terms": ("deploy", "serving", "drift", "monitoring", "monitor", "registry", "rollback", "pipeline"),
        "extensions": (),
        "symbol_terms": ("mlops", "llmops", "mlflow", "dvc", "fastapi", "drift", "psi", "canary", "rollout", "serving"),
        "default_query": "model serving drift monitoring",
    },
    "llm-agents": {
        "strong_terms": (
            "llm", "llms", "large language model", "ai agent", "ai agents", "llm agent",
            "multi-agent", "react agent", "plan-and-execute", "router agent",
            "langgraph", "mcp", "model context protocol", "tool calling",
            "function calling", "rag", "retrieval augmented generation", "bm25",
            "hybrid retrieval", "reciprocal rank fusion", "rrf", "reranking", "mmr",
            "chunking", "vector database", "pgvector", "qdrant", "milvus", "faiss",
            "hnsw", "ann search", "lora", "qlora", "peft", "fine-tuning", "rlhf",
            "dpo", "sft", "kv cache", "speculative decoding", "structured output",
            "context engineering", "context compression", "prompt engineering",
            "agent memory", "agent orchestration", "agent evaluation", "bpe",
            "wordpiece", "sentencepiece", "diffusion model", "gan",
        ),
        "weak_terms": ("agent", "prompt", "context", "embedding", "embeddings", "token", "vector", "retrieval", "tool"),
        "extensions": (),
        "symbol_terms": ("llm", "mcp", "rag", "bm25", "hnsw", "faiss", "qdrant", "milvus", "lora", "qlora", "peft", "rlhf", "dpo", "react"),
        "default_query": "agent orchestration react mcp",
    },
    "security": {
        "strong_terms": (
            "security", "prompt injection", "indirect injection", "owasp", "redaction",
            "secret redaction", "sandboxing", "sandbox", "sql injection", "sqli",
            "xss", "csrf", "least privilege", "path traversal", "tool poisoning",
            "memory poisoning", "adversarial robustness", "differential privacy",
            "federated learning", "hallucination mitigation", "abstention",
            "responsible ai", "bias detection", "fairness", "model safety",
            "denial of wallet", "authentication", "authorization", "bảo mật", "bao mat",
        ),
        "weak_terms": ("secret", "auth", "token", "permission", "safe", "safety", "privacy", "trust", "guard"),
        "extensions": (),
        "symbol_terms": ("redact", "sanitize", "sandbox", "owasp", "sqli", "xss", "csrf", "injection", "auth", "encrypt"),
        "default_query": "prompt injection defense",
    },
    "research": {
        "strong_terms": (
            "research methodology", "literature review", "ablation study",
            "ablation studies", "experimental design", "reproducibility",
            "baseline comparison", "benchmark design", "statistical significance",
            "hypothesis testing", "bootstrap", "confidence interval", "effect size",
            "multiple testing", "bonferroni", "fdr", "bayesian", "monte carlo",
            "maximum likelihood", "numerical integration", "ode solver", "cubic spline",
            "sparse matrix", "sparse matrices", "scipy", "numpy", "jupyter",
            "validity threats", "nghiên cứu", "scientific computing",
        ),
        "weak_terms": ("research", "paper", "experiment", "benchmark", "ablation", "baseline", "statistics", "proof"),
        "extensions": (".ipynb",),
        "symbol_terms": ("ablation", "bootstrap", "hypothesis", "pvalue", "scipy", "numpy", "spline", "quadrature", "benchmark"),
        "default_query": "experimental design ablation",
    },
    "performance-optimization": {
        "strong_terms": (
            "performance optimization", "model optimization", "quantization", "pruning",
            "knowledge distillation", "mixed precision", "bf16", "fp16", "int8", "int4",
            "nf4", "ptq", "qat", "onnx", "tensorrt", "torch.compile", "torch compile",
            "operator fusion", "cuda", "gpu memory", "vram", "memory coalescing",
            "warp divergence", "roofline model", "arithmetic intensity", "ddp", "fsdp",
            "zero redundancy", "distributed training", "edge ai", "latency budget",
            "profiling", "profiler", "memory optimization", "vectorization",
            "tối ưu hiệu năng", "gpu profiling", "inference optimization",
        ),
        "weak_terms": ("optimization", "optimize", "latency", "throughput", "memory", "speed", "fast", "gpu", "cpu", "cuda"),
        "extensions": (".cu", ".cuh", ".onnx"),
        "symbol_terms": ("cuda", "quantize", "quantization", "prune", "pruning", "distill", "onnx", "tensorrt", "fsdp", "ddp", "profiler"),
        "default_query": "quantization calibration",
    },
    "architecture-design": {
        "strong_terms": (
            "architecture design", "system architecture", "software architecture",
            "design patterns", "design pattern", "solid principles", "microservices",
            "event-driven", "modular design", "mermaid diagram", "c4 model",
            "api contract", "architectural decision", "adr", "clean architecture",
            "hexagonal architecture", "domain-driven design", "ddd",
            "kiến trúc hệ thống",
        ),
        "weak_terms": ("architecture", "design", "diagram", "pattern", "module", "interface", "boundary"),
        "extensions": (".mmd", ".puml", ".mermaid"),
        "symbol_terms": ("architecture", "adapter", "factory", "strategy", "facade", "repository"),
        "default_query": "software architecture design",
    },
    "feature-implementation": {
        "strong_terms": (
            "feature implementation", "implement feature", "pyproject.toml",
            "type hints", "dataclass", "dataclasses", "rest api", "pydantic",
            "python packaging", "cli tool", "endpoint", "pagination",
            "serialization", "deserialization",
        ),
        "weak_terms": ("implement", "feature", "build", "create", "add", "function", "class", "api"),
        "extensions": (),
        "symbol_terms": ("endpoint", "handler", "serializer", "controller", "router"),
        "default_query": "python packaging typing",
    },
    "debugging": {
        "strong_terms": (
            "debug", "debugging", "traceback", "stack trace", "git bisect",
            "silent bug", "root cause", "troubleshoot", "troubleshooting",
            "segfault", "deadlock", "memory leak", "nan loss", "exploding gradient",
            "off-by-one", "regression bug", "gỡ lỗi",
        ),
        "weak_terms": ("bug", "error", "crash", "fail", "failing", "broken", "fix", "issue"),
        "extensions": (),
        "symbol_terms": ("traceback", "debug", "bisect", "troubleshoot"),
        "default_query": "debugging ml pipelines",
    },
    "refactoring": {
        "strong_terms": (
            "refactor", "refactoring", "extract function", "extract class",
            "decouple", "decompose", "eliminate duplication", "technical debt",
            "modularize", "simplify control flow", "dead code", "tái cấu trúc",
        ),
        "weak_terms": ("cleanup", "clean up", "reorganize", "simplify", "restructure", "rename"),
        "extensions": (),
        "symbol_terms": ("refactor", "decompose"),
        "default_query": "python packaging modular design",
    },
    "testing": {
        "strong_terms": (
            "unit test", "unit tests", "unit testing", "integration test",
            "integration tests", "pytest", "unittest", "property-based testing",
            "golden fixture", "golden fixtures", "test pyramid", "test coverage",
            "regression test", "smoke test", "mocking", "kiểm thử", "kiem thu",
        ),
        "weak_terms": ("test", "tests", "testing", "assert", "fixture", "mock", "verify"),
        "extensions": (),
        "symbol_terms": ("pytest", "unittest", "fixture", "mock", "assert"),
        "default_query": "unit tests data contracts",
    },
}

_HIGH_PERF_TERMS = frozenset({
    "cuda", "gpu memory", "vram", "memory coalescing", "warp divergence",
    "roofline model", "arithmetic intensity", "ddp", "fsdp", "zero redundancy",
    "distributed training", "profiling", "profiler", "memory optimization",
    "vectorization", "gpu profiling", "cpu", "gpu", "mixed precision",
})

_MODEL_OPT_TERMS = frozenset({
    "quantization", "pruning", "knowledge distillation",
    "bf16", "fp16", "int8", "int4", "nf4", "ptq", "qat", "onnx", "tensorrt",
    "torch.compile", "torch compile", "operator fusion", "edge ai",
    "latency budget", "model optimization", "inference optimization",
})

_SUGGESTED_SOURCES: dict[str, tuple[str, ...]] = {
    "database": ("Official RDBMS documentation (PostgreSQL, SQLite, MySQL)", "Database indexing & query planner guides"),
    "data-engineering": ("Apache Airflow / Spark / Kafka / dbt official docs", "Data modeling & lakehouse architecture references"),
    "machine-learning": ("scikit-learn / XGBoost / LightGBM official documentation", "Peer-reviewed ML evaluation references"),
    "deep-learning": ("PyTorch / TensorFlow official documentation", "Original architecture papers (arXiv / peer-reviewed)"),
    "computer-vision": ("Torchvision / OpenCV / COCO official documentation", "Peer-reviewed CV architecture papers"),
    "nlp": ("Hugging Face Transformers / spaCy documentation", "ACL Anthology & Vietnamese NLP references (PhoBERT/VnCoreNLP)"),
    "reinforcement-learning": ("Gymnasium official documentation", "Sutton & Barto / peer-reviewed RL algorithm papers"),
    "time-series": ("statsmodels / Prophet official documentation", "Forecasting: Principles and Practice"),
    "cloud-computing": ("AWS / GCP / Azure / Kubernetes official documentation", "Terraform & Docker official references"),
    "mlops": ("MLflow / DVC / FastAPI official documentation", "Production ML monitoring & SRE guides"),
    "llm-agents": ("Model Context Protocol (MCP) specification", "Official LLM / RAG framework documentation"),
    "responsible-ai": ("OWASP LLM Top 10 & Application Security Verification Standard", "NIST AI Risk Management Framework"),
    "security": ("OWASP official security guides", "Framework-specific security advisories"),
    "research": ("NumPy / SciPy / statsmodels official documentation", "Statistical methodology & reproducibility standards"),
    "model-optimization": ("PyTorch quantization / ONNX Runtime / TensorRT docs",),
    "high-performance-computing": ("NVIDIA CUDA Toolkit & PyTorch Profiler documentation",),
    "graphql": ("GraphQL Foundation official specification", "Apollo Federation / GraphQL framework docs"),
    "solidity": ("Solidity official documentation", "Ethereum Yellow Paper & OpenZeppelin security docs"),
    "default": ("Official upstream documentation for the target technology", "Peer-reviewed papers or formal specifications"),
}

_VERSION_REGEX = re.compile(
    r"(?<![\w/])([a-z][a-z0-9_-]*)(?:\s*==?\s*|\s+)(\d+\.\d+(?:\.\d+)?(?:\+[a-z0-9.]+)?)(?![\w.])",
    re.I,
)
_EXACT_VERSION_REGEX = re.compile(
    r"(?<![\w/])([a-z][a-z0-9_-]*)=([a-z0-9][a-z0-9._+-]*)(?![\w.-])",
    re.I,
)

# Catalog domain IDs that currently exist as taxonomy children with dedicated parent scopes.
_EMPTY_CHILD_FALLBACK: dict[str, str] = {
    "architecture": "software-engineering",
    "backend": "software-engineering",
    "frontend": "software-engineering",
    "security": "responsible-ai",
}

_AMBIGUOUS_SINGLE_WORDS = frozenset(
    term
    for rule in _CATEGORY_RULES.values()
    for term in rule["weak_terms"]
) | frozenset({"file", "code", "app", "service", "system", "stuff", "thing", "help", "check", "update", "fix"})


def _normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _contains_term(norm_text: str, term: str) -> bool:
    escaped = re.escape(_normalize_text(term))
    return re.search(rf"(?<!\w){escaped}(?!\w)", norm_text, re.UNICODE) is not None


def _split_symbol_tokens(symbols: list[str] | tuple[str, ...]) -> set[str]:
    out: set[str] = set()
    for sym in symbols:
        if not isinstance(sym, str):
            continue
        # Split camelCase, snake_case, dots, slashes.
        expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", sym)
        for tok in re.findall(r"[^\W_]+", expanded.casefold(), re.UNICODE):
            out.add(tok)
    return out


def _extract_version_hints(task: str) -> list[str]:
    hints: set[str] = set()
    norm = _normalize_text(task)
    for match in _VERSION_REGEX.finditer(norm):
        raw_name, label = match.group(1), match.group(2)
        canonical = _KNOWN_TECH_ALIASES.get(raw_name)
        if canonical is not None:
            hints.add(f"{canonical}={label}")
    for match in _EXACT_VERSION_REGEX.finditer(norm):
        raw_name, label = match.group(1), match.group(2)
        canonical = _KNOWN_TECH_ALIASES.get(raw_name)
        if canonical is not None and re.search(r"\d", label):
            hints.add(f"{canonical}={label}")
    return sorted(hints)


def _match_file_extensions(files: list[str] | tuple[str, ...]) -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {}
    for raw in files:
        if not isinstance(raw, str) or not raw.strip():
            continue
        lower = raw.replace("\\", "/").lower()
        name = lower.rsplit("/", 1)[-1]
        if name == "dockerfile" or name.startswith("dockerfile.") or name in {"docker-compose.yml", "docker-compose.yaml"}:
            hits.setdefault("cloud-computing", []).append(name)
        if ".github/workflows/" in lower and lower.endswith((".yml", ".yaml")):
            hits.setdefault("mlops", []).append(".github/workflows")
        if re.match(r"^(?:test_.*\.py|.*_test\.py)$", name):
            hits.setdefault("testing", []).append("test_*.py")
        for cat, rule in _CATEGORY_RULES.items():
            for ext in rule["extensions"]:
                if lower.endswith(ext):
                    hits.setdefault(cat, []).append(ext)
    return {k: sorted(set(v)) for k, v in sorted(hits.items())}


def _is_trivial_task(task: str) -> bool:
    stripped = task.strip()
    if not stripped:
        return True
    return any(pat.match(stripped) for pat in _TRIVIAL_PATTERNS)


def _is_ambiguous_only(norm_task: str) -> bool:
    words = re.findall(r"[^\W_]+", norm_task, re.UNICODE)
    if not words:
        return True
    meaningful = [w for w in words if w not in _QUERY_STOP_WORDS]
    if not meaningful:
        return True
    return len(meaningful) <= 2 and all(w in _AMBIGUOUS_SINGLE_WORDS for w in meaningful)


def _load_taxonomy_domains(knowledge_root: Path | None) -> set[str] | None:
    if knowledge_root is None:
        return None
    _, tax_path = safe_repo_path(knowledge_root, "taxonomy.json", must_exist=True)
    data = json.loads(tax_path.read_text(encoding="utf-8"))
    domains = data.get("domains")
    if not isinstance(domains, list):
        raise IntegrationError("invalid taxonomy.json: missing domains list")
    return {d["id"] for d in domains if isinstance(d, dict) and isinstance(d.get("id"), str)}


def classify_task(
    task: str,
    *,
    files: list[str] | tuple[str, ...] = (),
    symbols: list[str] | tuple[str, ...] = (),
    domain_overrides: list[str] | tuple[str, ...] = (),
    taxonomy_domains: set[str] | None = None,
) -> dict[str, Any]:
    """Deterministically classify a task across the 19 supported categories.

    Returns a dictionary containing `categories`, `domains`, `should_retrieve`,
    `confidence`, `evidence`, `skip_reason`, `version_hints`, and
    `classification_ms`.
    """
    t0 = time.perf_counter()
    if not isinstance(task, str):
        raise IntegrationError("task must be a string")

    norm_task = _normalize_text(task)
    # Strip fenced code blocks before term extraction so huge pasted code never dominates.
    cleaned_task = re.sub(r"```[\s\S]*?```", " ", norm_task)
    cleaned_task = re.sub(r"\s+", " ", cleaned_task).strip()

    version_hints = _extract_version_hints(task)
    file_hits = _match_file_extensions(files)
    symbol_tokens = _split_symbol_tokens(symbols)

    normalized_overrides: list[str] = []
    rejected_overrides: list[str] = []
    for raw in domain_overrides:
        if not isinstance(raw, str):
            continue
        dom = raw.strip().lower()
        if not dom:
            continue
        if taxonomy_domains is not None and dom not in taxonomy_domains:
            if dom not in rejected_overrides:
                rejected_overrides.append(dom)
            continue
        if dom not in normalized_overrides:
            normalized_overrides.append(dom)

    category_scores: dict[str, int] = {}
    strong_evidence: dict[str, list[str]] = {}
    weak_evidence: dict[str, list[str]] = {}
    symbol_evidence: dict[str, list[str]] = {}

    for cat in TASK_CATEGORIES:
        rule = _CATEGORY_RULES[cat]
        s_hits = sorted(t for t in rule["strong_terms"] if _contains_term(cleaned_task, t))
        w_hits = sorted(t for t in rule["weak_terms"] if _contains_term(cleaned_task, t))
        sym_hits = sorted(t for t in rule["symbol_terms"] if t in symbol_tokens)
        ext_hits = file_hits.get(cat, [])

        # Rule: never activate a domain/framework from a single ambiguous word alone.
        activated = bool(s_hits or sym_hits or ext_hits or len(w_hits) >= 2)
        if not activated:
            if s_hits or w_hits:
                weak_evidence[cat] = w_hits
            continue

        score = len(s_hits) * 4 + len(sym_hits) * 3 + len(ext_hits) * 3 + len(w_hits)
        category_scores[cat] = score
        if s_hits:
            strong_evidence[cat] = s_hits
        if w_hits:
            weak_evidence[cat] = w_hits
        if sym_hits:
            symbol_evidence[cat] = sym_hits

    # Also let exact version hints reinforce their affiliated domains.
    for hint in version_hints:
        tech = hint.split("=", 1)[0]
        if tech == "pytorch" and "deep-learning" not in category_scores:
            category_scores["deep-learning"] = 3
            strong_evidence.setdefault("deep-learning", []).append(hint)
        elif tech == "fastapi" and "mlops" not in category_scores and "feature-implementation" not in category_scores:
            category_scores["mlops"] = 3
            strong_evidence.setdefault("mlops", []).append(hint)
        elif tech == "sqlite" and "sql" not in category_scores:
            category_scores["sql"] = 3
            strong_evidence.setdefault("sql", []).append(hint)
        elif tech == "scikit-learn" and "machine-learning" not in category_scores:
            category_scores["machine-learning"] = 3
            strong_evidence.setdefault("machine-learning", []).append(hint)
        elif tech == "apache-airflow" and "data-engineering" not in category_scores:
            category_scores["data-engineering"] = 3
            strong_evidence.setdefault("data-engineering", []).append(hint)
        elif tech == "torchvision" and "computer-vision" not in category_scores:
            category_scores["computer-vision"] = 3
            strong_evidence.setdefault("computer-vision", []).append(hint)
        elif tech == "statsmodels" and "time-series" not in category_scores:
            category_scores["time-series"] = 3
            strong_evidence.setdefault("time-series", []).append(hint)

    # Order categories deterministically: score desc, then id asc.
    categories = [
        cat for cat, _ in sorted(category_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    # Map categories to verified taxonomy domains with scores.
    domain_scores: dict[str, int] = {}
    for cat in categories:
        cat_score = category_scores[cat]
        mapped = CATEGORY_DOMAINS[cat]
        if cat == "performance-optimization":
            has_hpc = any(_contains_term(cleaned_task, t) for t in _HIGH_PERF_TERMS)
            has_mopt = any(_contains_term(cleaned_task, t) for t in _MODEL_OPT_TERMS)
            if has_hpc and not has_mopt:
                mapped = ("high-performance-computing",)
            elif has_mopt and not has_hpc:
                mapped = ("model-optimization",)
            elif has_hpc and has_mopt:
                mapped = ("model-optimization", "high-performance-computing")
        elif cat == "security":
            # Default primary domain for security entries in taxonomy/catalog.
            mapped = ("responsible-ai", "security")
            if _contains_term(cleaned_task, "sql injection") or _contains_term(cleaned_task, "sqli"):
                mapped = ("database", "responsible-ai")
            elif _contains_term(cleaned_task, "mcp"):
                mapped = ("llm-agents", "responsible-ai")
        elif cat == "research":
            mapped = ("research",)
            if any(_contains_term(cleaned_task, t) for t in ("bayesian", "bootstrap", "hypothesis testing", "confidence interval")):
                mapped = ("research", "probability-statistics")
        elif cat == "mlops":
            has_devops = any(_contains_term(cleaned_task, t) for t in ("ci/cd", "cicd", "github actions"))
            mapped = ("mlops", "devops") if has_devops else ("mlops",)
        elif cat == "data-engineering":
            has_big = any(_contains_term(cleaned_task, t) for t in ("spark", "pyspark", "flink", "kafka", "distributed"))
            mapped = ("data-engineering", "big-data") if has_big else ("data-engineering",)
        elif cat == "architecture-design":
            mapped = ("architecture", "software-engineering")
        elif cat == "feature-implementation":
            mapped = ("programming",)
        elif cat == "refactoring":
            mapped = ("programming",)
        elif cat == "machine-learning":
            mapped = ("machine-learning",)
        elif cat == "llm-agents":
            has_gen = any(_contains_term(cleaned_task, t) for t in ("diffusion model", "gan", "image generation"))
            mapped = ("generative-ai", "llm-agents") if has_gen else ("llm-agents",)

        for idx, dom in enumerate(mapped):
            if taxonomy_domains is not None and dom not in taxonomy_domains:
                continue
            weight = cat_score if idx == 0 else max(1, cat_score - 1)
            domain_scores[dom] = max(domain_scores.get(dom, 0), weight)

    inferred_domains = [
        dom for dom, _ in sorted(domain_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    # Explicit user domain_overrides ALWAYS take highest precedence.
    domains: list[str] = list(normalized_overrides)
    for dom in inferred_domains:
        if dom not in domains:
            domains.append(dom)

    # Determine whether retrieval should be skipped or executed.
    has_strong_signal = bool(strong_evidence or symbol_evidence or file_hits or version_hints)
    has_override = bool(normalized_overrides)
    trivial = _is_trivial_task(task)
    ambiguous_only = _is_ambiguous_only(cleaned_task)

    skip_reason: str | None = None
    if has_override:
        should_retrieve = True
    elif trivial and not has_strong_signal:
        should_retrieve = False
        skip_reason = "non-technical-or-trivial-task"
        categories = []
        domains = []
    elif not categories and ambiguous_only:
        should_retrieve = False
        skip_reason = "ambiguous-or-insufficient-signal"
        domains = []
    elif not cleaned_task:
        should_retrieve = False
        skip_reason = "non-technical-or-trivial-task"
        domains = []
    else:
        # Either matched known category(ies) OR is a specific unknown technical task
        # (e.g. "Configure GraphQL schema federation") that should honestly return no-results.
        should_retrieve = True

    # Confidence calculation (deterministic, bounded 0.0..1.0).
    if has_override:
        confidence = 0.95
    elif not should_retrieve:
        confidence = 0.0
    elif categories:
        top_score = max(category_scores.values())
        base = min(0.95, 0.45 + top_score * 0.08)
        if len(domains) >= 3 and top_score <= 4:
            base = min(base, 0.58)
        confidence = round(base, 4)
    else:
        # Specific technical query outside known taxonomy keywords.
        confidence = 0.25

    evidence: dict[str, Any] = {
        "strong_terms": {k: v for k, v in sorted(strong_evidence.items())},
        "weak_terms": {k: v for k, v in sorted(weak_evidence.items())},
        "file_extensions": file_hits,
        "symbols": {k: v for k, v in sorted(symbol_evidence.items())},
        "domain_overrides": normalized_overrides,
    }
    if rejected_overrides:
        evidence["rejected_domain_overrides"] = sorted(rejected_overrides)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "categories": categories,
        "domains": domains,
        "should_retrieve": should_retrieve,
        "confidence": confidence,
        "evidence": evidence,
        "skip_reason": skip_reason,
        "version_hints": version_hints,
        "classification_ms": elapsed_ms,
    }


def _extract_focused_keywords(task: str, max_tokens: int = 6) -> str:
    """Extract concise technical keywords from task text (never raw source files)."""
    cleaned = re.sub(r"```[\s\S]*?```", " ", task)
    cleaned = re.sub(r"`([^`]+)`", r" \1 ", cleaned)
    cleaned = _normalize_text(cleaned)

    # First replace known Vietnamese technical phrases with canonical English terms.
    translated_parts: list[str] = []
    for vn_phrase, en_terms in _VIETNAMESE_PHRASES:
        if _contains_term(cleaned, vn_phrase):
            translated_parts.extend(en_terms.split())

    # Remove non-ASCII residual Vietnamese tokens if we already have translations,
    # while keeping ASCII technical identifiers (e.g. sql, cnn, tokenization, index).
    raw_tokens = re.findall(r"[^\W_]+", cleaned, re.UNICODE)
    ordered: list[str] = []
    seen: set[str] = set()

    for tok in translated_parts:
        if tok not in _QUERY_STOP_WORDS and tok not in seen:
            seen.add(tok)
            ordered.append(tok)

    for tok in raw_tokens:
        if tok in _QUERY_STOP_WORDS or len(tok) <= 1:
            continue
        if translated_parts and not tok.isascii():
            continue
        # Drop bare version numbers already passed via version filters.
        if re.fullmatch(r"\d+", tok):
            continue
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)

    query = " ".join(ordered[:max_tokens]).strip()
    if len(query) > 160:
        query = query[:160].rsplit(" ", 1)[0].strip()
    return query


def _domain_specific_query(domain: str, classification: dict[str, Any], task: str) -> str:
    """Build a focused 2-6 token query tailored to a single taxonomy domain."""
    evidence = classification.get("evidence") or {}
    strong_terms: dict[str, list[str]] = evidence.get("strong_terms") or {}
    symbols_map: dict[str, list[str]] = evidence.get("symbols") or {}

    picked: list[str] = []
    seen: set[str] = set()

    def _add_words(text: str) -> None:
        norm = _normalize_text(text)
        # Translate Vietnamese terms before tokenizing.
        for vn_phrase, en_terms in _VIETNAMESE_PHRASES:
            if _contains_term(norm, vn_phrase):
                for w in en_terms.split():
                    if w not in _QUERY_STOP_WORDS and w not in seen:
                        seen.add(w)
                        picked.append(w)
                return
        for w in re.findall(r"[^\W_]+", norm, re.UNICODE):
            if w in _QUERY_STOP_WORDS or len(w) <= 1 or re.fullmatch(r"\d+", w):
                continue
            if not w.isascii():
                continue
            if w not in seen:
                seen.add(w)
                picked.append(w)

    # Collect terms from categories mapped to this domain.
    matched_cats = [
        cat for cat in classification.get("categories", ())
        if domain in CATEGORY_DOMAINS.get(cat, ()) or (
            domain in _EMPTY_CHILD_FALLBACK.values()
            and any(_EMPTY_CHILD_FALLBACK.get(d) == domain for d in CATEGORY_DOMAINS.get(cat, ()))
        )
    ]
    for cat in matched_cats:
        for term in strong_terms.get(cat, ()):
            if domain == "model-optimization" and term in _HIGH_PERF_TERMS:
                continue
            if domain == "high-performance-computing" and term in _MODEL_OPT_TERMS:
                continue
            _add_words(term)
        for sym in symbols_map.get(cat, ()):
            _add_words(sym)

    # Include any Vietnamese-translated extra keywords directly from task for this domain.
    if domain == "nlp" and _contains_term(_normalize_text(task), "tokenization"):
        _add_words("tokenization")
    if domain == "database" and _contains_term(_normalize_text(task), "index"):
        _add_words("index")
    if domain == "mlops" and _contains_term(_normalize_text(task), "fastapi"):
        _add_words("fastapi model serving")

    # Trim noisy generic prefixes if we already have strong domain words.
    if not picked:
        if matched_cats:
            picked = _CATEGORY_RULES[matched_cats[0]]["default_query"].split()
        else:
            fallback = _extract_focused_keywords(task, max_tokens=5)
            return fallback

    query = " ".join(picked[:5]).strip()
    if len(query) > 160:
        query = query[:160].rsplit(" ", 1)[0].strip()
    return query


def _versions_for_domain(
    version_hints: list[str] | tuple[str, ...],
    domain: str | None,
    single_domain: bool,
) -> list[str]:
    if not version_hints:
        return []
    if domain is None or single_domain:
        return sorted(set(version_hints))
    matched: list[str] = []
    for hint in version_hints:
        tech = hint.split("=", 1)[0]
        affinities = _TECH_DOMAIN_AFFINITY.get(tech, ())
        if domain in affinities:
            matched.append(hint)
    return sorted(set(matched))


def build_queries(
    classification: dict[str, Any],
    task: str,
    *,
    max_queries: int = 3,
) -> list[dict[str, Any]]:
    """Construct focused, progressive-disclosure knowledge queries.

    Each returned item is `{"query", "domain", "versions", "mode"}`.
    Uses `"summary"` by default and `"metadata"` when multi-domain routing
    is ambiguous. Never emits full source files as queries.
    """
    if isinstance(max_queries, bool) or not isinstance(max_queries, int) or max_queries < 1:
        raise IntegrationError(f"max_queries must be an integer >= 1, got {max_queries!r}")
    if not isinstance(task, str):
        raise IntegrationError("task must be a string")
    if not classification.get("should_retrieve"):
        return []

    domains: list[str] = list(classification.get("domains") or [])
    overrides = set((classification.get("evidence") or {}).get("domain_overrides") or ())
    version_hints: list[str] = list(classification.get("version_hints") or [])
    confidence = float(classification.get("confidence", 0.0))

    mode = "summary"
    if len(domains) >= 2 and confidence < 0.65:
        mode = "metadata"
    elif len(domains) >= 4 and not overrides:
        mode = "metadata"

    queries: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str | None, str]] = set()

    if not domains:
        q_text = _extract_focused_keywords(task, max_tokens=6)
        if q_text:
            queries.append({
                "query": q_text,
                "domain": None,
                "versions": sorted(set(version_hints)),
                "mode": mode,
            })
        return queries[:max_queries]

    # Build one focused query per prioritized domain (deduplicating empty-child fallbacks
    # ONLY when not explicitly overridden by the user).
    effective_domains: list[str] = []
    for dom in domains:
        target = dom
        if dom not in overrides and dom in _EMPTY_CHILD_FALLBACK:
            fallback = _EMPTY_CHILD_FALLBACK[dom]
            if fallback in domains or dom in {"architecture", "security"}:
                target = fallback
        if target not in effective_domains:
            effective_domains.append(target)

    single_domain = len(effective_domains) == 1
    for dom in effective_domains:
        if len(queries) >= max_queries:
            break
        q_text = _domain_specific_query(dom, classification, task)
        if not q_text:
            continue
        pair = (dom, q_text)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        queries.append({
            "query": q_text,
            "domain": dom,
            "versions": _versions_for_domain(version_hints, dom, single_domain),
            "mode": mode,
        })

    return queries[:max_queries]


# ---------------------------------------------------------------------------
# Read-only local catalog retrieval (zero-dependency fallback when adapter=None)
# ---------------------------------------------------------------------------

def _search_tokens(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold(), re.UNICODE)) - _SEARCH_STOP_WORDS


def _contains_alias(query: str, alias: str) -> bool:
    words = re.findall(r"[^\W_]+", query.casefold(), re.UNICODE)
    phrase = re.findall(r"[^\W_]+", alias.casefold(), re.UNICODE)
    return bool(phrase) and any(
        words[i : i + len(phrase)] == phrase for i in range(len(words) - len(phrase) + 1)
    )


def _rank_entry(entry: dict[str, Any], query: str) -> tuple[int, list[str]]:
    query_tokens = _search_tokens(query)
    if not query_tokens:
        return 0, []
    weights = (
        ("title", 8),
        ("aliases", 7),
        ("tags", 5),
        ("subdomain", 3),
        ("domain", 2),
        ("summary", 1),
    )
    score = 0
    matched: set[str] = set()
    focused: set[str] = set()
    for field, weight in weights:
        value = entry.get(field, "")
        available = _search_tokens(" ".join(value) if isinstance(value, list) else str(value))
        overlap = query_tokens & available
        score += len(overlap) * weight
        matched.update(overlap)
        if field in {"title", "aliases", "tags"}:
            focused.update(overlap)

    phrase = " ".join(query.casefold().split())
    exact_pool = [entry.get("title", ""), *(entry.get("aliases") or [])]
    exact = phrase in [" ".join(str(v).casefold().split()) for v in exact_pool]
    if exact:
        score += 20

    if not exact and len(query_tokens) > 1:
        alias_match = any(_contains_alias(query, str(a)) for a in (entry.get("aliases") or []))
        supported = focused and (
            len(focused) >= 2
            or len(matched) / len(query_tokens) >= 0.5
            or alias_match
        )
        if not supported:
            score = 0

    return score, sorted(query_tokens - matched)


def _expand_domain_scope(domains: list[dict[str, Any]], selected: str | None) -> set[str]:
    all_ids = {d["id"] for d in domains}
    if selected is None:
        return all_ids
    if selected not in all_ids:
        raise IntegrationError(f"unknown domain: {selected}")
    scope = {selected}
    while True:
        expanded = scope | {d["id"] for d in domains if d.get("parent") in scope}
        if expanded == scope:
            return scope
        scope = expanded


def _load_catalog_readonly(knowledge_root: Path) -> dict[str, Any]:
    root = Path(knowledge_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"knowledge root not found: {root}")
    _, catalog_path = safe_repo_path(root, "catalog.json", must_exist=True)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if (
        not isinstance(catalog, dict)
        or type(catalog.get("schema_version")) is not int
        or catalog["schema_version"] != 1
        or not isinstance(catalog.get("domains"), list)
        or not isinstance(catalog.get("entries"), list)
    ):
        raise IntegrationError("invalid catalog.json schema")
    return catalog


def _local_search(
    catalog: dict[str, Any],
    query: str,
    *,
    domain: str | None,
    versions: tuple[str, ...],
    top_k: int,
    mode: str,
    budget: int,
) -> dict[str, Any]:
    scope = _expand_domain_scope(catalog["domains"], domain)
    constraints: list[tuple[str, str]] = []
    for ver in versions:
        pair = ver.split("=", 1)
        if len(pair) != 2 or not all(pair):
            raise IntegrationError(f"invalid version constraint: {ver!r}")
        constraints.append((pair[0], pair[1]))

    ranked: list[tuple[int, str, list[str], dict[str, Any]]] = []
    for entry in catalog["entries"]:
        if entry.get("domain") not in scope or entry.get("verification_status") != "verified":
            continue
        tech_versions = entry.get("technology_versions") or {}
        if any(label not in tech_versions.get(name, []) for name, label in constraints):
            continue
        score, missing = _rank_entry(entry, query)
        if score > 0:
            ranked.append((score, entry["id"], missing, entry))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    results: list[dict[str, Any]] = []
    used_bytes = 0
    for score, _, missing, entry in ranked[:top_k]:
        record: dict[str, Any] = {
            k: v for k, v in entry.items()
            if k not in {"summary", "content_sha256"}
        }
        record["score"] = score
        record["unmatched_query_terms"] = missing
        record["trust"] = TRUST_LABEL
        if mode == "summary":
            record["summary"] = redact_sensitive(str(entry.get("summary", "")))
        item_bytes = utf8_bytes(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False))
        if used_bytes + item_bytes > budget:
            continue
        used_bytes += item_bytes
        results.append(record)

    status = "ok" if results else "no-results"
    return {
        "status": status,
        "results": results,
        "matched": len(ranked),
    }


def _suggested_sources_for(domain: str | None, query: str) -> list[str]:
    norm_q = _normalize_text(query)
    if "graphql" in norm_q:
        return list(_SUGGESTED_SOURCES["graphql"])
    if "solidity" in norm_q or "smart contract" in norm_q:
        return list(_SUGGESTED_SOURCES["solidity"])
    if domain and domain in _SUGGESTED_SOURCES:
        return list(_SUGGESTED_SOURCES[domain])
    return list(_SUGGESTED_SOURCES["default"])


def _sanitize_result_record(raw: dict[str, Any]) -> dict[str, Any]:
    record = dict(raw)
    record["trust"] = TRUST_LABEL
    if "summary" in record and isinstance(record["summary"], str):
        record["summary"] = redact_sensitive(record["summary"])
    if "content" in record and isinstance(record["content"], str):
        record["content"] = redact_sensitive(record["content"])
    return record


def route_and_retrieve(
    task: str,
    *,
    adapter: Any = None,
    knowledge_root: Path | None = None,
    files: list[str] | tuple[str, ...] = (),
    symbols: list[str] | tuple[str, ...] = (),
    domain_overrides: list[str] | tuple[str, ...] = (),
    max_queries: int = 3,
    top_k: int = 3,
    budget_per_query: int = 4096,
) -> dict[str, Any]:
    """Classify a task, build focused queries, retrieve, and deduplicate entries."""
    if isinstance(max_queries, bool) or not isinstance(max_queries, int) or max_queries < 1:
        raise IntegrationError(f"max_queries must be >= 1, got {max_queries!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise IntegrationError(f"top_k must be >= 1, got {top_k!r}")
    if isinstance(budget_per_query, bool) or not isinstance(budget_per_query, int) or budget_per_query < 512:
        raise IntegrationError(f"budget_per_query must be >= 512, got {budget_per_query!r}")

    root = Path(knowledge_root).resolve() if knowledge_root is not None else DEFAULT_KNOWLEDGE_ROOT
    taxonomy_domains: set[str] | None = None
    catalog: dict[str, Any] | None = None
    load_unavailable: str | None = None

    if adapter is None:
        try:
            taxonomy_domains = _load_taxonomy_domains(root)
            catalog = _load_catalog_readonly(root)
        except (FileNotFoundError, OSError, IntegrationError) as exc:
            load_unavailable = redact_sensitive(str(exc))
    else:
        try:
            if root.is_dir():
                taxonomy_domains = _load_taxonomy_domains(root)
        except (FileNotFoundError, OSError, IntegrationError):
            taxonomy_domains = None

    classification = classify_task(
        task,
        files=files,
        symbols=symbols,
        domain_overrides=domain_overrides,
        taxonomy_domains=taxonomy_domains,
    )

    if not classification["should_retrieve"]:
        return {
            "status": "ok",
            "should_retrieve": False,
            "trust": TRUST_LABEL,
            "classification": classification,
            "queries": [],
            "results": [],
            "gaps": [],
            "metrics": {
                "classification_ms": classification["classification_ms"],
                "queries_run": 0,
                "entries_retrieved": 0,
                "context_bytes": 0,
                "duplicates_avoided": 0,
                "skipped_retrieval": True,
            },
        }

    queries = build_queries(classification, task, max_queries=max_queries)

    if adapter is None and catalog is None:
        return {
            "status": "unavailable",
            "should_retrieve": True,
            "trust": TRUST_LABEL,
            "classification": classification,
            "queries": queries,
            "results": [],
            "gaps": [
                {
                    "domain": q["domain"],
                    "query": q["query"],
                    "reason": load_unavailable or "knowledge-base-unavailable",
                    "suggested_sources": _suggested_sources_for(q["domain"], q["query"]),
                }
                for q in queries
            ],
            "metrics": {
                "classification_ms": classification["classification_ms"],
                "queries_run": 0,
                "entries_retrieved": 0,
                "context_bytes": 0,
                "duplicates_avoided": 0,
                "skipped_retrieval": False,
            },
        }

    results: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    duplicates_avoided = 0
    queries_run = 0
    queries_with_hits = 0
    queries_failed = 0

    for q in queries:
        queries_run += 1
        try:
            if adapter is not None:
                raw_resp = adapter.search(
                    q["query"],
                    domain=q["domain"],
                    versions=tuple(q["versions"]),
                    top_k=top_k,
                    mode=q["mode"],
                    budget=budget_per_query,
                )
                payload = raw_resp[0] if isinstance(raw_resp, tuple) else raw_resp
                if not isinstance(payload, dict):
                    raise IntegrationError("adapter.search must return a dict payload")
            else:
                assert catalog is not None
                payload = _local_search(
                    catalog,
                    q["query"],
                    domain=q["domain"],
                    versions=tuple(q["versions"]),
                    top_k=top_k,
                    mode=q["mode"],
                    budget=budget_per_query,
                )
        except Exception as exc:  # noqa: BLE001 — surface structured error status cleanly
            queries_failed += 1
            gaps.append({
                "domain": q["domain"],
                "query": q["query"],
                "reason": f"query-error: {redact_sensitive(str(exc))}",
                "suggested_sources": _suggested_sources_for(q["domain"], q["query"]),
            })
            continue

        batch = payload.get("results") or []
        if not batch:
            gaps.append({
                "domain": q["domain"],
                "query": q["query"],
                "reason": "no-verified-local-entry",
                "suggested_sources": _suggested_sources_for(q["domain"], q["query"]),
            })
            continue

        queries_with_hits += 1
        for raw_entry in batch:
            entry_id = raw_entry.get("id")
            if isinstance(entry_id, str) and entry_id in seen_ids:
                duplicates_avoided += 1
                continue
            if isinstance(entry_id, str):
                seen_ids.add(entry_id)
            results.append(_sanitize_result_record(raw_entry))

    if queries_run == 0:
        status = "no-results"
    elif queries_failed == queries_run:
        status = "error"
    elif queries_with_hits == 0:
        status = "no-results"
    elif queries_failed > 0 or gaps:
        status = "partial"
    else:
        status = "ok"

    context_bytes = utf8_bytes(
        json.dumps(results, ensure_ascii=False, sort_keys=True, allow_nan=False)
    ) if results else 0

    return {
        "status": status,
        "should_retrieve": True,
        "trust": TRUST_LABEL,
        "classification": classification,
        "queries": queries,
        "results": results,
        "gaps": gaps,
        "metrics": {
            "classification_ms": classification["classification_ms"],
            "queries_run": queries_run,
            "entries_retrieved": len(results),
            "context_bytes": context_bytes,
            "duplicates_avoided": duplicates_avoided,
            "skipped_retrieval": False,
        },
    }
