"""Unit tests for integration.knowledge_router against real local catalog (read-only)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from integration.contracts import IntegrationError, TRUST_LABEL
from integration.knowledge_router import (
    TASK_CATEGORIES,
    build_queries,
    classify_task,
    route_and_retrieve,
)

KNOWLEDGE_ROOT = Path(__file__).resolve().parents[2] / "skills" / "agentix-knowledge"


def _taxonomy_domains() -> set[str]:
    data = json.loads((KNOWLEDGE_ROOT / "taxonomy.json").read_text(encoding="utf-8"))
    return {d["id"] for d in data["domains"]}


class _DuplicateAdapter:
    """Deterministic fake adapter returning overlapping entry IDs across queries."""

    def __init__(self, *, fail_on: str | None = None) -> None:
        self.calls: list[dict[str, object]] = []
        self.fail_on = fail_on

    def search(
        self,
        query: str,
        *,
        domain: str | None = None,
        versions: tuple[str, ...] = (),
        top_k: int = 3,
        mode: str = "summary",
        budget: int = 4096,
    ) -> dict[str, object]:
        self.calls.append({
            "query": query,
            "domain": domain,
            "versions": versions,
            "top_k": top_k,
            "mode": mode,
            "budget": budget,
        })
        if self.fail_on and domain == self.fail_on:
            raise RuntimeError("boom token=sk-1234567890abcdefghij")
        shared = {
            "id": "shared-entry-1",
            "title": "Shared entry",
            "domain": domain or "deep-learning",
            "verification_status": "verified",
            "summary": "Shared reference summary.",
        }
        unique = {
            "id": f"unique-{domain or 'none'}",
            "title": f"Unique for {domain}",
            "domain": domain or "deep-learning",
            "verification_status": "verified",
            "summary": "Unique reference summary.",
        }
        return {"status": "ok", "results": [shared, unique][:top_k]}


class KnowledgeRouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tax_domains = _taxonomy_domains()

    def test_all_19_task_categories_recognized(self) -> None:
        self.assertEqual(len(TASK_CATEGORIES), 19)
        prompts = {
            "architecture-design": "Design microservices system architecture with Mermaid diagram",
            "feature-implementation": "Implement REST API endpoint using pydantic dataclasses and type hints",
            "debugging": "Debug silent bug and traceback using git bisect",
            "refactoring": "Refactor module to decouple classes and eliminate duplication",
            "testing": "Write pytest unit tests with golden fixtures",
            "data-engineering": "Build idempotent ETL pipeline with Apache Airflow",
            "sql": "Optimize PostgreSQL query with EXPLAIN plan and covering index",
            "machine-learning": "Train gradient boosting classifier with XGBoost and cross-validation",
            "deep-learning": "Train PyTorch CNN with batch normalization and dropout",
            "computer-vision": "Run YOLO object detection evaluation with IoU and mAP",
            "nlp": "Build BERT text classification and named entity recognition pipeline",
            "reinforcement-learning": "Train PPO reinforcement learning policy in Gymnasium MDP",
            "time-series": "Build ARIMA time series forecasting with rolling-origin backtesting",
            "cloud-computing": "Deploy Docker containers on Kubernetes with Terraform IaC",
            "mlops": "Monitor data drift with population stability index and MLflow registry",
            "llm-agents": "Build ReAct AI agent with MCP tool calling and hybrid RAG retrieval",
            "security": "Harden prompt injection defense and OWASP secret redaction",
            "research": "Design ablation study with bootstrap confidence intervals for reproducibility",
            "performance-optimization": "Apply INT8 quantization calibration and CUDA GPU memory profiling",
        }
        self.assertEqual(set(prompts), set(TASK_CATEGORIES))
        for expected_cat, task in prompts.items():
            with self.subTest(category=expected_cat):
                cls = classify_task(task, taxonomy_domains=self.tax_domains)
                self.assertTrue(cls["should_retrieve"])
                self.assertIn(expected_cat, cls["categories"])
                self.assertTrue(set(cls["domains"]).issubset(self.tax_domains))
                self.assertGreaterEqual(cls["classification_ms"], 0.0)

    def test_single_domain_retrieval_real_catalog(self) -> None:
        cases = [
            ("Optimize PostgreSQL SQL query using EXPLAIN plan and B-tree index", "database"),
            ("Build idempotent ETL data pipeline with Apache Airflow DAG", "data-engineering"),
            ("Train PyTorch CNN convolution and pooling network", "deep-learning"),
            ("Add prompt injection defense and abstention controls", "responsible-ai"),
            ("Monitor data drift using population stability index PSI drift", "mlops"),
            ("Time series forecasting with ARIMA and seasonality", "time-series"),
            ("Object detection with YOLO bounding boxes and IoU", "computer-vision"),
            ("NLP text classification with BERT and NER", "nlp"),
            ("Reinforcement learning PPO and MDP Bellman equations", "reinforcement-learning"),
            ("Kubernetes containers Docker best practices and serverless", "cloud-computing"),
            ("Research experimental design ablation studies and benchmarks", "research"),
            ("CUDA GPU memory profiling and mixed precision", "high-performance-computing"),
            ("Quantization calibration INT8 PTQ and QAT", "model-optimization"),
        ]
        for task, expected_domain in cases:
            with self.subTest(domain=expected_domain):
                res = route_and_retrieve(task, knowledge_root=KNOWLEDGE_ROOT, top_k=3)
                self.assertEqual(res["status"], "ok", msg=f"{task} -> {res['gaps']}")
                self.assertTrue(res["should_retrieve"])
                self.assertGreater(res["metrics"]["entries_retrieved"], 0)
                self.assertIn(expected_domain, [q["domain"] for q in res["queries"]])
                for entry in res["results"]:
                    self.assertEqual(entry["trust"], TRUST_LABEL)
                # Strict JSON check (no NaN/Infinity).
                json.dumps(res, allow_nan=False, sort_keys=True)

    def test_multi_domain_task_routes_and_retrieves_multiple_domains(self) -> None:
        task = "Deploy PyTorch CNN model with FastAPI and monitor drift"
        res = route_and_retrieve(task, knowledge_root=KNOWLEDGE_ROOT, max_queries=3, top_k=2)
        self.assertIn(res["status"], {"ok", "partial"})
        self.assertIn("deep-learning", res["classification"]["domains"])
        self.assertIn("mlops", res["classification"]["domains"])
        retrieved_domains = {r["domain"] for r in res["results"]}
        self.assertIn("deep-learning", retrieved_domains)
        self.assertIn("mlops", retrieved_domains)
        # Ensure deduplication by entry id.
        ids = [r["id"] for r in res["results"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_ambiguous_terminology_does_not_overtrigger(self) -> None:
        for bare in ("model", "cloud", "test", "agent", "check the model", "update cloud"):
            with self.subTest(task=bare):
                cls = classify_task(bare, taxonomy_domains=self.tax_domains)
                self.assertEqual(cls["categories"], [])
                self.assertEqual(cls["domains"], [])
                self.assertFalse(cls["should_retrieve"])
                self.assertEqual(cls["skip_reason"], "ambiguous-or-insufficient-signal")

    def test_unsupported_topics_return_no_results_with_honest_gap(self) -> None:
        for task, expected_hint in (
            ("Configure GraphQL schema federation", "graphql"),
            ("Solidity smart contract gas optimization", "solidity"),
        ):
            with self.subTest(task=task):
                res = route_and_retrieve(task, knowledge_root=KNOWLEDGE_ROOT)
                self.assertEqual(res["status"], "no-results")
                self.assertTrue(res["should_retrieve"])
                self.assertEqual(res["results"], [])
                self.assertTrue(res["gaps"])
                joined_sources = " ".join(
                    s.lower() for gap in res["gaps"] for s in gap["suggested_sources"]
                )
                self.assertIn(expected_hint, joined_sources)

    def test_vietnamese_queries_route_and_retrieve(self) -> None:
        cases = [
            ("Tối ưu hóa truy vấn SQL với index", "database"),
            ("Xử lý văn bản tiếng Việt tokenization", "nlp"),
            ("Huấn luyện CNN với PyTorch", "deep-learning"),
            ("Phân loại văn bản tiếng Việt", "nlp"),
            ("Bảo mật prompt injection", "responsible-ai"),
            ("Phân tích chuỗi thời gian ARIMA", "time-series"),
        ]
        for task, expected_domain in cases:
            with self.subTest(task=task):
                res = route_and_retrieve(task, knowledge_root=KNOWLEDGE_ROOT, top_k=2)
                self.assertEqual(res["status"], "ok", msg=f"{task} -> {res}")
                self.assertIn(expected_domain, res["classification"]["domains"])
                self.assertGreater(res["metrics"]["entries_retrieved"], 0)

    def test_trivial_tasks_skip_retrieval(self) -> None:
        trivial = (
            "fix typo in README",
            "rename variable foo to bar",
            "update copyright year",
            "format whitespace",
            "sort imports in app.py",
            "sửa lỗi chính tả trong README.md",
        )
        for task in trivial:
            with self.subTest(task=task):
                res = route_and_retrieve(task, knowledge_root=KNOWLEDGE_ROOT)
                self.assertEqual(res["status"], "ok")
                self.assertFalse(res["should_retrieve"])
                self.assertEqual(res["classification"]["skip_reason"], "non-technical-or-trivial-task")
                self.assertEqual(res["queries"], [])
                self.assertEqual(res["results"], [])
                self.assertTrue(res["metrics"]["skipped_retrieval"])
                self.assertEqual(res["metrics"]["queries_run"], 0)
                self.assertEqual(res["metrics"]["context_bytes"], 0)

    def test_explicit_domain_override_takes_precedence(self) -> None:
        cls = classify_task(
            "Optimize SQL query index",
            domain_overrides=("time-series", "nonexistent-domain"),
            taxonomy_domains=self.tax_domains,
        )
        self.assertTrue(cls["should_retrieve"])
        self.assertEqual(cls["domains"][0], "time-series")
        self.assertIn("database", cls["domains"])
        self.assertEqual(cls["evidence"]["rejected_domain_overrides"], ["nonexistent-domain"])

        # Domain override forces retrieval even on a trivial-looking task.
        trivial_override = classify_task(
            "fix typo in README",
            domain_overrides=("database",),
            taxonomy_domains=self.tax_domains,
        )
        self.assertTrue(trivial_override["should_retrieve"])
        self.assertEqual(trivial_override["domains"], ["database"])

    def test_file_extensions_and_symbols_provide_signals(self) -> None:
        cls_sql = classify_task("Review changes", files=["migrations/001_init.sql"])
        self.assertIn("sql", cls_sql["categories"])
        self.assertIn("database", cls_sql["domains"])

        cls_mmd = classify_task("Update diagram", files=["docs/flow.mmd"])
        self.assertIn("architecture-design", cls_mmd["categories"])

        cls_sym = classify_task("Review function", symbols=["calculatePsiDrift", "trainCnnEpoch"])
        self.assertIn("mlops", cls_sym["categories"])
        self.assertIn("deep-learning", cls_sym["categories"])

    def test_version_hint_extraction_and_filtering(self) -> None:
        task = "Train PyTorch CNN pytorch=2.9.1+cu128 with FastAPI fastapi=0.165.0 model serving"
        cls = classify_task(task, taxonomy_domains=self.tax_domains)
        self.assertIn("pytorch=2.9.1+cu128", cls["version_hints"])
        self.assertIn("fastapi=0.165.0", cls["version_hints"])

        queries = build_queries(cls, task, max_queries=3)
        by_domain = {q["domain"]: q for q in queries}
        self.assertIn("pytorch=2.9.1+cu128", by_domain["deep-learning"]["versions"])
        self.assertNotIn("fastapi=0.165.0", by_domain["deep-learning"]["versions"])
        self.assertIn("fastapi=0.165.0", by_domain["mlops"]["versions"])
        self.assertNotIn("pytorch=2.9.1+cu128", by_domain["mlops"]["versions"])

        # End-to-end exact version filter against real catalog.
        res = route_and_retrieve(
            "Train PyTorch CNN pytorch=2.9.1+cu128",
            knowledge_root=KNOWLEDGE_ROOT,
        )
        self.assertEqual(res["status"], "ok")
        self.assertGreater(res["metrics"]["entries_retrieved"], 0)
        for entry in res["results"]:
            self.assertIn("2.9.1+cu128", entry["technology_versions"].get("pytorch", []))

    def test_deduplication_across_multi_domain_queries(self) -> None:
        adapter = _DuplicateAdapter()
        res = route_and_retrieve(
            "Deploy PyTorch CNN model with FastAPI and monitor drift",
            adapter=adapter,
            knowledge_root=KNOWLEDGE_ROOT,
            max_queries=3,
            top_k=3,
        )
        self.assertEqual(res["status"], "ok")
        self.assertGreaterEqual(res["metrics"]["queries_run"], 2)
        self.assertGreaterEqual(res["metrics"]["duplicates_avoided"], 1)
        ids = [r["id"] for r in res["results"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_unavailable_root_and_adapter_error_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does-not-exist"
            res = route_and_retrieve("Optimize SQL index", knowledge_root=missing)
            self.assertEqual(res["status"], "unavailable")
            self.assertEqual(res["results"], [])
            self.assertTrue(res["gaps"])

        failing = _DuplicateAdapter(fail_on="mlops")
        res_partial = route_and_retrieve(
            "Deploy PyTorch CNN model with FastAPI and monitor drift",
            adapter=failing,
            knowledge_root=KNOWLEDGE_ROOT,
        )
        self.assertEqual(res_partial["status"], "partial")
        gap_reasons = " ".join(g["reason"] for g in res_partial["gaps"])
        self.assertNotIn("sk-1234567890abcdefghij", gap_reasons)
        self.assertIn("[REDACTED_API_KEY]", gap_reasons)

    def test_long_code_block_never_sent_as_query(self) -> None:
        task = "Optimize SQL query with index\n```sql\n" + ("SELECT * FROM huge_table;\n" * 100) + "```"
        cls = classify_task(task, taxonomy_domains=self.tax_domains)
        queries = build_queries(cls, task)
        self.assertTrue(queries)
        for q in queries:
            self.assertLessEqual(len(q["query"]), 160)
            self.assertNotIn("```", q["query"])
            self.assertNotIn("huge_table", q["query"])

    def test_invalid_parameters_raise_integration_error(self) -> None:
        cls = classify_task("Optimize SQL index")
        with self.assertRaises(IntegrationError):
            build_queries(cls, "Optimize SQL index", max_queries=0)
        with self.assertRaises(IntegrationError):
            route_and_retrieve("Optimize SQL index", top_k=0)
        with self.assertRaises(IntegrationError):
            route_and_retrieve("Optimize SQL index", budget_per_query=100)


if __name__ == "__main__":
    unittest.main()
