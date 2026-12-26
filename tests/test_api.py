"""FastAPI endpoint tests (executed in CI and whenever fastapi is installed)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(HAS_FASTAPI, "fastapi not installed in this environment")
class APITests(unittest.TestCase):
    def setUp(self) -> None:
        from fastapi.testclient import TestClient

        from agentic_rag.api import create_app
        from agentic_rag.config import Settings

        self.tmp = tempfile.TemporaryDirectory()
        settings = Settings(
            corpus_dir=PROJECT_ROOT / "data" / "corpus",
            eval_dataset_path=PROJECT_ROOT / "data" / "eval_dataset.json",
            trace_db_path=Path(self.tmp.name) / "api_traces.db",
        )
        self.client_ctx = TestClient(create_app(settings))
        self.client = self.client_ctx.__enter__()

    def tearDown(self) -> None:
        self.client_ctx.__exit__(None, None, None)
        self.tmp.cleanup()

    def test_health_and_query_and_eval_endpoints(self) -> None:
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertGreater(health.json()["indexed_chunks"], 0)

        query = self.client.post(
            "/v1/query",
            json={"query": "How does Reciprocal Rank Fusion combine lists?", "top_k": 3},
        )
        self.assertEqual(query.status_code, 200)
        self.assertFalse(query.json()["abstained"])

        stream = self.client.post(
            "/v1/query/stream",
            json={"query": "What is MRR?", "top_k": 2},
        )
        self.assertEqual(stream.status_code, 200)
        self.assertIn("event: done", stream.text)

        traces = self.client.get("/v1/traces")
        self.assertEqual(traces.status_code, 200)
        self.assertGreaterEqual(len(traces.json()["traces"]), 2)

        eval_resp = self.client.post("/v1/eval/run?top_k=3")
        self.assertEqual(eval_resp.status_code, 200)
        self.assertEqual(len(eval_resp.json()["benchmarks"]), 3)


if __name__ == "__main__":
    unittest.main()
