"""配置加载与 API Key 校验单元测试（完全离线）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.config import BASE_DIR, RAGConfig, load_config, validate_api_config


class TestConfig(unittest.TestCase):
    def test_base_dir_points_to_simple_rag(self) -> None:
        self.assertEqual(BASE_DIR, PROJECT_ROOT)
        self.assertTrue((BASE_DIR / ".env.example").exists())

    def test_load_config_reads_overrides_and_defaults(self) -> None:
        fake_env = {
            "API_KEY": "sk-default-key",
            "BASE_URL": "https://example.com/v1",
            "LLM_API_KEY": "sk-llm-only",
            "LLM_MODEL": "demo-llm",
            "EMBEDDING_MODEL": "demo-emb",
            "EMBEDDING_DIMENSIONS": "512",
            "EMBEDDING_BATCH_SIZE": "8",
            "CHUNK_SIZE": "320",
            "CHUNK_OVERLAP": "40",
            "TOP_K": "4",
            "SCORE_THRESHOLD": "0.42",
        }
        with (
            mock.patch("rag.config.load_dotenv"),
            mock.patch.dict("os.environ", fake_env, clear=True),
        ):
            cfg = load_config()

        self.assertEqual(cfg.llm_api_key, "sk-llm-only")
        self.assertEqual(cfg.embedding_api_key, "sk-default-key")
        self.assertEqual(cfg.llm_model, "demo-llm")
        self.assertEqual(cfg.embedding_model, "demo-emb")
        self.assertEqual(cfg.embedding_dimensions, 512)
        self.assertEqual(cfg.embedding_batch_size, 8)
        self.assertEqual(cfg.chunk_size, 320)
        self.assertEqual(cfg.chunk_overlap, 40)
        self.assertEqual(cfg.top_k, 4)
        self.assertAlmostEqual(cfg.score_threshold, 0.42)

    def test_validate_api_config_blocks_placeholders(self) -> None:
        cfg = RAGConfig(
            api_key="sk-your-api-key-here",
            base_url="https://example.com/v1",
            llm_api_key="sk-your-api-key-here",
            llm_base_url="https://example.com/v1",
            llm_model="qwen-plus",
            llm_temperature=0.1,
            embedding_api_key="",
            embedding_base_url="https://example.com/v1",
            embedding_model="text-embedding-v4",
            embedding_dimensions=1024,
            embedding_batch_size=10,
            chunk_size=450,
            chunk_overlap=80,
            top_k=5,
            score_threshold=0.35,
            max_context_chars=6000,
            collection_name="rag_chunks",
            vector_db_path=PROJECT_ROOT / "vectordb",
            data_dir=PROJECT_ROOT / "data",
        )
        with self.assertRaises(ValueError):
            validate_api_config(cfg, require_llm=False, require_embedding=True)
        with self.assertRaises(ValueError):
            validate_api_config(cfg, require_llm=True, require_embedding=False)

    def test_validate_api_config_accepts_real_keys(self) -> None:
        cfg = RAGConfig(
            api_key="sk-real-123",
            base_url="https://example.com/v1",
            llm_api_key="sk-real-123",
            llm_base_url="https://example.com/v1",
            llm_model="qwen-plus",
            llm_temperature=0.1,
            embedding_api_key="sk-real-456",
            embedding_base_url="https://example.com/v1",
            embedding_model="text-embedding-v4",
            embedding_dimensions=1024,
            embedding_batch_size=10,
            chunk_size=450,
            chunk_overlap=80,
            top_k=5,
            score_threshold=0.35,
            max_context_chars=6000,
            collection_name="rag_chunks",
            vector_db_path=PROJECT_ROOT / "vectordb",
            data_dir=PROJECT_ROOT / "data",
        )
        validate_api_config(cfg, require_llm=True, require_embedding=True)


if __name__ == "__main__":
    unittest.main()
