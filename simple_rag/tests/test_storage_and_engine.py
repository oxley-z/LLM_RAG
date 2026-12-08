"""LocalVectorStore（本地 Qdrant）与 RAGEngine 端到端离线集成测试。"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.config import load_config
from rag.retrieval.engine import RAGEngine, SYSTEM_PROMPT, assemble_context
from rag.storage.vector_store import LocalVectorStore, RetrievalHit


def _mock_embed(texts: list[str]) -> list[list[float]]:
    """确定性关键词投影向量（4 维单位向量），完全离线模拟语义相似度。"""
    vectors: list[list[float]] = []
    for t in texts:
        v = [
            1.0 if ("元数据" in t or "metadata" in t.lower()) else 0.05,
            1.0 if ("重排" in t or "rerank" in t.lower()) else 0.05,
            1.0 if ("降额" in t or "TR-3200" in t) else 0.05,
            0.1,
        ]
        norm = math.sqrt(sum(x * x for x in v))
        vectors.append([x / norm for x in v])
    return vectors


class TestStorageAndEngine(unittest.TestCase):
    def _make_cfg(self, tmp_dir: Path, **overrides):
        base = load_config()
        params = {
            "vector_db_path": tmp_dir / "vectordb",
            "data_dir": tmp_dir / "data",
            "embedding_model": "mock-embed-v1",
            "llm_model": "mock-llm",
            "score_threshold": 0.65,
        }
        params.update(overrides)
        return replace(base, **params)

    def test_vector_store_upsert_md5_skip_overwrite_and_source_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = self._make_cfg(tmp_dir)

            doc_a = tmp_dir / "doc_a.md"
            doc_a.write_text("# 元数据\nRAG 的元数据建议包含 doc_id 与权限字段。\n", encoding="utf-8")
            doc_b = tmp_dir / "doc_b.md"
            doc_b.write_text("# 功率降额\nTR-3200 在 95℃ 时需要按规范进行功率降额。\n", encoding="utf-8")

            with LocalVectorStore(cfg, embed_fn=_mock_embed) as store:
                r1 = store.upsert_file(doc_a)
                self.assertEqual(r1["status"], "indexed")
                self.assertEqual(r1["vector_size"], 4)

                # 文件未变更，MD5 增量跳过
                r2 = store.upsert_file(doc_a)
                self.assertEqual(r2["status"], "skipped")

                # 修改内容后重入库，旧切片应先被清除再写入新切片
                doc_a.write_text("# 元数据\n更新版：RAG 元数据还应包含 version 与 acl。\n", encoding="utf-8")
                r3 = store.upsert_file(doc_a)
                self.assertEqual(r3["status"], "indexed")

                store.upsert_file(doc_b)
                self.assertEqual(len(store.list_documents()), 2)

                # 前置元数据过滤只返回目标文档
                hits_a = store.search("元数据有哪些字段？", top_k=5, source_filter="doc_a.md")
                self.assertEqual(len(hits_a), 1)
                self.assertEqual(hits_a[0].metadata["source"], "doc_a.md")
                self.assertIn("更新版", hits_a[0].text)

                hits_b = store.search("TR-3200 降额", top_k=5, source_filter="doc_b.md")
                self.assertEqual(len(hits_b), 1)
                self.assertIn("TR-3200", hits_b[0].text)

    def test_embedding_model_mismatch_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = self._make_cfg(tmp_dir, embedding_model="model-a")
            doc = tmp_dir / "a.md"
            doc.write_text("# 标题\n内容片段\n", encoding="utf-8")

            with LocalVectorStore(cfg, embed_fn=_mock_embed) as store:
                store.upsert_file(doc)
                # 模拟生产写入记录了 model-a，随后配置被误改为 model-b
                manifest = store._load_manifest()
                manifest["embedding_model"] = "model-a"
                store._save_manifest(manifest)

            cfg_mismatch = self._make_cfg(tmp_dir, embedding_model="model-b")
            with LocalVectorStore(cfg_mismatch) as store2:
                with self.assertRaises(RuntimeError):
                    store2.search("查询")
                with self.assertRaises(RuntimeError):
                    store2.upsert_file(doc)

    def test_engine_rule_short_circuit_refusal_and_mocked_llm_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = self._make_cfg(tmp_dir, score_threshold=0.75)
            doc = tmp_dir / "rag.md"
            doc.write_text("# 元数据\nRAG 的元数据包含 doc_id、title、acl 等字段。\n", encoding="utf-8")

            with LocalVectorStore(cfg, embed_fn=_mock_embed) as store:
                store.upsert_file(doc)
                engine = RAGEngine(store, cfg)

                # 1. 寒暄命中规则路由：绝对不调 store.search()，不调 LLM
                with mock.patch.object(store, "search", wraps=store.search) as spy_search:
                    res_hi = engine.ask("你好！")
                    self.assertEqual(spy_search.call_count, 0)
                    self.assertFalse(res_hi.prepared.refused)
                    self.assertEqual(res_hi.answer, res_hi.prepared.direct_reply)
                    self.assertEqual(res_hi.prepared.route_decision.intent, "greeting")

                    prep_thx = engine.prepare("谢谢啦~")
                    self.assertEqual("".join(engine.stream_answer(prep_thx)), prep_thx.direct_reply)
                    self.assertEqual(spy_search.call_count, 0)

                # 2. 低分问题触发硬拒答：不调 LLM
                res_low = engine.ask("今天天气怎么样？")
                self.assertTrue(res_low.prepared.refused)
                self.assertIn("资料未说明", res_low.answer)

                # 3. 高分命中 + _build_messages 历史裁剪 + 同步/流式 Mock LLM
                prep_ok = engine.prepare("你好，请问 RAG 的元数据有哪些字段？")
                self.assertFalse(prep_ok.refused)
                self.assertIn("[1] 来源：《rag》 - 元数据", prep_ok.user_prompt)

                long_history = [
                    {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg-{i}"}
                    for i in range(8)
                ]
                msgs = engine._build_messages(prep_ok, chat_history=long_history)
                self.assertEqual(msgs[0]["role"], "system")
                self.assertEqual(msgs[0]["content"], SYSTEM_PROMPT)
                # system(1) + 最近4条历史 + 当前user(1) = 6
                self.assertEqual(len(msgs), 6)
                self.assertEqual(msgs[1]["content"], "msg-4")

                fake_sync_resp = SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="包含 doc_id 等字段 [1]。"))]
                )
                fake_stream_chunks = [
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="包含 "))]),
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="doc_id [1]。"))]),
                    SimpleNamespace(choices=[]),  # 模拟部分兼容平台末尾空 choices 的 usage 包
                ]
                fake_client = mock.MagicMock()
                fake_client.chat.completions.create.side_effect = [
                    fake_sync_resp,
                    iter(fake_stream_chunks),
                ]

                with mock.patch.object(engine, "_get_llm_client", return_value=fake_client):
                    sync_res = engine.ask("RAG 元数据包含什么？")
                    self.assertEqual(sync_res.answer, "包含 doc_id 等字段 [1]。")
                    streamed = "".join(engine.stream_answer(prep_ok))
                    self.assertEqual(streamed, "包含 doc_id [1]。")

    def test_assemble_context_dedup_and_char_budget(self) -> None:
        h1 = RetrievalHit(score=0.9, text="重复内容片段", metadata={"title": "A", "chunk_type": "正文"})
        h2 = RetrievalHit(score=0.85, text="重复内容片段", metadata={"title": "A", "chunk_type": "正文"})
        h3 = RetrievalHit(score=0.8, text="X" * 300, metadata={"title": "B", "chunk_type": "正文"})
        ctx, used = assemble_context([h1, h2, h3], max_chars=120)
        self.assertEqual(len(used), 1)
        self.assertIn("[1] 来源：《A》", ctx)


if __name__ == "__main__":
    unittest.main()
