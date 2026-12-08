"""零副作用前置规则路由单元测试（拦截覆盖 + 零误杀边界）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.retrieval.router import route_query


class TestRuleRouter(unittest.TestCase):
    def test_intercepts_greetings_thanks_farewell_identity_and_noise(self) -> None:
        cases = [
            ("你好", "greeting"),
            ("你好！！", "greeting"),
            ("  Hello!  ", "greeting"),
            ("在吗？", "greeting"),
            ("早上好", "greeting"),
            ("test", "greeting"),
            ("谢谢", "thanks"),
            ("非常感谢！", "thanks"),
            ("OK", "thanks"),
            ("收到。", "thanks"),
            ("再见", "farewell"),
            ("bye", "farewell"),
            ("886", "farewell"),
            ("你是谁？", "identity"),
            ("你能做什么", "identity"),
            ("help", "identity"),
            ("", "invalid_input"),
            ("   ", "invalid_input"),
            ("???", "invalid_input"),
            ("。。。", "invalid_input"),
            ("12345", "invalid_input"),
            ("a", "invalid_input"),
        ]
        for query, expected_intent in cases:
            with self.subTest(query=query):
                decision = route_query(query)
                self.assertEqual(decision.action, "direct_reply")
                self.assertEqual(decision.intent, expected_intent)
                self.assertTrue(decision.reply.strip())

    def test_zero_false_positives_for_real_queries(self) -> None:
        real_queries = [
            "你好，请问 RAG 的元数据有哪些字段？",
            "谢谢，顺便问下 Qdrant 怎么按文件名过滤？",
            "再见这个词在文档里出现过吗",
            "RAG",
            "CRAG",
            "TR-3200",
            "重排",
            "分块",
            "今天北京的天气是多少度？",
            "测试集怎么构建？",
        ]
        for query in real_queries:
            with self.subTest(query=query):
                decision = route_query(query)
                self.assertEqual(decision.action, "rag")
                self.assertEqual(decision.intent, "knowledge_query")
                self.assertEqual(decision.reply, "")


if __name__ == "__main__":
    unittest.main()
