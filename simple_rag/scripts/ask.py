"""命令行问答与白盒召回调试入口。

用法示例（在工作区根目录或 simple_rag 目录下均可执行）：
    python simple_rag/scripts/ask.py "RAG的元数据建议包含哪些字段？" --show-prompt
    python simple_rag/scripts/ask.py "今天北京的天气是多少度？"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 确保从任意工作目录运行都能找到 simple_rag/rag 包
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.config import load_config
from rag.retrieval.engine import RAGEngine
from rag.storage.vector_store import LocalVectorStore


def main() -> int:
    parser = argparse.ArgumentParser(description="命令行 RAG 问答与白盒召回调试")
    parser.add_argument("question", help="要提问的内容")
    parser.add_argument("--top-k", type=int, default=None, help="召回片段数 Top-K")
    parser.add_argument(
        "--threshold", type=float, default=None, help="相似度拒答阈值（0~1）"
    )
    parser.add_argument("--source", type=str, default=None, help="按指定文件名过滤")
    parser.add_argument(
        "--show-prompt", action="store_true", help="打印发给大模型的完整 Prompt"
    )
    args = parser.parse_args()

    cfg = load_config()
    with LocalVectorStore(cfg) as store:
        engine = RAGEngine(store, cfg)
        result = engine.ask(
            args.question,
            top_k=args.top_k,
            score_threshold=args.threshold,
            source_filter=args.source,
        )

    print("=" * 60)
    print("【模型回答】")
    print(result.answer)
    print("\n" + "=" * 60)
    route = result.prepared.route_decision
    if route is not None:
        print(f"【前置路由】{route.action} ({route.intent}) — {route.reason}")
    if result.prepared.direct_reply:
        print("【白盒召回明细】前置规则已短路直答，本次未调用 Embedding、向量库与大语言模型。")
    else:
        print(
            f"【白盒召回明细】（粗召回 {len(result.prepared.raw_hits)} 条，"
            f"通过阈值入 Prompt {len(result.prepared.used_hits)} 条）"
        )
        for idx, hit in enumerate(result.prepared.raw_hits, start=1):
            preview = hit.text.replace("\n", " ")[:140]
            print(f"  [{idx}] score={hit.score:.4f} | {hit.format_source()}")
            print(f"      {preview}{'...' if len(hit.text) > 140 else ''}")

    if args.show_prompt and result.prepared.user_prompt:
        print("\n" + "=" * 60)
        print("【最终发送给 LLM 的 User Prompt】")
        print(result.prepared.user_prompt)

    return 0


if __name__ == "__main__":
    sys.exit(main())
