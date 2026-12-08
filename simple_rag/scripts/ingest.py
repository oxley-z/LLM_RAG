"""离线建库命令行入口：扫描单个文件或目录并增量写入本地向量库。

用法示例（在工作区根目录或 simple_rag 目录下均可执行）：
    python simple_rag/scripts/ingest.py 大模型RAG.docx
    python simple_rag/scripts/ingest.py simple_rag/data --force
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
from rag.indexing.loader import SUPPORTED_EXTENSIONS
from rag.storage.vector_store import LocalVectorStore


def collect_files(targets: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in targets:
        p = Path(raw).resolve()
        if not p.exists():
            print(f"[警告] 路径不存在，已跳过：{p}")
            continue
        if p.is_file():
            if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.append(p)
            else:
                print(f"[警告] 暂不支持该格式，已跳过：{p.name}")
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    files.append(child)
    return list(dict.fromkeys(files))


def main() -> int:
    parser = argparse.ArgumentParser(description="离线解析文档并增量写入本地 Qdrant 向量库")
    parser.add_argument(
        "targets",
        nargs="+",
        help="要入库的文件路径或目录路径（支持 .docx / .pdf / .md / .txt）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="忽略 MD5 缓存，强制重新解析并覆盖写入",
    )
    args = parser.parse_args()

    files = collect_files(args.targets)
    if not files:
        print("未找到任何可入库的支持格式文档。")
        return 1

    cfg = load_config()
    print(f"向量库目录：{cfg.vector_db_path}")
    print(f"Embedding 模型：{cfg.embedding_model}（单批 {cfg.embedding_batch_size} 条）")
    print(f"待处理文件数：{len(files)}\n")

    with LocalVectorStore(cfg) as store:
        for idx, file_path in enumerate(files, start=1):
            print(f"[{idx}/{len(files)}] 处理：{file_path.name}")
            res = store.upsert_file(
                file_path,
                force=args.force,
                progress_cb=lambda msg: print(f"    -> {msg}"),
            )
            status = res["status"]
            if status == "skipped":
                print(
                    f"    [跳过] 文件内容未变更（已有 {res['chunk_count']} 个切片，如需重建请加 --force）"
                )
            elif status == "empty":
                print("    [警告] 未提取到有效文本内容（如果是扫描件 PDF，需先做 OCR）")
            else:
                print(
                    f"    [完成] 写入 {res['chunk_count']} 个切片"
                    f"（维度 {res['vector_size']}，耗时 {res['elapsed_sec']}s）"
                )

        docs = store.list_documents()
        total_chunks = sum(d.get("chunk_count", 0) for d in docs)
        print(f"\n当前向量库共有 {len(docs)} 篇文档，合计 {total_chunks} 个切片。")

    return 0


if __name__ == "__main__":
    sys.exit(main())
