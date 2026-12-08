"""多格式文档解析（.docx / .pdf / .md / .txt）与递归分块单元测试。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.indexing.loader import (
    _split_markdown_table,
    load_and_chunk_file,
    recursive_split_text,
)


class TestLoader(unittest.TestCase):
    def test_docx_preserves_headings_tables_and_repeats_table_headers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docx_path = Path(tmp) / "spec.docx"
            doc = DocxDocument()
            doc.add_heading("总体架构", level=1)
            doc.add_paragraph("RAG 通过检索外部知识增强大模型回答准确性。")
            doc.add_heading("参数对比表", level=2)

            table = doc.add_table(rows=1, cols=2)
            table.rows[0].cells[0].text = "型号"
            table.rows[0].cells[1].text = "说明"
            for i in range(1, 10):
                row = table.add_row()
                row.cells[0].text = f"TR-320{i}"
                row.cells[1].text = f"工作温度 {80 + i}℃ 时的功率降额说明条款与测试记录内容"

            doc.save(str(docx_path))

            chunks = load_and_chunk_file(docx_path, chunk_size=160, chunk_overlap=30)
            self.assertGreaterEqual(len(chunks), 3)

            body_chunks = [c for c in chunks if c.chunk_type == "正文"]
            table_chunks = [c for c in chunks if c.chunk_type == "表格"]
            self.assertEqual(len(body_chunks), 1)
            self.assertEqual(body_chunks[0].section_path, "总体架构")
            self.assertIn("[文档：《spec》 | 章节：总体架构]", body_chunks[0].embedding_text)
            self.assertNotIn("[文档：《spec》", body_chunks[0].text)

            # 超长表格拆块后，每一块都应保留章节面包屑并自动补齐表头
            self.assertGreaterEqual(len(table_chunks), 2)
            for tc in table_chunks:
                self.assertEqual(tc.section_path, "总体架构 > 参数对比表")
                self.assertTrue(tc.text.startswith("| 型号 | 说明 |\n| --- | --- |"))

    def test_pdf_extracts_pages_with_page_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "manual.pdf"
            doc = pymupdf.open()
            p1 = doc.new_page()
            p1.insert_text((72, 72), "Page one introduces RAG architecture and indexing.")
            p2 = doc.new_page()
            p2.insert_text((72, 72), "Page two describes vector retrieval and reranking.")
            doc.save(str(pdf_path))
            doc.close()

            chunks = load_and_chunk_file(pdf_path, chunk_size=300, chunk_overlap=50)
            self.assertEqual(len(chunks), 2)
            self.assertEqual([c.page for c in chunks], [1, 2])
            self.assertIn("第1页", chunks[0].embedding_text)
            self.assertIn("第2页", chunks[1].embedding_text)

    def test_markdown_headings_and_gbk_txt_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "guide.md"
            md_path.write_text(
                "# 数据准备阶段\n## 文本分割\n保持语义完整与适度重叠。\n",
                encoding="utf-8",
            )
            md_chunks = load_and_chunk_file(md_path)
            self.assertEqual(len(md_chunks), 1)
            self.assertEqual(md_chunks[0].section_path, "数据准备阶段 > 文本分割")

            gbk_path = Path(tmp) / "legacy.txt"
            gbk_path.write_bytes("这是 GBK 编码的历史文档内容。".encode("gbk"))
            txt_chunks = load_and_chunk_file(gbk_path)
            self.assertEqual(len(txt_chunks), 1)
            self.assertIn("GBK 编码", txt_chunks[0].text)

    def test_recursive_split_and_hard_window_fallback(self) -> None:
        long_sentences = "。".join(f"第{i}句说明检索增强生成的关键步骤" for i in range(1, 20)) + "。"
        pieces = recursive_split_text(long_sentences, chunk_size=80, chunk_overlap=15)
        self.assertGreater(len(pieces), 2)
        self.assertTrue(all(len(p) <= 80 for p in pieces))

        no_punct = "A" * 230
        hard_pieces = recursive_split_text(no_punct, chunk_size=100, chunk_overlap=20)
        self.assertGreaterEqual(len(hard_pieces), 3)
        self.assertTrue(all(len(p) <= 100 for p in hard_pieces))

    def test_split_markdown_table_small_table_stays_intact(self) -> None:
        small = "| 列A | 列B |\n| --- | --- |\n| 1 | 2 |"
        self.assertEqual(_split_markdown_table(small, chunk_size=200), [small])

    def test_unsupported_extension_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "data.xlsx"
            bad.write_text("dummy", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_and_chunk_file(bad)


if __name__ == "__main__":
    unittest.main()
