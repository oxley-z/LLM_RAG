"""多格式文档解析（.docx / .pdf / .md / .txt）与递归分块模块。"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

SUPPORTED_EXTENSIONS = {".docx", ".pdf", ".md", ".txt"}


@dataclass
class DocumentChunk:
    """单个知识切片，包含原文、用于向量化的增强文本与完整元数据。"""

    chunk_id: str
    doc_id: str
    title: str
    source: str
    section_path: str
    page: int | None
    chunk_type: str  # "正文" 或 "表格"
    chunk_index: int
    text: str
    embedding_text: str
    file_hash: str

    def to_payload(self) -> dict:
        """转为写入向量数据库 Qdrant 的 payload 字典。"""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "source": self.source,
            "section_path": self.section_path,
            "page": self.page,
            "chunk_type": self.chunk_type,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "file_hash": self.file_hash,
        }


@dataclass
class _RawBlock:
    text: str
    section_path: str
    page: int | None
    chunk_type: str = "正文"


def compute_file_hash(file_path: Path) -> str:
    """计算文件 MD5，用于增量入库判重。"""
    hasher = hashlib.md5()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def make_doc_id(source_name: str) -> str:
    """基于文件名生成稳定 doc_id，确保同名文件更新时可覆盖旧切片。"""
    return hashlib.md5(source_name.encode("utf-8")).hexdigest()[:16]


def _extract_heading_level(style_name: str) -> int | None:
    """识别中英文 Word 标题样式（Heading 1 / heading 1 / 标题 1）。"""
    if not style_name:
        return None
    m = re.match(r"^(?:heading|标题)\s*(\d+)$", style_name.strip(), flags=re.IGNORECASE)
    return int(m.group(1)) if m else None


def _table_to_markdown(table: Table) -> str:
    """将 Word 表格转为干净的 Markdown 表格，保留行列结构。"""
    rows: list[list[str]] = []
    for row in table.rows:
        cells = []
        for cell in row.cells:
            cell_text = " ".join(
                p.text.strip() for p in cell.paragraphs if p.text.strip()
            )
            cell_text = cell_text.replace("|", "\\|").replace("\n", " ")
            cells.append(cell_text)
        if any(cells):
            rows.append(cells)

    if not rows:
        return ""

    col_count = max(len(r) for r in rows)
    normalized = [r + [""] * (col_count - len(r)) for r in rows]
    header = normalized[0]
    sep = ["---"] * col_count
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _split_markdown_table(table_md: str, chunk_size: int) -> list[str]:
    """若表格超过 chunk_size，按行切分并在每块自动补全表头。"""
    if len(table_md) <= chunk_size:
        return [table_md]

    lines = table_md.splitlines()
    if len(lines) <= 2:
        return [table_md]

    header_lines = lines[:2]
    header_block = "\n".join(header_lines)
    chunks: list[str] = []
    current_lines = list(header_lines)
    current_len = len(header_block)

    for row_line in lines[2:]:
        if len(current_lines) > 2 and current_len + len(row_line) + 1 > chunk_size:
            chunks.append("\n".join(current_lines))
            current_lines = list(header_lines) + [row_line]
            current_len = len(header_block) + len(row_line) + 1
        else:
            current_lines.append(row_line)
            current_len += len(row_line) + 1

    if len(current_lines) > 2:
        chunks.append("\n".join(current_lines))
    return chunks or [table_md]


def _load_docx_blocks(file_path: Path) -> list[_RawBlock]:
    """按文档原始顺序解析 Word 段落与表格，同时维护章节面包屑。"""
    doc = DocxDocument(str(file_path))
    heading_stack: list[tuple[int, str]] = []
    blocks: list[_RawBlock] = []
    para_buffer: list[str] = []

    def current_section() -> str:
        return " > ".join(title for _, title in heading_stack) if heading_stack else "正文"

    def flush_paragraphs() -> None:
        if para_buffer:
            blocks.append(
                _RawBlock(
                    text="\n".join(para_buffer).strip(),
                    section_path=current_section(),
                    page=None,
                    chunk_type="正文",
                )
            )
            para_buffer.clear()

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style_name = para.style.name if para.style is not None else ""
            level = _extract_heading_level(style_name)
            if level is not None:
                flush_paragraphs()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, text))
            else:
                para_buffer.append(text)
        elif isinstance(child, CT_Tbl):
            flush_paragraphs()
            table_md = _table_to_markdown(Table(child, doc))
            if table_md:
                blocks.append(
                    _RawBlock(
                        text=table_md,
                        section_path=current_section(),
                        page=None,
                        chunk_type="表格",
                    )
                )

    flush_paragraphs()
    return blocks


def _load_pdf_blocks(file_path: Path) -> list[_RawBlock]:
    """逐页提取文本型 PDF，保留页码元数据。"""
    blocks: list[_RawBlock] = []
    with pymupdf.open(str(file_path)) as doc:
        for idx, page in enumerate(doc):
            raw_text = page.get_text("text") or ""
            cleaned = re.sub(r"\n{3,}", "\n\n", raw_text).strip()
            if cleaned:
                blocks.append(
                    _RawBlock(
                        text=cleaned,
                        section_path=f"第 {idx + 1} 页",
                        page=idx + 1,
                        chunk_type="正文",
                    )
                )
    return blocks


def _load_text_blocks(file_path: Path) -> list[_RawBlock]:
    """解析 Markdown 或纯文本，按 # 标题记录章节路径。"""
    try:
        content = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        content = file_path.read_text(encoding="gbk", errors="ignore")

    heading_stack: list[tuple[int, str]] = []
    blocks: list[_RawBlock] = []
    para_buffer: list[str] = []

    def current_section() -> str:
        return " > ".join(title for _, title in heading_stack) if heading_stack else "正文"

    def flush() -> None:
        if para_buffer:
            joined = "\n".join(para_buffer).strip()
            if joined:
                blocks.append(
                    _RawBlock(
                        text=joined,
                        section_path=current_section(),
                        page=None,
                        chunk_type="正文",
                    )
                )
            para_buffer.clear()

    for line in content.splitlines():
        m = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
        if m:
            flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
        else:
            para_buffer.append(line)

    flush()
    return blocks


def _split_long_piece(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """对超出 chunk_size 的单个长段落按句子或字符窗口兜底切分。"""
    if len(text) <= chunk_size:
        return [text]

    sentences = [s.strip() for s in re.split(r"(?<=[。！？；.!?;])\s*", text) if s.strip()]
    if len(sentences) > 1:
        pieces: list[str] = []
        buf = ""
        for sent in sentences:
            if len(sent) > chunk_size:
                if buf:
                    pieces.append(buf.strip())
                    buf = ""
                pieces.extend(_hard_window_split(sent, chunk_size, chunk_overlap))
            elif len(buf) + len(sent) <= chunk_size:
                buf += sent
            else:
                if buf:
                    pieces.append(buf.strip())
                tail = buf[-chunk_overlap:] if chunk_overlap > 0 else ""
                buf = (tail + sent) if len(tail) + len(sent) <= chunk_size else sent
        if buf.strip():
            pieces.append(buf.strip())
        return pieces

    return _hard_window_split(text, chunk_size, chunk_overlap)


def _hard_window_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """最后一层兜底：按固定滑动窗口切分无标点超长字符串。"""
    step = max(1, chunk_size - min(chunk_overlap, chunk_size // 2))
    return [
        text[i : i + chunk_size].strip()
        for i in range(0, len(text), step)
        if text[i : i + chunk_size].strip()
    ]


def recursive_split_text(
    text: str, chunk_size: int = 450, chunk_overlap: int = 80
) -> list[str]:
    """按段落 -> 句子 -> 固定窗口逐级切分，并在块间保留 overlap 重叠。"""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    chunks: list[str] = []
    buf = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if buf.strip():
                chunks.append(buf.strip())
                buf = ""
            chunks.extend(_split_long_piece(para, chunk_size, chunk_overlap))
            continue

        candidate = f"{buf}\n{para}" if buf else para
        if len(candidate) <= chunk_size:
            buf = candidate
        else:
            if buf.strip():
                chunks.append(buf.strip())
            tail = buf[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
            if tail and len(tail) + len(para) + 1 <= chunk_size:
                buf = f"{tail}\n{para}"
            else:
                buf = para

    if buf.strip():
        chunks.append(buf.strip())
    return chunks


def load_and_chunk_file(
    file_path: str | Path,
    *,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
) -> list[DocumentChunk]:
    """解析单个文档并切分为带元数据的 DocumentChunk 列表。"""
    path = Path(file_path).resolve()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"文件不存在：{path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"暂不支持的文件格式：{ext}（当前支持：{', '.join(sorted(SUPPORTED_EXTENSIONS))}）"
        )

    if ext == ".docx":
        raw_blocks = _load_docx_blocks(path)
    elif ext == ".pdf":
        raw_blocks = _load_pdf_blocks(path)
    else:
        raw_blocks = _load_text_blocks(path)

    file_hash = compute_file_hash(path)
    source_name = path.name
    title = path.stem
    doc_id = make_doc_id(source_name)

    chunks: list[DocumentChunk] = []
    chunk_idx = 0

    for block in raw_blocks:
        if block.chunk_type == "表格":
            pieces = _split_markdown_table(block.text, chunk_size)
        else:
            pieces = recursive_split_text(
                block.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )

        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue

            prefix_parts = [f"文档：《{title}》"]
            if block.section_path:
                prefix_parts.append(f"章节：{block.section_path}")
            if block.page is not None:
                prefix_parts.append(f"第{block.page}页")
            embedding_text = f"[{' | '.join(prefix_parts)}]\n{piece}"

            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}-{chunk_idx:04d}",
                    doc_id=doc_id,
                    title=title,
                    source=source_name,
                    section_path=block.section_path,
                    page=block.page,
                    chunk_type=block.chunk_type,
                    chunk_index=chunk_idx,
                    text=piece,
                    embedding_text=embedding_text,
                    file_hash=file_hash,
                )
            )
            chunk_idx += 1

    return chunks
