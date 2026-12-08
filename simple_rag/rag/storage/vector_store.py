"""本地持久化向量数据库（Qdrant）与增量入库管理模块。"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

from rag.config import RAGConfig, load_config, validate_api_config
from rag.indexing.loader import (
    DocumentChunk,
    compute_file_hash,
    load_and_chunk_file,
    make_doc_id,
)

EmbedFn = Callable[[list[str]], list[list[float]]]


@dataclass
class RetrievalHit:
    """单条向量库召回结果（自然语言片段 + 元数据 + 相似度分数）。"""

    score: float
    text: str
    metadata: dict

    def format_source(self) -> str:
        title = self.metadata.get("title") or self.metadata.get("source") or "未知文档"
        section = self.metadata.get("section_path") or ""
        page = self.metadata.get("page")
        parts = [f"《{title}》"]
        if section:
            parts.append(section)
        if page is not None:
            parts.append(f"第 {page} 页")
        return " - ".join(parts)


class LocalVectorStore:
    """封装 Qdrant 本地文件模式：自动建集合、分批向量化、MD5 增量更新、元数据过滤检索。"""

    def __init__(
        self,
        cfg: RAGConfig | None = None,
        *,
        embed_fn: EmbedFn | None = None,
    ) -> None:
        self.cfg = cfg or load_config()
        self.db_path = self.cfg.vector_db_path
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.db_path / "manifest.json"
        self.collection_name = self.cfg.collection_name
        self._custom_embed_fn = embed_fn
        self._openai_client: OpenAI | None = None
        self.client = QdrantClient(path=str(self.db_path))

    def close(self) -> None:
        """释放本地 Qdrant 文件锁。"""
        if self.client is not None:
            self.client.close()

    def __enter__(self) -> "LocalVectorStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # ---------- 清单（Manifest）读写，用于 MD5 增量判重 ----------

    def _load_manifest(self) -> dict:
        if not self.manifest_path.exists():
            return {"embedding_model": None, "vector_size": None, "documents": {}}
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {"embedding_model": None, "vector_size": None, "documents": {}}

    def _save_manifest(self, manifest: dict) -> None:
        self.manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def list_documents(self) -> list[dict]:
        """返回已入库文档清单，供命令行和 Web 界面展示。"""
        manifest = self._load_manifest()
        docs = list(manifest.get("documents", {}).values())
        docs.sort(key=lambda d: d.get("updated_at", ""), reverse=True)
        return docs

    def get_embedding_meta(self) -> dict:
        """返回当前向量库记录的 Embedding 模型与维度信息。"""
        manifest = self._load_manifest()
        return {
            "embedding_model": manifest.get("embedding_model"),
            "vector_size": manifest.get("vector_size"),
        }

    # ---------- Embedding 调用（支持分批与 429 简单重试） ----------

    def _get_openai_client(self) -> OpenAI:
        if self._openai_client is None:
            validate_api_config(self.cfg, require_llm=False, require_embedding=True)
            self._openai_client = OpenAI(
                api_key=self.cfg.embedding_api_key,
                base_url=self.cfg.embedding_base_url,
            )
        return self._openai_client

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """按批次将文本列表转换为高维向量。"""
        if not texts:
            return []
        if self._custom_embed_fn is not None:
            return self._custom_embed_fn(texts)

        client = self._get_openai_client()
        batch_size = self.cfg.embedding_batch_size
        all_vectors: list[list[float]] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            kwargs: dict = {
                "model": self.cfg.embedding_model,
                "input": batch,
            }
            if self.cfg.embedding_dimensions is not None:
                kwargs["dimensions"] = self.cfg.embedding_dimensions

            for attempt in range(3):
                try:
                    resp = client.embeddings.create(**kwargs)
                    ordered = sorted(resp.data, key=lambda item: item.index)
                    all_vectors.extend(item.embedding for item in ordered)
                    break
                except Exception as exc:  # noqa: BLE001
                    msg = str(exc).lower()
                    if ("429" in msg or "rate" in msg or "limit" in msg) and attempt < 2:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    raise

        return all_vectors

    # ---------- 集合初始化、删除与增量入库 ----------

    def _ensure_collection(self, vector_size: int) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

    def delete_document(self, doc_id: str) -> None:
        """按 doc_id 删除某文档对应的全部旧切片。"""
        if self.client.collection_exists(self.collection_name):
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[
                            FieldCondition(
                                key="doc_id", match=MatchValue(value=doc_id)
                            )
                        ]
                    )
                ),
            )
        manifest = self._load_manifest()
        if doc_id in manifest.get("documents", {}):
            del manifest["documents"][doc_id]
            self._save_manifest(manifest)

    def upsert_file(
        self,
        file_path: str | Path,
        *,
        force: bool = False,
        progress_cb: Callable[[str], None] | None = None,
    ) -> dict:
        """解析单个文件并增量写入向量库。"""
        t0 = time.perf_counter()
        path = Path(file_path).resolve()
        source_name = path.name
        doc_id = make_doc_id(source_name)
        file_hash = compute_file_hash(path)

        manifest = self._load_manifest()
        indexed_model = manifest.get("embedding_model")
        if (
            self._custom_embed_fn is None
            and indexed_model
            and indexed_model != self.cfg.embedding_model
            and not force
        ):
            raise RuntimeError(
                f"向量库已使用模型 '{indexed_model}' 构建，当前配置为 '{self.cfg.embedding_model}'。"
                "为避免向量空间错位，请保持一致或删除 vectordb 目录后重新建库。"
            )

        existing = manifest.get("documents", {}).get(doc_id)
        if existing and existing.get("file_hash") == file_hash and not force:
            return {
                "status": "skipped",
                "doc_id": doc_id,
                "source": source_name,
                "chunk_count": existing.get("chunk_count", 0),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }

        if progress_cb:
            progress_cb(f"正在解析与分块：{source_name}")
        chunks: list[DocumentChunk] = load_and_chunk_file(
            path,
            chunk_size=self.cfg.chunk_size,
            chunk_overlap=self.cfg.chunk_overlap,
        )
        if not chunks:
            return {
                "status": "empty",
                "doc_id": doc_id,
                "source": source_name,
                "chunk_count": 0,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }

        if progress_cb:
            progress_cb(
                f"共切分 {len(chunks)} 个片段，正在分批向量化（每批 {self.cfg.embedding_batch_size} 条）..."
            )
        vectors = self.embed_texts([c.embedding_text for c in chunks])
        vector_size = len(vectors[0])

        self._ensure_collection(vector_size)

        if existing:
            self.delete_document(doc_id)

        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)),
                vector=vec,
                payload=chunk.to_payload(),
            )
            for chunk, vec in zip(chunks, vectors)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)

        manifest = self._load_manifest()
        manifest["embedding_model"] = (
            "custom_mock" if self._custom_embed_fn is not None else self.cfg.embedding_model
        )
        manifest["vector_size"] = vector_size
        manifest.setdefault("documents", {})[doc_id] = {
            "doc_id": doc_id,
            "source": source_name,
            "title": path.stem,
            "file_hash": file_hash,
            "chunk_count": len(chunks),
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._save_manifest(manifest)

        return {
            "status": "indexed",
            "doc_id": doc_id,
            "source": source_name,
            "chunk_count": len(chunks),
            "vector_size": vector_size,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    # ---------- 向量检索（支持元数据过滤） ----------

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        source_filter: str | None = None,
    ) -> list[RetrievalHit]:
        """将用户问题向量化并在本地 Qdrant 中检索 Top-K 片段。"""
        if not self.client.collection_exists(self.collection_name):
            return []

        manifest = self._load_manifest()
        indexed_model = manifest.get("embedding_model")
        if (
            self._custom_embed_fn is None
            and indexed_model
            and indexed_model != self.cfg.embedding_model
        ):
            raise RuntimeError(
                f"检索失败：当前向量库由 '{indexed_model}' 构建，但配置中的 EMBEDDING_MODEL 为 "
                f"'{self.cfg.embedding_model}'。建库与提问必须使用同一个嵌入模型。"
            )

        query_vec = self.embed_texts([query])[0]

        q_filter = None
        if source_filter and source_filter != "全部文档":
            q_filter = Filter(
                must=[
                    FieldCondition(
                        key="source", match=MatchValue(value=source_filter)
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            query_filter=q_filter,
            limit=top_k or self.cfg.top_k,
            with_payload=True,
        )

        hits: list[RetrievalHit] = []
        for point in response.points:
            payload = dict(point.payload or {})
            text = str(payload.pop("text", ""))
            hits.append(
                RetrievalHit(
                    score=float(point.score),
                    text=text,
                    metadata=payload,
                )
            )
        return hits
