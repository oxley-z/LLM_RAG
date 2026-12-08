"""集中加载 .env 配置与 RAG 核心超参。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录（即 simple_rag/ 所在目录），无论从哪个路径运行命令都能稳定找到 .env 与 vectordb
BASE_DIR = Path(__file__).resolve().parents[1]
ENV_FILE = BASE_DIR / ".env"

# 加载 simple_rag/.env（如果存在）
load_dotenv(ENV_FILE, override=False)


def _get_env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else default


def _get_env_optional_int(name: str, default: int | None = None) -> int | None:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else default


def _get_env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else default


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


@dataclass(frozen=True)
class RAGConfig:
    # 通用默认 API 配置
    api_key: str
    base_url: str

    # LLM 配置（可独立覆盖）
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    llm_temperature: float

    # Embedding 配置（可独立覆盖）
    embedding_api_key: str
    embedding_base_url: str
    embedding_model: str
    embedding_dimensions: int | None
    embedding_batch_size: int

    # 分块与检索参数
    chunk_size: int
    chunk_overlap: int
    top_k: int
    score_threshold: float
    max_context_chars: int

    # 向量库与数据目录
    collection_name: str
    vector_db_path: Path
    data_dir: Path


def load_config() -> RAGConfig:
    """重新读取当前环境变量并返回配置对象。"""
    load_dotenv(ENV_FILE, override=True)

    api_key = os.getenv("API_KEY", "").strip()
    base_url = os.getenv(
        "BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    ).strip()

    llm_api_key = os.getenv("LLM_API_KEY", "").strip() or api_key
    llm_base_url = os.getenv("LLM_BASE_URL", "").strip() or base_url
    llm_model = os.getenv("LLM_MODEL", "qwen-plus").strip() or "qwen-plus"

    embedding_api_key = os.getenv("EMBEDDING_API_KEY", "").strip() or api_key
    embedding_base_url = os.getenv("EMBEDDING_BASE_URL", "").strip() or base_url
    embedding_model = (
        os.getenv("EMBEDDING_MODEL", "text-embedding-v4").strip()
        or "text-embedding-v4"
    )

    vector_db_raw = os.getenv("VECTOR_DB_PATH", "./vectordb").strip() or "./vectordb"

    return RAGConfig(
        api_key=api_key,
        base_url=base_url,
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_temperature=_get_env_float("LLM_TEMPERATURE", 0.1),
        embedding_api_key=embedding_api_key,
        embedding_base_url=embedding_base_url,
        embedding_model=embedding_model,
        embedding_dimensions=_get_env_optional_int("EMBEDDING_DIMENSIONS", None),
        embedding_batch_size=max(1, _get_env_int("EMBEDDING_BATCH_SIZE", 10)),
        chunk_size=max(100, _get_env_int("CHUNK_SIZE", 450)),
        chunk_overlap=max(0, _get_env_int("CHUNK_OVERLAP", 80)),
        top_k=max(1, _get_env_int("TOP_K", 5)),
        score_threshold=_get_env_float("SCORE_THRESHOLD", 0.35),
        max_context_chars=max(500, _get_env_int("MAX_CONTEXT_CHARS", 6000)),
        collection_name=os.getenv("COLLECTION_NAME", "rag_chunks").strip()
        or "rag_chunks",
        vector_db_path=_resolve_path(vector_db_raw),
        data_dir=(BASE_DIR / "data").resolve(),
    )


def validate_api_config(
    cfg: RAGConfig, *, require_llm: bool = True, require_embedding: bool = True
) -> None:
    """在真正请求云端 API 前校验密钥是否已填写。"""
    placeholders = {"", "sk-your-api-key-here", "your-api-key"}
    if require_embedding and cfg.embedding_api_key in placeholders:
        raise ValueError(
            f"未检测到有效的 Embedding API Key。请先在 {ENV_FILE} 中配置 API_KEY（或 EMBEDDING_API_KEY）。"
        )
    if require_llm and cfg.llm_api_key in placeholders:
        raise ValueError(
            f"未检测到有效的 LLM API Key。请先在 {ENV_FILE} 中配置 API_KEY（或 LLM_API_KEY）。"
        )
