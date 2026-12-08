"""Streamlit 本地 Web 问答与白盒调试界面。

启动命令（在激活 .venv 后执行）：
    streamlit run simple_rag/web/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# 确保从任意工作目录启动 Streamlit 都能找到 simple_rag/rag 包
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from rag.config import ENV_FILE, RAGConfig, load_config, validate_api_config
from rag.retrieval.engine import RAGEngine
from rag.storage.vector_store import LocalVectorStore

st.set_page_config(
    page_title="极简 RAG 知识库演示与调试台",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource
def get_vector_store() -> LocalVectorStore:
    """缓存单一本地 Qdrant 实例，避免 Streamlit 重跑时触发文件锁冲突。"""
    return LocalVectorStore(load_config())


def _render_debug_panel(debug_info: dict) -> None:
    """渲染白盒调试区：展示前置路由判定、召回片段、相似度分数与最终 Prompt。"""
    route = debug_info.get("route") or {}
    if route.get("action") == "direct_reply":
        intent = route.get("intent", "rule_hit")
        label = f"⚡ 前置规则路由直答（意图：{intent} · 已跳过 Embedding 与向量库，0ms）"
        with st.expander(label, expanded=False):
            st.info(route.get("reason", "已由前置规则直接回复，未调用 Embedding、向量库与大模型。"))
        return

    raw_hits = debug_info.get("raw_hits", [])
    used_count = debug_info.get("used_count", 0)
    top_score = raw_hits[0]["score"] if raw_hits else 0.0
    label = (
        f"🔍 检索依据与白盒调试（召回 {len(raw_hits)} 条 / 入 Prompt {used_count} 条，"
        f"最高相似度 {top_score:.3f}）"
    )
    with st.expander(label, expanded=False):
        if route:
            st.caption(f"前置路由：{route.get('reason', '')}（intent={route.get('intent', '')}）")
        if not raw_hits:
            st.info("未检索到任何候选片段。")
            return

        tab_hits, tab_prompt = st.tabs(["📄 召回原文与打分", "🧾 组装后的 Prompt"])
        with tab_hits:
            for idx, hit in enumerate(raw_hits, start=1):
                badge = "✅ 已注入" if idx <= used_count else "⚪ 低于阈值/未注入"
                st.markdown(
                    f"**[{idx}] {hit['source_label']}** — 相似度 `{hit['score']:.4f}` · {badge}"
                )
                st.code(hit["text"], language=None)
        with tab_prompt:
            prompt_text = debug_info.get("user_prompt", "")
            if prompt_text:
                st.code(prompt_text, language="markdown")
            else:
                st.info("本次触发了拒答保护，未调用大语言模型。")


def main() -> None:
    cfg: RAGConfig = load_config()
    store = get_vector_store()
    store.cfg = cfg

    st.title("📚 极简 RAG 知识库（云端 API + 本地 Qdrant）")
    st.caption(
        f"LLM: `{cfg.llm_model}`  |  Embedding: `{cfg.embedding_model}`  |  "
        f"向量库目录: `{cfg.vector_db_path}`"
    )

    api_ready = True
    try:
        validate_api_config(cfg, require_llm=True, require_embedding=True)
    except ValueError as err:
        api_ready = False
        st.warning(
            f"{err}\n\n请复制 `simple_rag/.env.example` 为 `{ENV_FILE}` 并填入您的 API Key，然后刷新页面。"
        )

    with st.sidebar:
        st.header("1. 文档上传与增量入库")
        uploaded_files = st.file_uploader(
            "支持 .docx / .pdf / .md / .txt（仅测试非涉密资料）",
            type=["docx", "pdf", "md", "txt"],
            accept_multiple_files=True,
        )
        force_reindex = st.checkbox("强制重新解析（忽略 MD5 跳过）", value=False)
        if st.button("解析并入库", type="primary", disabled=not (uploaded_files and api_ready)):
            cfg.data_dir.mkdir(parents=True, exist_ok=True)
            for uf in uploaded_files:
                save_path = cfg.data_dir / Path(uf.name).name
                save_path.write_bytes(uf.getvalue())
                with st.status(f"正在处理：{uf.name}", expanded=True) as status_box:
                    try:
                        res = store.upsert_file(
                            save_path,
                            force=force_reindex,
                            progress_cb=lambda m: st.write(m),
                        )
                        if res["status"] == "skipped":
                            status_box.update(
                                label=f"已跳过（未变更）：{uf.name}", state="complete"
                            )
                        elif res["status"] == "empty":
                            status_box.update(
                                label=f"未提取到正文：{uf.name}", state="error"
                            )
                        else:
                            status_box.update(
                                label=f"入库成功：{uf.name}（{res['chunk_count']} 切片，{res['elapsed_sec']}s）",
                                state="complete",
                            )
                    except Exception as exc:  # noqa: BLE001
                        status_box.update(label=f"入库失败：{uf.name}", state="error")
                        st.error(str(exc))

        st.divider()
        st.header("2. 已入库知识库清单")
        docs = store.list_documents()
        if not docs:
            st.info(
                "知识库暂无文档。可在此上传，或在终端运行 `python simple_rag/scripts/ingest.py 大模型RAG.docx`。"
            )
        else:
            total_chunks = sum(d.get("chunk_count", 0) for d in docs)
            st.caption(f"共 {len(docs)} 篇文档，合计 {total_chunks} 个切片")
            for doc in docs:
                col_a, col_b = st.columns([4, 1])
                col_a.markdown(
                    f"- **{doc['source']}**  \n  `{doc['chunk_count']}` 切片 · {doc['updated_at']}"
                )
                if col_b.button("删", key=f"del_{doc['doc_id']}", help="从向量库移除此文档"):
                    store.delete_document(doc["doc_id"])
                    st.rerun()

        st.divider()
        st.header("3. 在线检索参数")
        doc_options = ["全部文档"] + [d["source"] for d in docs]
        source_filter = st.selectbox("按文档元数据过滤", options=doc_options, index=0)
        top_k = st.slider("召回条数 (Top-K)", min_value=1, max_value=10, value=cfg.top_k)
        score_threshold = st.slider(
            "相似度拒答阈值",
            min_value=0.0,
            max_value=0.90,
            value=float(cfg.score_threshold),
            step=0.05,
            help="最高相似度低于该值时直接拒答，防止模型无依据编造",
        )

        if st.button("清空当前对话记录"):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("debug"):
                _render_debug_panel(msg["debug"])

    question = st.chat_input(
        "输入你想从知识库查询的问题（例如：RAG 的元数据建议包含哪些字段？）",
        disabled=not api_ready,
    )
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        history_for_llm = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]

        with st.chat_message("assistant"):
            engine = RAGEngine(store, cfg)
            try:
                with st.spinner("正在检索知识库..."):
                    prepared = engine.prepare(
                        question,
                        top_k=top_k,
                        score_threshold=score_threshold,
                        source_filter=source_filter,
                    )

                answer_text = st.write_stream(
                    engine.stream_answer(prepared, chat_history=history_for_llm)
                )

                debug_payload = {
                    "route": (
                        prepared.route_decision.to_dict()
                        if prepared.route_decision is not None
                        else None
                    ),
                    "used_count": len(prepared.used_hits),
                    "user_prompt": prepared.user_prompt,
                    "raw_hits": [
                        {
                            "score": h.score,
                            "source_label": h.format_source(),
                            "text": h.text,
                        }
                        for h in prepared.raw_hits
                    ],
                }
                _render_debug_panel(debug_payload)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "debug": debug_payload,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                err_msg = f"调用失败：{exc}"
                st.error(err_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": err_msg}
                )


if __name__ == "__main__":
    main()
