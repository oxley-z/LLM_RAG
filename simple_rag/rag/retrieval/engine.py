"""在线问答引擎：查询召回 -> 阈值拒答 -> 上下文组装 -> 防幻觉 Prompt 注入 -> LLM 生成。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from openai import OpenAI

from rag.config import RAGConfig, validate_api_config
from rag.retrieval.router import RouteDecision, route_query
from rag.storage.vector_store import LocalVectorStore, RetrievalHit

SYSTEM_PROMPT = """你是一个严谨的知识库问答助手，必须严格遵守以下规则：
1. 【证据边界】只能依据下方【参考资料】中的内容回答问题，严禁使用资料之外的外部知识自行脑补或外推。
2. 【逐条引用】每条关键结论、参数或条款后都必须用方括号标注对应资料编号，例如 [1]、[2]。
3. 【忠实原文】涉及型号、版本号、日期、数值、单位、指标时，必须与资料原文完全一致；如资料间存在版本或内容冲突，请客观列出差异与对应来源，不要私自舍弃。
4. 【兜底拒答】如果【参考资料】中没有足以回答该问题的依据，请直接明确回答：“资料未说明”，不要强行作答。"""


@dataclass
class PreparedQuery:
    """检索与上下文组装后的中间产物，便于白盒调试与流式生成。"""

    question: str
    raw_hits: list[RetrievalHit]
    used_hits: list[RetrievalHit]
    context_text: str
    user_prompt: str
    refused: bool
    refusal_message: str = ""
    direct_reply: str = ""
    route_decision: RouteDecision | None = None


@dataclass
class RAGResponse:
    """单次在线问答的完整返回结果。"""

    answer: str
    prepared: PreparedQuery


def assemble_context(
    hits: list[RetrievalHit], *, max_chars: int = 6000
) -> tuple[str, list[RetrievalHit]]:
    """对召回片段去重、按预算裁剪并挂载 [1][2] 出处标识。"""
    seen_texts: set[str] = set()
    used_hits: list[RetrievalHit] = []
    blocks: list[str] = []
    total_chars = 0

    for hit in hits:
        norm = hit.text.strip()
        if not norm or norm in seen_texts:
            continue
        seen_texts.add(norm)

        idx = len(used_hits) + 1
        chunk_type = hit.metadata.get("chunk_type", "正文")
        header = f"[{idx}] 来源：{hit.format_source()}（{chunk_type}，相似度 {hit.score:.3f}）"
        block = f"{header}\n{norm}"

        if used_hits and total_chars + len(block) > max_chars:
            break

        blocks.append(block)
        used_hits.append(hit)
        total_chars += len(block) + 2

    return "\n\n".join(blocks), used_hits


def build_user_prompt(context_text: str, question: str) -> str:
    return (
        f"【参考资料】\n{context_text}\n\n"
        f"【用户问题】\n{question}\n\n"
        "请严格依据上述【参考资料】作答，并在结论处标注对应的 [编号]："
    )


class RAGEngine:
    """端到端在线 RAG 问答引擎。"""

    def __init__(
        self,
        store: LocalVectorStore,
        cfg: RAGConfig | None = None,
    ) -> None:
        self.store = store
        self.cfg = cfg or store.cfg
        self._llm_client: OpenAI | None = None

    def _get_llm_client(self) -> OpenAI:
        if self._llm_client is None:
            validate_api_config(self.cfg, require_llm=True, require_embedding=False)
            self._llm_client = OpenAI(
                api_key=self.cfg.llm_api_key,
                base_url=self.cfg.llm_base_url,
            )
        return self._llm_client

    def prepare(
        self,
        question: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
        source_filter: str | None = None,
    ) -> PreparedQuery:
        """执行前置规则路由、召回、阈值过滤与上下文组装，不调用大模型。"""
        decision = route_query(question)
        if decision.action == "direct_reply":
            return PreparedQuery(
                question=question,
                raw_hits=[],
                used_hits=[],
                context_text="",
                user_prompt="",
                refused=False,
                direct_reply=decision.reply,
                route_decision=decision,
            )

        threshold = (
            self.cfg.score_threshold if score_threshold is None else score_threshold
        )
        raw_hits = self.store.search(
            question,
            top_k=top_k or self.cfg.top_k,
            source_filter=source_filter,
        )

        if not raw_hits:
            return PreparedQuery(
                question=question,
                raw_hits=[],
                used_hits=[],
                context_text="",
                user_prompt="",
                refused=True,
                refusal_message="资料未说明（当前知识库为空或未检索到相关文档，请先上传/入库文档）。",
                route_decision=decision,
            )

        qualified = [h for h in raw_hits if h.score >= threshold]
        if not qualified:
            top_score = raw_hits[0].score
            return PreparedQuery(
                question=question,
                raw_hits=raw_hits,
                used_hits=[],
                context_text="",
                user_prompt="",
                refused=True,
                refusal_message=(
                    f"资料未说明（检索最高相似度为 {top_score:.3f}，低于当前拒答阈值 {threshold:.2f}，"
                    "为避免编造已触发拒答；你可在白盒调试中查看原始候选片段或适当调低阈值）。"
                ),
                route_decision=decision,
            )

        context_text, used_hits = assemble_context(
            qualified, max_chars=self.cfg.max_context_chars
        )
        user_prompt = build_user_prompt(context_text, question)
        return PreparedQuery(
            question=question,
            raw_hits=raw_hits,
            used_hits=used_hits,
            context_text=context_text,
            user_prompt=user_prompt,
            refused=False,
            route_decision=decision,
        )

    def _build_messages(
        self,
        prepared: PreparedQuery,
        chat_history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if chat_history:
            for item in chat_history[-4:]:
                role = item.get("role")
                content = item.get("content", "")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": prepared.user_prompt})
        return messages

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
        source_filter: str | None = None,
        chat_history: list[dict[str, str]] | None = None,
    ) -> RAGResponse:
        """非流式问答（适合命令行调试与脚本评测）。"""
        prepared = self.prepare(
            question,
            top_k=top_k,
            score_threshold=score_threshold,
            source_filter=source_filter,
        )
        if prepared.direct_reply:
            return RAGResponse(answer=prepared.direct_reply, prepared=prepared)
        if prepared.refused:
            return RAGResponse(answer=prepared.refusal_message, prepared=prepared)

        client = self._get_llm_client()
        resp = client.chat.completions.create(
            model=self.cfg.llm_model,
            messages=self._build_messages(prepared, chat_history),
            temperature=self.cfg.llm_temperature,
        )
        answer = (resp.choices[0].message.content or "").strip()
        return RAGResponse(answer=answer, prepared=prepared)

    def stream_answer(
        self,
        prepared: PreparedQuery,
        *,
        chat_history: list[dict[str, str]] | None = None,
    ) -> Iterator[str]:
        """流式生成回答（适合 Streamlit Web 界面实时输出）。"""
        if prepared.direct_reply:
            yield prepared.direct_reply
            return
        if prepared.refused:
            yield prepared.refusal_message
            return

        client = self._get_llm_client()
        stream = client.chat.completions.create(
            model=self.cfg.llm_model,
            messages=self._build_messages(prepared, chat_history),
            temperature=self.cfg.llm_temperature,
            stream=True,
        )
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content
