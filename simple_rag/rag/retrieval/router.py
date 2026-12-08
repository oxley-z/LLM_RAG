"""零副作用前置规则路由：0ms 拦截寒暄、致谢、道别、身份询问与无意义短句，跳过 Embedding 与向量库。"""

from __future__ import annotations

import re
from dataclasses import dataclass

# 去除首尾常见中英文标点与空白，避免 "你好！" / "谢谢~" 漏判
_TRIM_CHARS = " \t\r\n。！？，、~～.!?,;；:：…—-_·\"'“”‘’()（）[]【】"
_HAS_MEANINGFUL_CHAR_RE = re.compile(r"[\u4e00-\u9fffA-Za-z]")
_SINGLE_ASCII_LETTER_RE = re.compile(r"^[a-z]$")

_GREETING_SET = {
    "你好",
    "您好",
    "你好呀",
    "你好啊",
    "您好呀",
    "嗨",
    "哈喽",
    "哈啰",
    "哈喽呀",
    "在吗",
    "在么",
    "在不在",
    "有人吗",
    "有人在吗",
    "早上好",
    "上午好",
    "中午好",
    "下午好",
    "晚上好",
    "早安",
    "午安",
    "晚安",
    "hello",
    "hi",
    "hey",
    "hey there",
    "good morning",
    "good afternoon",
    "good evening",
    "测试",
    "测试一下",
    "test",
    "ping",
}

_THANKS_SET = {
    "谢谢",
    "谢谢你",
    "谢谢啦",
    "谢谢啊",
    "多谢",
    "非常感谢",
    "感谢",
    "感谢你",
    "太感谢了",
    "辛苦了",
    "辛苦",
    "好的",
    "好的谢谢",
    "好哒",
    "好嘞",
    "收到",
    "明白了",
    "懂了",
    "知道了",
    "了解了",
    "ok",
    "okay",
    "thanks",
    "thank you",
    "thx",
    "ty",
    "got it",
    "nice",
    "great",
    "cool",
    "赞",
    "厉害",
    "真棒",
    "不错",
}

_FAREWELL_SET = {
    "再见",
    "拜拜",
    "回见",
    "下次见",
    "先走了",
    "bye",
    "byebye",
    "bye bye",
    "goodbye",
    "see you",
    "cya",
    "88",
    "886",
}

_IDENTITY_SET = {
    "你是谁",
    "你是什么",
    "你叫什么",
    "你叫什么名字",
    "你能做什么",
    "你会做什么",
    "你可以做什么",
    "你有什么功能",
    "介绍一下你自己",
    "自我介绍",
    "帮助",
    "使用说明",
    "怎么用",
    "如何使用",
    "help",
    "who are you",
    "what can you do",
}


@dataclass(frozen=True)
class RouteDecision:
    """前置规则路由判定结果。"""

    action: str  # "rag"（进入向量库检索）或 "direct_reply"（直接回复，跳过 Embedding 与 LLM）
    intent: str  # knowledge_query / greeting / thanks / farewell / identity / invalid_input
    reason: str
    reply: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "action": self.action,
            "intent": self.intent,
            "reason": self.reason,
        }


def _normalize(text: str) -> str:
    """规范化输入文本用于严格全句匹配（仅去首尾标点/空白、合并空格、英文小写）。"""
    cleaned = text.strip(_TRIM_CHARS)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.lower()


def route_query(question: str) -> RouteDecision:
    """基于零副作用全句规则判断是否需要走 Embedding 与向量库检索。

    设计原则：仅对“整句完全命中”的寒暄、致谢、道别、身份询问及无有效字符输入短路拦截；
    像“你好，请问 RAG 元数据有哪些字段？”这类带实际问题的句子会完整放行至向量检索，保证零误杀。
    """
    normalized = _normalize(question)

    if not normalized:
        return RouteDecision(
            action="direct_reply",
            intent="invalid_input",
            reason="规则快筛命中空白或纯标点输入，已跳过 Embedding 与向量检索（0ms）",
            reply="请输入具体想查询的问题（例如文档中的概念、参数或流程说明）。",
        )

    # 先判断道别（兼容 "88" / "886" 这类纯数字告别语）
    if normalized in _FAREWELL_SET:
        return RouteDecision(
            action="direct_reply",
            intent="farewell",
            reason="规则快筛命中道别语，已跳过 Embedding 与向量检索（0ms）",
            reply="再见！后续需要查阅知识库资料时随时提问。",
        )

    # 无任何中文字母且仅含数字/符号，或单个无意义英文字母
    if not _HAS_MEANINGFUL_CHAR_RE.search(normalized) or _SINGLE_ASCII_LETTER_RE.fullmatch(
        normalized
    ):
        return RouteDecision(
            action="direct_reply",
            intent="invalid_input",
            reason="规则快筛命中无有效语义短输入（纯数字/符号/单字母），已跳过 Embedding 与向量检索（0ms）",
            reply="当前输入缺少有效查询关键词，请补充具体问题后再试（例如：RAG 的元数据建议包含哪些字段？）。",
        )

    if normalized in _GREETING_SET:
        return RouteDecision(
            action="direct_reply",
            intent="greeting",
            reason="规则快筛命中寒暄/打招呼，已跳过 Embedding 与向量检索（0ms）",
            reply="你好！我是本地 RAG 知识库问答助手。请直接输入你想从已入库文档中查询的具体问题，我会结合原文依据并标注出处为你解答。",
        )

    if normalized in _THANKS_SET:
        return RouteDecision(
            action="direct_reply",
            intent="thanks",
            reason="规则快筛命中致谢/确认语，已跳过 Embedding 与向量检索（0ms）",
            reply="不客气！如果还有其他关于知识库文档的问题，欢迎继续提问。",
        )

    if normalized in _IDENTITY_SET:
        return RouteDecision(
            action="direct_reply",
            intent="identity",
            reason="规则快筛命中身份/使用帮助询问，已跳过 Embedding 与向量检索（0ms）",
            reply=(
                "我是基于本地 Qdrant 向量库与大模型的 RAG 知识库问答助手。\n"
                "- 你可以先导入 `.docx` / `.pdf` / `.md` / `.txt` 文档，然后直接针对文档内容提问；\n"
                "- 我会检索相关原文切片并标注 `[1][2]` 出处作答，知识库未提及的内容会直接拒答以防编造。"
            ),
        )

    return RouteDecision(
        action="rag",
        intent="knowledge_query",
        reason="规则快筛放行，进入 Embedding 与向量库检索链路",
    )
