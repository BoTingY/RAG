from __future__ import annotations

from dataclasses import replace

from .dedup import lexical_jaccard
from .models import SearchResult
from .tokenizer import tokenize


def classify_evidence(
    query: str,
    results: list[SearchResult],
    core_threshold: float = 0.75,
    extended_threshold: float = 0.45,
    duplicate_threshold: float = 0.85,
) -> list[SearchResult]:
    classified: list[SearchResult] = []
    core_texts: list[str] = []
    for result in sorted(results, key=lambda item: item.rerank_score, reverse=True):
        duplicate = any(lexical_jaccard(result.chunk.text, text) > duplicate_threshold for text in core_texts)
        if duplicate:
            relation = "noise"
            reason = "与高分核心证据高度重复"
        elif result.rerank_score >= core_threshold or title_topic_hit(query, result.chunk.section_title):
            relation = "core"
            reason = "reranker 分数高或章节主题直接命中"
            core_texts.append(result.chunk.text)
        elif result.rerank_score >= extended_threshold or cross_topic_signal(result.chunk.section_title):
            relation = "extended"
            reason = "具备扩展关联价值"
        else:
            relation = "noise"
            reason = "reranker 分数较低或相关性不足"
        classified.append(replace(result, relation=relation, reason=reason))
    return classified


def title_topic_hit(query: str, section_title: str) -> bool:
    q_tokens = set(tokenize(query))
    title_tokens = set(tokenize(section_title))
    if not q_tokens:
        return False
    return len(q_tokens & title_tokens) / max(len(q_tokens), 1) >= 0.20


def cross_topic_signal(section_title: str) -> bool:
    return any(word in section_title for word in ("关联", "相关", "组成", "检查", "故障", "保障"))

