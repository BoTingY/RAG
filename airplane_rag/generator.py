from __future__ import annotations

from collections import defaultdict

from .models import SearchResult


SYSTEM_PROMPT = """你是航空飞机资料智能问答系统。
请严格依据给定证据回答问题，不允许编造证据外的信息。
回答时必须按照以下结构输出：

一、核心回答
二、相关组成或工作流程
三、扩展说明
四、来源依据

要求：
1. 如果证据不足，请明确说明“资料中未检索到充分依据”。
2. 不要输出与问题无关的维修步骤或操作规范。
3. 每个关键结论后尽量标注来源编号。
4. 答案语言应专业、清晰、简洁。
"""


def build_evidence_packet(query: str, results: list[SearchResult]) -> dict[str, object]:
    core = [format_evidence(r) for r in results if r.relation == "core"]
    extended = [format_evidence(r) for r in results if r.relation == "extended"]
    noise = [format_evidence(r) for r in results if r.relation == "noise"]
    return {
        "question": query,
        "core_evidence": core,
        "extended_evidence": extended,
        "noise_evidence": noise,
    }


def build_generation_prompt(query: str, results: list[SearchResult]) -> str:
    packet = build_evidence_packet(query, results)
    lines = [SYSTEM_PROMPT, f"问题：{query}", "证据："]
    for label, key in (("核心证据", "core_evidence"), ("扩展证据", "extended_evidence")):
        lines.append(label)
        items = packet[key]
        if not items:
            lines.append("- 无")
        for idx, item in enumerate(items, start=1):  # type: ignore[assignment]
            source = item["source"]  # type: ignore[index]
            lines.append(f"[{label}{idx}] {item['content']}")  # type: ignore[index]
            lines.append(f"来源：{source}")
    return "\n".join(lines)


def build_answer(query: str, results: list[SearchResult]) -> str:
    core = [r for r in results if r.relation == "core"]
    extended = [r for r in results if r.relation == "extended"]
    evidence = core + extended
    if not evidence:
        evidence = results[:3]

    if not evidence:
        return "知识库中暂未检索到足够证据。请补充航空资料后重建索引。"

    lines: list[str] = []
    lines.append(f"### 问题\n{query}")
    lines.append("### 核心回答")
    lines.extend(summarize_evidence(evidence[:5]))

    if extended:
        lines.append("### 扩展相关知识")
        for r in extended[:4]:
            lines.append(f"- {shorten(r.chunk.text, 170)}")

    lines.append("### 来源依据")
    grouped: dict[str, list[SearchResult]] = defaultdict(list)
    for r in evidence:
        grouped[f"{r.chunk.document_title} / {r.chunk.section_title}"].append(r)
    for idx, (title, items) in enumerate(grouped.items(), start=1):
        best = max(items, key=lambda x: x.rerank_score)
        lines.append(
            f"{idx}. {title}，页码：{best.chunk.page or '未知'}，相关类型：{best.relation}，综合得分：{best.rerank_score:.3f}，文件：{best.chunk.path}"
        )
    return "\n\n".join(lines)


def format_evidence(result: SearchResult) -> dict[str, object]:
    chunk = result.chunk
    return {
        "chunk_id": chunk.id,
        "content": clean_snippet(chunk.text),
        "source": {
            "document": chunk.document_title,
            "section": chunk.section_title,
            "page": chunk.page,
            "path": chunk.path,
        },
        "relation": result.relation,
        "score": round(result.rerank_score, 4),
    }


def summarize_evidence(results: list[SearchResult]) -> list[str]:
    lines: list[str] = []
    for r in results:
        text = shorten(clean_snippet(r.chunk.text), 220)
        prefix = "核心证据" if r.relation == "core" else "关联证据"
        lines.append(f"- {prefix}：{text}")
    return lines


def clean_snippet(text: str) -> str:
    return " ".join(line.strip() for line in text.splitlines() if line.strip())


def shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "..."
