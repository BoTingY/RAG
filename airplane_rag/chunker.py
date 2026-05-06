from __future__ import annotations

import re

from .loader import stable_id
from .models import Chunk, Document, Section
from .tokenizer import tokenize

HEADING_PATTERNS = [
    re.compile(r"^\s*(#{1,6})\s+(.{1,100})\s*$"),
    re.compile(r"^\s*(第[一二三四五六七八九十百]+[章节篇部分])\s+(.{1,80})\s*$"),
    re.compile(r"^\s*(\d+(?:\.\d+){0,4})[、.．\s]+(.{1,100})\s*$"),
    re.compile(r"^\s*[（(]([一二三四五六七八九十]+|\d+)[）)]\s*(.{1,100})\s*$"),
]


def parse_sections(doc: Document) -> list[Section]:
    lines = [line.strip() for line in doc.text.splitlines()]
    page_by_line = infer_page_by_line(lines)
    headings: list[tuple[int, int, str]] = []
    for idx, line in enumerate(lines):
        level = heading_level(line)
        if level:
            title = normalize_heading(line)
            headings.append((idx, level, title))

    if not headings:
        return [
            Section(
                id=f"{doc.id}:s0",
                document_id=doc.id,
                title=doc.title,
                level=1,
                order=0,
                text=doc.text,
                path=doc.path,
            )
        ]

    sections: list[Section] = []
    parents: list[Section] = []
    for order, (start, level, title) in enumerate(headings):
        end = headings[order + 1][0] if order + 1 < len(headings) else len(lines)
        body = "\n".join(lines[start:end]).strip()
        if body:
            while parents and parents[-1].level >= level:
                parents.pop()
            section = Section(
                id=f"{doc.id}:s{order}",
                document_id=doc.id,
                title=title,
                level=level,
                order=order,
                text=body,
                path=doc.path,
                parent_id=parents[-1].id if parents else None,
                page_start=extract_first_page(body) or page_by_line[start],
                page_end=extract_last_page(body) or page_by_line[end - 1],
            )
            sections.append(section)
            parents.append(section)
    return sections


def heading_level(line: str) -> int:
    if len(line) > 120:
        return 0
    for pattern in HEADING_PATTERNS:
        match = pattern.match(line)
        if match:
            marker = match.group(1)
            if marker.startswith("#"):
                return len(marker)
            if re.match(r"\d", marker):
                return marker.count(".") + 1
            return 1 if marker.startswith("第") else 2
    return 0


def normalize_heading(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def extract_first_page(text: str) -> int | None:
    match = re.search(r"\[\[PAGE:(\d+)]]", text)
    return int(match.group(1)) if match else None


def extract_last_page(text: str) -> int | None:
    matches = re.findall(r"\[\[PAGE:(\d+)]]", text)
    return int(matches[-1]) if matches else extract_first_page(text)


def infer_page_by_line(lines: list[str]) -> list[int | None]:
    current: int | None = None
    pages: list[int | None] = []
    for line in lines:
        match = re.search(r"\[\[PAGE:(\d+)]]", line)
        if match:
            current = int(match.group(1))
        pages.append(current)
    return pages


def chunk_sections(
    docs: list[Document],
    chunk_size: int = 520,
    overlap: int = 90,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        for section in parse_sections(doc):
            units = split_text(section.text, chunk_size=chunk_size, overlap=overlap)
            for idx, unit in enumerate(units):
                unit_tokens = tokenize(unit)
                if len(unit_tokens) < 8 or is_heading_only(unit):
                    continue
                cid = stable_id(f"{section.id}:{idx}:{unit[:80]}")
                chunk = Chunk(
                    id=cid,
                    document_id=doc.id,
                    section_id=section.id,
                    document_title=doc.title,
                    section_title=section.title,
                    level=section.level,
                    order=len(chunks),
                    text=unit,
                    path=doc.path,
                    page=extract_first_page(unit) or section.page_start,
                    tokens=unit_tokens,
                    metadata={"section_order": section.order, "unit_order": idx},
                )
                chunks.append(chunk)
    return chunks


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if not current:
            current = para
        elif len(current) + len(para) + 2 <= chunk_size:
            current += "\n\n" + para
        else:
            chunks.extend(split_long_unit(current, chunk_size, overlap))
            current = para
    if current:
        chunks.extend(split_long_unit(current, chunk_size, overlap))
    return chunks


def split_long_unit(text: str, chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        cut = max(text.rfind("。", start, end), text.rfind("\n", start, end))
        if cut > start + chunk_size * 0.55:
            end = cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


def is_heading_only(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        return False
    line = lines[0]
    return heading_level(line) > 0
