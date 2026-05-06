from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    id: str
    title: str
    path: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Section:
    id: str
    document_id: str
    title: str
    level: int
    order: int
    text: str
    path: str
    parent_id: str | None = None
    page_start: int | None = None
    page_end: int | None = None


@dataclass
class Chunk:
    id: str
    document_id: str
    section_id: str
    document_title: str
    section_title: str
    level: int
    order: int
    text: str
    path: str
    page: int | None = None
    tokens: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    chunk: Chunk
    sparse_score: float
    dense_score: float
    hierarchy_score: float
    rerank_score: float
    relation: str = "noise"
    reason: str = ""
