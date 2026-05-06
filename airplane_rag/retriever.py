from __future__ import annotations

import math
import pickle
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunker import chunk_sections, parse_sections
from .loader import load_documents
from .models import Chunk, Document, SearchResult, Section
from .tokenizer import tokenize


@dataclass
class RagIndex:
    documents: list[Document]
    sections: list[Section]
    chunks: list[Chunk]
    doc_vectorizer: TfidfVectorizer
    doc_matrix: object
    section_vectorizer: TfidfVectorizer
    section_matrix: object
    chunk_vectorizer: TfidfVectorizer
    chunk_matrix: object
    idf: dict[str, float]
    avgdl: float


class HybridRetriever:
    def __init__(self, index: RagIndex):
        self.index = index
        self.doc_freq: dict[str, int] = defaultdict(int)
        for chunk in index.chunks:
            for token in set(chunk.tokens):
                self.doc_freq[token] += 1

    @classmethod
    def build(cls, docs_dir: str | Path, chunk_size: int = 680, overlap: int = 100) -> "HybridRetriever":
        docs = load_documents(docs_dir)
        sections = [section for doc in docs for section in parse_sections(doc)]
        chunks = chunk_sections(docs, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            raise ValueError(f"没有在 {docs_dir} 发现可索引文档，请放入 pdf/txt/md/doc/docx 资料。")

        doc_vectorizer = make_vectorizer()
        doc_matrix = doc_vectorizer.fit_transform([d.title + "\n" + d.text for d in docs])
        section_vectorizer = make_vectorizer()
        section_matrix = section_vectorizer.fit_transform([s.title + "\n" + s.text for s in sections])
        chunk_vectorizer = make_vectorizer()
        chunk_matrix = chunk_vectorizer.fit_transform([c.section_title + "\n" + c.text for c in chunks])

        n = len(chunks)
        df = Counter(token for chunk in chunks for token in set(chunk.tokens))
        idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
        avgdl = float(np.mean([len(c.tokens) or 1 for c in chunks]))
        return cls(
            RagIndex(
                documents=docs,
                sections=sections,
                chunks=chunks,
                doc_vectorizer=doc_vectorizer,
                doc_matrix=doc_matrix,
                section_vectorizer=section_vectorizer,
                section_matrix=section_matrix,
                chunk_vectorizer=chunk_vectorizer,
                chunk_matrix=chunk_matrix,
                idf=idf,
                avgdl=avgdl,
            )
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self.index, f)

    @classmethod
    def load(cls, path: str | Path) -> "HybridRetriever":
        with Path(path).open("rb") as f:
            index = pickle.load(f)
        return cls(index)

    def search(
        self,
        query: str,
        top_k: int = 8,
        candidate_k: int = 40,
        doc_top_k: int = 5,
        section_top_k: int = 10,
    ) -> list[SearchResult]:
        if not query.strip():
            return []

        doc_hits = self._rank_documents(query, doc_top_k)
        doc_ids = {self.index.documents[i].id for _, i in doc_hits}
        section_hits = self._rank_sections(query, doc_ids, section_top_k)
        section_ids = {self.index.sections[i].id for _, i in section_hits}

        candidate_indices = [
            i
            for i, chunk in enumerate(self.index.chunks)
            if chunk.section_id in section_ids or chunk.document_id in doc_ids
        ]
        if not candidate_indices:
            candidate_indices = list(range(len(self.index.chunks)))

        sparse_scores = self._bm25_scores(query, candidate_indices)
        dense_scores = self._dense_scores(query, candidate_indices)
        sparse_norm = normalize(sparse_scores)
        dense_norm = normalize(dense_scores)
        q_tokens = set(tokenize(query))

        combined = []
        for pos, i in enumerate(candidate_indices):
            chunk = self.index.chunks[i]
            hierarchy = self._hierarchy_score(q_tokens, chunk, doc_hits, section_hits)
            score = 0.40 * sparse_norm[pos] + 0.50 * dense_norm[pos] + 0.10 * hierarchy
            combined.append((score, pos, i, hierarchy))

        candidates = sorted(combined, reverse=True)[: max(top_k, candidate_k)]
        results: list[SearchResult] = []
        kept_texts: list[str] = []
        for _, pos, i, hierarchy in candidates:
            chunk = self.index.chunks[i]
            redundancy = max_text_overlap(chunk.text, kept_texts)
            relation, reason, relation_bonus = classify_relation(
                query, chunk, sparse_norm[pos], dense_norm[pos], redundancy
            )
            rerank = (
                0.36 * sparse_norm[pos]
                + 0.42 * dense_norm[pos]
                + 0.12 * hierarchy
                + relation_bonus
                - 0.18 * redundancy
            )
            if relation != "noise" or len(results) < top_k:
                results.append(
                    SearchResult(
                        chunk=chunk,
                        sparse_score=float(sparse_norm[pos]),
                        dense_score=float(dense_norm[pos]),
                        hierarchy_score=float(hierarchy),
                        rerank_score=float(rerank),
                        relation=relation,
                        reason=reason,
                    )
                )
                kept_texts.append(chunk.text)

        results.sort(key=lambda r: r.rerank_score, reverse=True)
        return results[:top_k]

    def _rank_documents(self, query: str, top_k: int) -> list[tuple[float, int]]:
        dense = cosine_similarity(
            self.index.doc_vectorizer.transform([query]), self.index.doc_matrix
        ).ravel()
        sparse = np.array([lexical_score(query, d.title + "\n" + d.text) for d in self.index.documents])
        scores = 0.42 * np.array(normalize(sparse.tolist())) + 0.58 * np.array(normalize(dense.tolist()))
        return sorted([(float(score), i) for i, score in enumerate(scores)], reverse=True)[:top_k]

    def _rank_sections(self, query: str, doc_ids: set[str], top_k: int) -> list[tuple[float, int]]:
        dense = cosine_similarity(
            self.index.section_vectorizer.transform([query]), self.index.section_matrix
        ).ravel()
        sparse = np.array([lexical_score(query, s.title + "\n" + s.text) for s in self.index.sections])
        scores = 0.42 * np.array(normalize(sparse.tolist())) + 0.58 * np.array(normalize(dense.tolist()))
        hits = [
            (float(score), i)
            for i, score in enumerate(scores)
            if self.index.sections[i].document_id in doc_ids
        ]
        return sorted(hits, reverse=True)[:top_k]

    def _dense_scores(self, query: str, indices: list[int]) -> list[float]:
        q = self.index.chunk_vectorizer.transform([query])
        matrix = self.index.chunk_matrix[indices]
        return cosine_similarity(q, matrix).ravel().tolist()

    def _bm25_scores(self, query: str, indices: list[int], k1: float = 1.5, b: float = 0.75) -> list[float]:
        q_tokens = tokenize(query)
        scores: list[float] = []
        for i in indices:
            chunk = self.index.chunks[i]
            tf = Counter(chunk.tokens)
            dl = len(chunk.tokens) or 1
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                idf = self.index.idf.get(term, 0.0)
                freq = tf[term]
                denom = freq + k1 * (1 - b + b * dl / max(self.index.avgdl, 1))
                score += idf * (freq * (k1 + 1)) / denom
            scores.append(score)
        return scores

    def _hierarchy_score(
        self,
        q_tokens: set[str],
        chunk: Chunk,
        doc_hits: list[tuple[float, int]],
        section_hits: list[tuple[float, int]],
    ) -> float:
        title_tokens = set(tokenize(chunk.document_title + " " + chunk.section_title))
        if not q_tokens:
            title_hit = 0.0
        else:
            title_hit = len(q_tokens & title_tokens) / max(len(q_tokens), 1)
        doc_map = {self.index.documents[i].id: score for score, i in doc_hits}
        section_map = {self.index.sections[i].id: score for score, i in section_hits}
        doc_score = doc_map.get(chunk.document_id, 0.0)
        section_score = section_map.get(chunk.section_id, 0.0)
        level_bonus = max(0.0, 1.0 - (chunk.level - 1) * 0.10)
        return min(1.0, 0.28 * title_hit + 0.34 * doc_score + 0.28 * section_score + 0.10 * level_bonus)


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            min_df=1,
            max_features=80000,
        )


def lexical_score(query: str, text: str) -> float:
    q_tokens = tokenize(query)
    tokens = set(tokenize(text))
    if not q_tokens:
        return 0.0
    return sum(1 for token in q_tokens if token in tokens) / len(q_tokens)


def normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []
    arr = np.array(scores, dtype=float)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-9:
        return [0.0 for _ in scores]
    return ((arr - lo) / (hi - lo)).tolist()


def classify_relation(query: str, chunk: Chunk, sparse: float, dense: float, redundancy: float) -> tuple[str, str, float]:
    q_tokens = set(tokenize(query))
    c_tokens = set(chunk.tokens)
    overlap = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
    title_overlap = len(q_tokens & set(tokenize(chunk.section_title))) / max(len(q_tokens), 1)
    maintenance_words = ("维修", "检查", "故障", "测试", "更换", "排故", "异常")
    principle_words = ("原理", "组成", "控制", "逻辑", "工作", "流程")
    section_head = chunk.section_title
    if redundancy > 0.82:
        return "noise", "与已有证据高度重复", -0.15
    if ("关联" in chunk.section_title or "相关" in chunk.section_title) and overlap >= 0.08:
        return "extended", "跨主题资料与问题对象存在关联", 0.06
    if any(word in query for word in principle_words) and any(word in section_head for word in maintenance_words):
        if sparse > 0.25 or dense > 0.25:
            return "extended", "来自维修/检查资料，对原理类问题有补充价值但不是直接答案", 0.03
        return "noise", "维修/检查内容与当前原理类问题贡献有限", -0.08
    if any(word in query for word in principle_words) and any(word in chunk.section_title for word in principle_words):
        return "core", "章节主题与问题意图直接匹配", 0.18
    if (sparse > 0.50 and dense > 0.32 and overlap >= 0.14) or (title_overlap > 0.20 and dense > 0.25):
        return "core", "术语命中和语义相似度均较高", 0.18
    if title_overlap > 0.12 or dense > 0.25 or sparse > 0.32:
        return "extended", "与问题存在章节、语义或术语关联", 0.08
    return "noise", "相关性较弱，仅作为低优先级候选", -0.08


def max_text_overlap(text: str, previous: list[str]) -> float:
    if not previous:
        return 0.0
    tokens = set(tokenize(text))
    if not tokens:
        return 0.0
    scores = []
    for item in previous:
        other = set(tokenize(item))
        scores.append(len(tokens & other) / max(len(tokens | other), 1))
    return max(scores) if scores else 0.0
