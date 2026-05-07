from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dedup import deduplicate_results, lexical_jaccard
from .evidence import classify_evidence
from .hierarchical_index import HierarchicalRagIndex
from .models import Chunk, SearchResult
from .reranker import BaseReranker, create_reranker
from .tokenizer import tokenize


@dataclass
class RagIndex:
    """Legacy pickle shim for indexes built before the research refactor."""


class HybridRetriever:
    def __init__(
        self,
        index: HierarchicalRagIndex,
        reranker: BaseReranker | None = None,
        alpha: float = 0.35,
        beta: float = 0.45,
        gamma: float = 0.20,
    ):
        if not hasattr(index, "chunk_dense"):
            raise RuntimeError("检测到旧版知识库索引，请重新执行 python build_kb.py --docs data/docs")
        self.index = index
        self.reranker = reranker or create_reranker("heuristic")
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.last_trace: dict[str, object] = {}

    @classmethod
    def build(
        cls,
        docs_dir: str | Path,
        chunk_size: int = 680,
        overlap: int = 100,
        embedding: str = "auto",
        vector_index: str = "auto",
        embedding_model: str = "BAAI/bge-m3",
        reranker: str = "heuristic",
        reranker_model: str = "BAAI/bge-reranker-base",
        device: str | None = None,
    ) -> "HybridRetriever":
        index = HierarchicalRagIndex.build(
            str(docs_dir),
            chunk_size=chunk_size,
            overlap=overlap,
            embedding=embedding,
            vector_index=vector_index,
            embedding_model=embedding_model,
            device=device,
        )
        reranker_backend = create_reranker(reranker, model_name=reranker_model, device=device)
        return cls(index=index, reranker=reranker_backend)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self.index, f)

    @classmethod
    def load(
        cls,
        path: str | Path,
        reranker: str = "heuristic",
        reranker_model: str = "BAAI/bge-reranker-base",
        device: str | None = None,
    ) -> "HybridRetriever":
        with Path(path).open("rb") as f:
            index = pickle.load(f)
        reranker_backend = create_reranker(reranker, model_name=reranker_model, device=device)
        return cls(index=index, reranker=reranker_backend)

    def search(
        self,
        query: str,
        top_k: int = 8,
        candidate_k: int = 30,
        doc_top_k: int = 5,
        section_top_k: int = 10,
        return_noise: bool = True,
    ) -> list[SearchResult]:
        if not query.strip():
            return []

        doc_hits = self._rank_documents(query, doc_top_k)
        doc_ids = {self.index.documents[idx].id for _, idx in doc_hits}
        section_hits = self._rank_sections(query, doc_ids, section_top_k)
        section_ids = {self.index.sections[idx].id for _, idx in section_hits}

        candidate_indices = [
            idx
            for idx, chunk in enumerate(self.index.chunks)
            if chunk.section_id in section_ids or chunk.document_id in doc_ids
        ]
        if not candidate_indices:
            candidate_indices = list(range(len(self.index.chunks)))

        sparse_scores = self.index.chunk_bm25.score(query, candidate_indices)
        dense_scores = self.index.chunk_dense.score(query, candidate_indices)
        sparse_norm = normalize(sparse_scores)
        dense_norm = normalize(dense_scores)

        doc_score_map = {self.index.documents[idx].id: score for score, idx in doc_hits}
        section_score_map = {self.index.sections[idx].id: score for score, idx in section_hits}

        fused: list[tuple[float, int, int, float]] = []
        for pos, chunk_idx in enumerate(candidate_indices):
            chunk = self.index.chunks[chunk_idx]
            structure = self._structure_score(query, chunk, doc_score_map, section_score_map)
            score = self.alpha * sparse_norm[pos] + self.beta * dense_norm[pos] + self.gamma * structure
            fused.append((score, pos, chunk_idx, structure))

        fused_candidates = sorted(fused, reverse=True)[: max(top_k, candidate_k)]
        self.last_trace = {
            "document_hits": [
                {"score": score, "doc_id": self.index.documents[idx].id, "title": self.index.documents[idx].title}
                for score, idx in doc_hits
            ],
            "section_hits": [
                {
                    "score": score,
                    "section_id": self.index.sections[idx].id,
                    "title": self.index.sections[idx].title,
                    "document_id": self.index.sections[idx].document_id,
                }
                for score, idx in section_hits
            ],
            "chunk_candidates": [
                {
                    "score": score,
                    "chunk_id": self.index.chunks[chunk_idx].id,
                    "section_title": self.index.chunks[chunk_idx].section_title,
                    "page": self.index.chunks[chunk_idx].page,
                }
                for score, _, chunk_idx, _ in fused_candidates
            ],
        }
        rerank_texts = [self.index.chunks[chunk_idx].text for _, _, chunk_idx, _ in fused_candidates]
        rerank_scores = self.reranker.score(query, rerank_texts)

        results: list[SearchResult] = []
        previous_texts: list[str] = []
        for rank_pos, (_, pos, chunk_idx, structure) in enumerate(fused_candidates):
            chunk = self.index.chunks[chunk_idx]
            chunk.metadata["index"] = chunk_idx
            rerank_score = rerank_scores[rank_pos] if rank_pos < len(rerank_scores) else 0.0
            redundancy = max((lexical_jaccard(chunk.text, text) for text in previous_texts), default=0.0)
            final_score = 0.72 * rerank_score + 0.18 * structure - 0.10 * redundancy
            results.append(
                SearchResult(
                    chunk=chunk,
                    sparse_score=float(sparse_norm[pos]),
                    dense_score=float(dense_norm[pos]),
                    hierarchy_score=float(structure),
                    rerank_score=float(final_score),
                    relation="candidate",
                    reason=f"reranker={rerank_score:.3f}, redundancy={redundancy:.3f}",
                )
            )
            previous_texts.append(chunk.text)

        results = deduplicate_results(results, vectors=self.index.chunk_dense.vectors, threshold=0.85)
        results = classify_evidence(query, results)
        results.sort(key=lambda item: item.rerank_score, reverse=True)
        if return_noise:
            return results[:top_k]
        filtered = [item for item in results if item.relation != "noise"]
        return filtered[:top_k]

    def _rank_documents(self, query: str, top_k: int) -> list[tuple[float, int]]:
        sparse = normalize(self.index.doc_bm25.score(query))
        dense = normalize(self.index.doc_dense.score(query))
        scores = [self.alpha * sparse[idx] + self.beta * dense[idx] for idx in range(len(dense))]
        return sorted([(score, idx) for idx, score in enumerate(scores)], reverse=True)[:top_k]

    def _rank_sections(self, query: str, doc_ids: set[str], top_k: int) -> list[tuple[float, int]]:
        candidate_indices = [
            idx for idx, section in enumerate(self.index.sections) if section.document_id in doc_ids
        ]
        sparse = normalize(self.index.section_bm25.score(query, candidate_indices))
        dense = normalize(self.index.section_dense.score(query, candidate_indices))
        hits = []
        for pos, idx in enumerate(candidate_indices):
            score = self.alpha * sparse[pos] + self.beta * dense[pos] + self.gamma * lexical_score(
                query, self.index.sections[idx].title
            )
            hits.append((score, idx))
        return sorted(hits, reverse=True)[:top_k]

    def _structure_score(
        self,
        query: str,
        chunk: Chunk,
        doc_score_map: dict[str, float],
        section_score_map: dict[str, float],
    ) -> float:
        title_score = lexical_score(query, f"{chunk.document_title} {chunk.section_title}")
        doc_score = doc_score_map.get(chunk.document_id, 0.0)
        section_score = section_score_map.get(chunk.section_id, 0.0)
        level_bonus = max(0.0, 1.0 - (chunk.level - 1) * 0.10)
        return min(1.0, 0.25 * title_score + 0.30 * doc_score + 0.35 * section_score + 0.10 * level_bonus)


def lexical_score(query: str, text: str) -> float:
    q_tokens = tokenize(query)
    tokens = set(tokenize(text))
    if not q_tokens:
        return 0.0
    return sum(1 for token in q_tokens if token in tokens) / len(q_tokens)


def normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []
    arr = np.asarray(scores, dtype=float)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-9:
        return [0.0 for _ in scores]
    return ((arr - lo) / (hi - lo)).astype(float).tolist()
