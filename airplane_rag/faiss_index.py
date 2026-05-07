from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .embedding import EmbeddingBackend, l2_normalize


@dataclass
class DenseIndex:
    backend: EmbeddingBackend
    texts: list[str]
    vectors: np.ndarray
    index_type: str = "numpy"
    faiss_index: Any | None = None

    @classmethod
    def build(cls, texts: list[str], backend: EmbeddingBackend, index_type: str = "auto") -> "DenseIndex":
        backend.fit(texts)
        vectors = l2_normalize(backend.encode(texts))
        faiss_index = None
        resolved = index_type.lower()
        if resolved in {"auto", "faiss"}:
            try:
                import faiss  # type: ignore

                faiss_index = faiss.IndexFlatIP(vectors.shape[1])
                faiss_index.add(vectors)
                resolved = "faiss"
            except Exception as exc:
                if resolved == "faiss":
                    raise RuntimeError("FAISS 不可用，请安装 faiss-cpu。") from exc
                resolved = "numpy"
        return cls(backend=backend, texts=texts, vectors=vectors, index_type=resolved, faiss_index=faiss_index)

    def score(self, query: str, indices: list[int] | None = None) -> list[float]:
        if not self.texts:
            return []
        q = l2_normalize(self.backend.encode([query]))[0]
        if indices is None:
            scores = self.vectors @ q
            return scores.astype(float).tolist()
        if not indices:
            return []
        scores = self.vectors[indices] @ q
        return scores.astype(float).tolist()

    def search(self, query: str, top_k: int, indices: list[int] | None = None) -> list[tuple[float, int]]:
        if indices is not None:
            scores = self.score(query, indices)
            hits = [(score, indices[pos]) for pos, score in enumerate(scores)]
            return sorted(hits, reverse=True)[:top_k]

        if self.index_type == "faiss" and self.faiss_index is not None:
            q = l2_normalize(self.backend.encode([query]))
            scores, found = self.faiss_index.search(q, min(top_k, len(self.texts)))
            return [(float(score), int(idx)) for score, idx in zip(scores[0], found[0]) if idx >= 0]

        scores = self.score(query)
        hits = [(score, idx) for idx, score in enumerate(scores)]
        return sorted(hits, reverse=True)[:top_k]

    def __getstate__(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "texts": self.texts,
            "vectors": self.vectors,
            "index_type": self.index_type,
        }

    def __setstate__(self, state: dict[str, object]) -> None:
        self.backend = state["backend"]  # type: ignore[assignment]
        self.texts = state["texts"]  # type: ignore[assignment]
        self.vectors = state["vectors"]  # type: ignore[assignment]
        self.index_type = str(state["index_type"])
        self.faiss_index = None
        if self.index_type == "faiss":
            try:
                import faiss  # type: ignore

                self.faiss_index = faiss.IndexFlatIP(self.vectors.shape[1])
                self.faiss_index.add(self.vectors)
            except Exception:
                self.index_type = "numpy"
