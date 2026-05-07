from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class BaseReranker:
    name = "heuristic"

    def score(self, query: str, texts: list[str]) -> list[float]:
        raise NotImplementedError


@dataclass
class HeuristicReranker(BaseReranker):
    name: str = "heuristic"

    def score(self, query: str, texts: list[str]) -> list[float]:
        from .retriever import lexical_score, normalize

        scores = [lexical_score(query, text) for text in texts]
        return normalize(scores)


@dataclass
class CrossEncoderReranker(BaseReranker):
    model_name: str = "BAAI/bge-reranker-base"
    device: str | None = None
    batch_size: int = 16
    name: str = "bge-reranker"

    def __post_init__(self) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except Exception as exc:
            raise RuntimeError(
                "reranker 需要安装 sentence-transformers。请执行：pip install sentence-transformers"
            ) from exc
        kwargs = {"device": self.device} if self.device else {}
        self.model = CrossEncoder(self.model_name, **kwargs)

    def score(self, query: str, texts: list[str]) -> list[float]:
        pairs = [(query, text) for text in texts]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=len(pairs) > 64)
        arr = np.asarray(scores, dtype=float)
        if arr.size == 0:
            return []
        if arr.max() > 1.0 or arr.min() < 0.0:
            arr = 1.0 / (1.0 + np.exp(-arr))
        return arr.astype(float).tolist()


def create_reranker(name: str = "auto", model_name: str = "BAAI/bge-reranker-base", device: str | None = None) -> BaseReranker:
    normalized = name.lower()
    if normalized in {"none", "heuristic", "fallback"}:
        return HeuristicReranker()
    if normalized in {"bge", "bge-reranker", "cross-encoder"}:
        return CrossEncoderReranker(model_name=model_name, device=device)
    if normalized == "auto":
        try:
            return CrossEncoderReranker(model_name=model_name, device=device)
        except Exception as exc:
            print(f"reranker 模型不可用，临时回退到启发式重排：{exc}")
            return HeuristicReranker()
    raise ValueError(f"未知 reranker：{name}")

