from __future__ import annotations

import numpy as np

from .models import SearchResult
from .tokenizer import tokenize


def deduplicate_results(
    results: list[SearchResult],
    vectors: np.ndarray | None = None,
    threshold: float = 0.85,
) -> list[SearchResult]:
    kept: list[SearchResult] = []
    kept_indices: list[int] = []
    for result in sorted(results, key=lambda item: item.rerank_score, reverse=True):
        duplicate = False
        for kept_result in kept:
            if lexical_jaccard(result.chunk.text, kept_result.chunk.text) > threshold:
                duplicate = True
                break
        if not duplicate and vectors is not None:
            idx = int(result.chunk.metadata.get("index", -1))
            for kept_idx in kept_indices:
                if idx >= 0 and cosine(vectors[idx], vectors[kept_idx]) > threshold:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(result)
            kept_indices.append(int(result.chunk.metadata.get("index", -1)))
    return kept


def lexical_jaccard(a: str, b: str) -> float:
    left = set(tokenize(a))
    right = set(tokenize(b))
    if not left or not right:
        return 0.0
    return len(left & right) / max(len(left | right), 1)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)

