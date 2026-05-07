from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .tokenizer import tokenize


@dataclass
class BM25Index:
    tokenized_docs: list[list[str]]
    idf: dict[str, float]
    avgdl: float
    k1: float = 1.5
    b: float = 0.75

    @classmethod
    def build(cls, texts: list[str], k1: float = 1.5, b: float = 0.75) -> "BM25Index":
        tokenized = [tokenize(text) for text in texts]
        n = len(tokenized)
        df = Counter(token for doc in tokenized for token in set(doc))
        idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
        avgdl = float(np.mean([len(doc) or 1 for doc in tokenized])) if tokenized else 1.0
        return cls(tokenized_docs=tokenized, idf=idf, avgdl=avgdl, k1=k1, b=b)

    def score(self, query: str, indices: list[int] | None = None) -> list[float]:
        q_tokens = tokenize(query)
        target = indices if indices is not None else list(range(len(self.tokenized_docs)))
        scores: list[float] = []
        for idx in target:
            doc = self.tokenized_docs[idx]
            tf = Counter(doc)
            dl = len(doc) or 1
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-9))
                score += idf * (freq * (self.k1 + 1)) / denom
            scores.append(score)
        return scores

    def search(self, query: str, top_k: int, indices: list[int] | None = None) -> list[tuple[float, int]]:
        target = indices if indices is not None else list(range(len(self.tokenized_docs)))
        scores = self.score(query, target)
        hits = [(score, target[pos]) for pos, score in enumerate(scores)]
        return sorted(hits, reverse=True)[:top_k]

