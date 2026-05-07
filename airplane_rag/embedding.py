from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class EmbeddingBackend(Protocol):
    name: str

    def fit(self, texts: list[str]) -> None:
        ...

    def encode(self, texts: list[str]) -> np.ndarray:
        ...


@dataclass
class TfidfEmbeddingBackend:
    """Lightweight fallback backend for environments without BGE-M3."""

    name: str = "tfidf"
    max_features: int = 120000

    def __post_init__(self) -> None:
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            min_df=1,
            max_features=self.max_features,
        )
        self._fitted = False

    def fit(self, texts: list[str]) -> None:
        self.vectorizer.fit(texts)
        self._fitted = True

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            self.fit(texts)
        matrix = self.vectorizer.transform(texts).astype("float32")
        return l2_normalize(matrix.toarray())


@dataclass
class BgeM3EmbeddingBackend:
    model_name: str = "BAAI/bge-m3"
    device: str | None = None
    batch_size: int = 16
    name: str = "bge-m3"

    def __post_init__(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise RuntimeError(
                "BGE-M3 需要安装 sentence-transformers。请执行：pip install sentence-transformers"
            ) from exc
        kwargs = {"device": self.device} if self.device else {}
        self.model = SentenceTransformer(self.model_name, **kwargs)

    def __getstate__(self) -> dict[str, object]:
        return {
            "model_name": self.model_name,
            "device": self.device,
            "batch_size": self.batch_size,
            "name": self.name,
        }

    def __setstate__(self, state: dict[str, object]) -> None:
        self.model_name = str(state["model_name"])
        self.device = state.get("device")  # type: ignore[assignment]
        self.batch_size = int(state["batch_size"])
        self.name = str(state["name"])
        self.__post_init__()

    def fit(self, texts: list[str]) -> None:
        return None

    def encode(self, texts: list[str]) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 128,
        )
        return np.asarray(embeddings, dtype="float32")


def create_embedding_backend(
    name: str = "auto",
    model_name: str = "BAAI/bge-m3",
    device: str | None = None,
) -> EmbeddingBackend:
    normalized = name.lower()
    if normalized in {"bge", "bge-m3", "bge_m3"}:
        return BgeM3EmbeddingBackend(model_name=model_name, device=device)
    if normalized in {"tfidf", "fallback"}:
        return TfidfEmbeddingBackend()
    if normalized == "auto":
        try:
            return BgeM3EmbeddingBackend(model_name=model_name, device=device)
        except Exception as exc:
            print(f"BGE-M3 不可用，临时回退到 TF-IDF dense backend：{exc}")
            return TfidfEmbeddingBackend()
    raise ValueError(f"未知 embedding 后端：{name}")


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    if vectors.size == 0:
        return vectors.astype("float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return (vectors / norms).astype("float32")
