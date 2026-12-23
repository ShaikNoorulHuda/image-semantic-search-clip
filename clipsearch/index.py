"""Exact cosine-similarity index in numpy. Fine to ~1M vectors; swap for FAISS / pgvector beyond that."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .embed import Embedder, embed_paths, normalize


@dataclass
class ImageIndex:
    vectors: np.ndarray
    paths: list[str]
    meta: dict = field(default_factory=dict)

    @classmethod
    def build(cls, embedder: Embedder, paths, batch: int = 64) -> "ImageIndex":
        paths = [str(p) for p in paths]
        return cls(embed_paths(embedder, paths, batch), paths, {"embedder": embedder.name})

    def search(self, query: np.ndarray, k: int = 10, exclude: int | None = None) -> list[tuple[int, float]]:
        scores = self.vectors @ normalize(query)
        k = min(k, len(scores) - (exclude is not None))
        if exclude is not None:
            scores[exclude] = -np.inf
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, vectors=self.vectors.astype(np.float16), paths=np.array(self.paths),
                            meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path: str | Path) -> "ImageIndex":
        z = np.load(path, allow_pickle=False)
        return cls(normalize(z["vectors"].astype(np.float32)), z["paths"].tolist(), json.loads(str(z["meta"])))
