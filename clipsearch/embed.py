"""Embedders map images and text into the same vector space. CLIP is the real one; tests use a fake."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12, None)


class Embedder(Protocol):
    name: str

    def images(self, imgs: list[Image.Image]) -> np.ndarray: ...

    def texts(self, texts: list[str]) -> np.ndarray: ...


class ClipEmbedder:
    def __init__(self, name: str = "openai/clip-vit-base-patch32", device: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(name)
        self.name = name

    def _vec(self, out) -> np.ndarray:
        t = out if isinstance(out, self._torch.Tensor) else out.pooler_output  # transformers 4.x vs 5.x
        return normalize(t.detach().float().cpu().numpy())

    def images(self, imgs):
        with self._torch.no_grad():
            x = self.processor(images=[i.convert("RGB") for i in imgs], return_tensors="pt").to(self.device)
            return self._vec(self.model.get_image_features(**x))

    def texts(self, texts):
        with self._torch.no_grad():
            x = self.processor(text=list(texts), return_tensors="pt", padding=True, truncation=True).to(self.device)
            return self._vec(self.model.get_text_features(**x))


def embed_paths(embedder: Embedder, paths: list[str | Path], batch: int = 64) -> np.ndarray:
    out = []
    for i in range(0, len(paths), batch):
        imgs = [Image.open(p) for p in paths[i:i + batch]]
        out.append(embedder.images(imgs))
        for im in imgs:
            im.close()
    return np.concatenate(out) if out else np.zeros((0, 1), np.float32)
