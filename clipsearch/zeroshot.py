"""Zero-shot classification: compare an image vector with text vectors for each label. No training."""
from __future__ import annotations

import numpy as np

from .embed import Embedder, normalize

TEMPLATES = ["a photo of a {}.", "a close-up photo of a {}.", "a photo of a {}, a type of flower.",
             "a bright photo of a {}.", "a cropped photo of a {}."]


def label_vectors(embedder: Embedder, labels: list[str], templates=TEMPLATES) -> np.ndarray:
    """Prompt ensembling: average the text vectors of several phrasings of each label."""
    return normalize(np.stack([embedder.texts([t.format(lab) for t in templates]).mean(0) for lab in labels]))


def probabilities(image_vecs: np.ndarray, label_vecs: np.ndarray, temperature: float = 100.0) -> np.ndarray:
    logits = temperature * image_vecs @ label_vecs.T
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(1, keepdims=True)
