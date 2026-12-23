"""Same folder listing and stratified split (seed 0) as image-classifier-train-to-onnx-api, for a fair comparison."""
from __future__ import annotations

import random
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def list_images(root: str | Path):
    root = Path(root)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    items = [(p, i) for i, c in enumerate(classes) for p in sorted((root / c).iterdir()) if p.suffix.lower() in EXTS]
    return items, classes


def split(items, seed: int = 0, val: float = 0.15, test: float = 0.15):
    by_class: dict[int, list] = {}
    for item in items:
        by_class.setdefault(item[1], []).append(item)
    rng = random.Random(seed)
    train, valid, tst = [], [], []
    for _, group in sorted(by_class.items()):
        group = group[:]
        rng.shuffle(group)
        nt, nv = int(len(group) * test), int(len(group) * val)
        tst += group[:nt]
        valid += group[nt:nt + nv]
        train += group[nt + nv:]
    return train, valid, tst
