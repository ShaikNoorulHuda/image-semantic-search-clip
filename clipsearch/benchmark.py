"""Measure CLIP on the flowers dataset: zero-shot, linear probe, text-to-image and image-to-image retrieval.

    python -m clipsearch.benchmark --data path/to/flower_photos
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from .data import list_images, split
from .embed import ClipEmbedder
from .index import ImageIndex
from .zeroshot import label_vectors

NAMES = {"daisy": "daisy", "dandelion": "dandelion", "roses": "rose", "sunflowers": "sunflower", "tulips": "tulip"}
FREE_TEXT = ["a yellow flower in a field", "red flowers in a vase", "white petals with a yellow centre",
             "a fluffy seed head blowing in the wind", "pink flowers in a garden"]


def precision_at(index: ImageIndex, labels: np.ndarray, query: np.ndarray, label: int, k: int, exclude=None) -> float:
    return float(np.mean([labels[i] == label for i, _ in index.search(query, k, exclude)]))


def main(data: str, out: str = "artifacts", model: str = "openai/clip-vit-base-patch32") -> dict:
    items, classes = list_images(data)
    train, valid, test = split(items)
    names = [NAMES.get(c, c) for c in classes]
    emb = ClipEmbedder(model)

    t0 = time.perf_counter()
    index = ImageIndex.build(emb, [p for p, _ in items])
    secs = time.perf_counter() - t0
    out = Path(out)
    out.mkdir(exist_ok=True)
    index.save(out / "index.npz")
    pos = {str(p): i for i, (p, _) in enumerate(items)}
    vec = lambda subset: index.vectors[[pos[str(p)] for p, _ in subset]]
    lab = lambda subset: np.array([y for _, y in subset])
    Xtr, Xva, Xte, ytr, yva, yte = vec(train), vec(valid), vec(test), lab(train), lab(valid), lab(test)

    single = label_vectors(emb, names, ["a photo of a {}."])
    ensemble = label_vectors(emb, names)
    zs_single = float(((Xte @ single.T).argmax(1) == yte).mean())
    zs_ens = float(((Xte @ ensemble.T).argmax(1) == yte).mean())

    best = max(((C, LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr)) for C in (0.1, 1, 10, 100)),
               key=lambda t: t[1].score(Xva, yva))
    probe_acc = float(best[1].score(Xte, yte))

    test_index = ImageIndex(Xte, [str(p) for p, _ in test])
    t2i = {c: {k: precision_at(test_index, yte, emb.texts([f"a photo of a {n}"])[0], i, k) for k in (10, 50)}
           for i, (c, n) in enumerate(zip(classes, names))}
    i2i = float(np.mean([precision_at(test_index, yte, Xte[j], yte[j], 10, exclude=j) for j in range(len(test))]))
    free = {q: [classes[yte[i]] for i, _ in test_index.search(emb.texts([q])[0], 5)] for q in FREE_TEXT}

    result = {
        "model": model, "device": emb.device, "images_indexed": len(items),
        "embed_images_per_second": round(len(items) / secs, 1),
        "split": {"train": len(train), "val": len(valid), "test": len(test)},
        "test_accuracy": {"zero_shot_single_prompt": round(zs_single, 4),
                          "zero_shot_prompt_ensemble": round(zs_ens, 4),
                          "linear_probe_logreg": round(probe_acc, 4), "linear_probe_C": best[0]},
        "text_to_image_precision": {c: {f"P@{k}": round(v, 3) for k, v in d.items()} for c, d in t2i.items()},
        "mean_text_to_image_P@10": round(float(np.mean([d[10] for d in t2i.values()])), 3),
        "mean_text_to_image_P@50": round(float(np.mean([d[50] for d in t2i.values()])), 3),
        "image_to_image_P@10": round(i2i, 3),
        "free_text_top5_labels": free,
    }
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    a = ap.parse_args()
    print(json.dumps(main(a.data, a.out, a.model), indent=2))
