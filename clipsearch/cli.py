"""Index a folder, then search it with words.

    python -m clipsearch.cli index photos/ --out artifacts/index.npz
    python -m clipsearch.cli search "a dog on a beach at sunset" -k 5
    python -m clipsearch.cli classify photo.jpg --labels "cat,dog,horse"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from .data import EXTS
from .embed import ClipEmbedder
from .index import ImageIndex
from .zeroshot import label_vectors, probabilities


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index")
    i.add_argument("folder")
    i.add_argument("--out", default="artifacts/index.npz")
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--index", default="artifacts/index.npz")
    c = sub.add_parser("classify")
    c.add_argument("image")
    c.add_argument("--labels", required=True)
    a = ap.parse_args()
    emb = ClipEmbedder()

    if a.cmd == "index":
        paths = sorted(p for p in Path(a.folder).rglob("*") if p.suffix.lower() in EXTS)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        ImageIndex.build(emb, paths).save(a.out)
        print(f"indexed {len(paths)} images -> {a.out}")
    elif a.cmd == "search":
        idx = ImageIndex.load(a.index)
        for i, score in idx.search(emb.texts([a.query])[0], a.k):
            print(f"{score:.3f}  {idx.paths[i]}")
    else:
        labels = [x.strip() for x in a.labels.split(",") if x.strip()]
        p = probabilities(emb.images([Image.open(a.image)]), label_vectors(emb, labels, ["a photo of a {}."]))[0]
        print(json.dumps(dict(sorted(zip(labels, p.round(4).tolist()), key=lambda t: -t[1])), indent=2))


if __name__ == "__main__":
    main()
