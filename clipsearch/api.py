"""Search API.  INDEX_PATH=artifacts/index.npz uvicorn clipsearch.api:app"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass
from functools import lru_cache

from fastapi import Depends, FastAPI, Form, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from .embed import ClipEmbedder, Embedder
from .index import ImageIndex
from .zeroshot import label_vectors, probabilities

TYPES = {"image/jpeg", "image/png", "image/webp"}
app = FastAPI(title="CLIP image search", version="2.0.0")


@dataclass
class State:
    embedder: Embedder
    index: ImageIndex


@lru_cache
def state() -> State:
    path = os.environ.get("INDEX_PATH", "artifacts/index.npz")
    if not os.path.exists(path):
        raise HTTPException(503, "no index; run python -m clipsearch.cli index <folder>")
    return State(ClipEmbedder(), ImageIndex.load(path))


async def read_image(file: UploadFile) -> Image.Image:
    if file.content_type not in TYPES:
        raise HTTPException(415, f"send one of {sorted(TYPES)}")
    data = await file.read()
    if len(data) > 8 * 1024 * 1024:
        raise HTTPException(413, "image larger than 8 MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        return img
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "not a readable image")


def results(s: State, hits) -> list[dict]:
    return [{"path": s.index.paths[i], "score": round(score, 4)} for i, score in hits]


@app.get("/search")
def search(q: str = Query(min_length=1, max_length=300), k: int = Query(10, ge=1, le=100),
           s: State = Depends(state)) -> dict:
    return {"query": q, "results": results(s, s.index.search(s.embedder.texts([q])[0], k))}


@app.post("/search/image")
async def search_by_image(file: UploadFile, k: int = Query(10, ge=1, le=100), s: State = Depends(state)) -> dict:
    vec = s.embedder.images([await read_image(file)])[0]
    return {"results": results(s, s.index.search(vec, k))}


@app.post("/classify")
async def classify(file: UploadFile, labels: str = Form(...), s: State = Depends(state)) -> dict:
    names = [x.strip() for x in labels.split(",") if x.strip()][:50]
    if len(names) < 2:
        raise HTTPException(422, "give at least two comma-separated labels")
    p = probabilities(s.embedder.images([await read_image(file)]), label_vectors(s.embedder, names, ["a photo of a {}."]))[0]
    return {"labels": sorted(({"label": n, "probability": round(float(v), 4)} for n, v in zip(names, p)),
                             key=lambda d: -d["probability"])}
