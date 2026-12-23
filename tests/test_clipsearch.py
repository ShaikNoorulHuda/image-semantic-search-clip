import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from clipsearch.api import State, app, state
from clipsearch.embed import normalize
from clipsearch.index import ImageIndex
from clipsearch.zeroshot import label_vectors, probabilities

COLORS = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255)}


class FakeEmbedder:
    """Images -> mean RGB; text -> the colour words it mentions. Same space, no model download."""
    name = "fake"

    def images(self, imgs):
        return normalize([np.asarray(i.convert("RGB"), dtype=float).mean((0, 1)) + 1e-3 for i in imgs])

    def texts(self, texts):
        return normalize([sum((np.array(c, float) for w, c in COLORS.items() if w in t), np.full(3, 1e-3))
                          for t in texts])


def make_images(tmp_path):
    paths = []
    for name, rgb in COLORS.items():
        p = tmp_path / f"{name}.png"
        Image.new("RGB", (16, 16), rgb).save(p)
        paths.append(p)
    return paths


def test_text_search_ranks_matching_image_first(tmp_path):
    idx = ImageIndex.build(FakeEmbedder(), make_images(tmp_path))
    for word in COLORS:
        top = idx.search(FakeEmbedder().texts([f"something {word}"])[0], 2)
        assert idx.paths[top[0][0]].endswith(f"{word}.png") and top[0][1] > top[1][1]


def test_save_load_roundtrip_and_exclude(tmp_path):
    idx = ImageIndex.build(FakeEmbedder(), make_images(tmp_path))
    idx.save(tmp_path / "i.npz")
    loaded = ImageIndex.load(tmp_path / "i.npz")
    assert loaded.paths == idx.paths and np.allclose(loaded.vectors, idx.vectors, atol=1e-3)
    assert 0 not in [i for i, _ in loaded.search(loaded.vectors[0], 3, exclude=0)]


def test_zero_shot_probabilities():
    emb = FakeEmbedder()
    lv = label_vectors(emb, list(COLORS), ["{}"])
    p = probabilities(emb.images([Image.new("RGB", (8, 8), COLORS["green"])]), lv)
    assert p.argmax() == 1 and abs(p.sum() - 1) < 1e-6


def test_api(tmp_path):
    app.dependency_overrides[state] = lambda: State(FakeEmbedder(), ImageIndex.build(FakeEmbedder(), make_images(tmp_path)))
    try:
        c = TestClient(app)
        assert c.get("/search", params={"q": "blue", "k": 1}).json()["results"][0]["path"].endswith("blue.png")
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), COLORS["red"]).save(buf, "PNG")
        png = buf.getvalue()
        r = c.post("/search/image", files={"file": ("q.png", png, "image/png")}, params={"k": 1}).json()
        assert r["results"][0]["path"].endswith("red.png")
        r = c.post("/classify", files={"file": ("q.png", png, "image/png")}, data={"labels": "red, green, blue"}).json()
        assert r["labels"][0]["label"] == "red"
        assert c.post("/classify", files={"file": ("q.txt", b"x", "text/plain")}, data={"labels": "a,b"}).status_code == 415
        assert c.get("/search", params={"q": ""}).status_code == 422
    finally:
        app.dependency_overrides.clear()
