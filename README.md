# Image Semantic Search with CLIP

Search a photo collection by **describing what you want** ("a fluffy seed head blowing in the wind"),
find **visually similar images** from an example, and **classify images into any labels you type**
with no training. Images and text are embedded into the same vector space with OpenAI's CLIP, stored
in a cosine-similarity index, and served through a CLI and a FastAPI service.

This replaces my 2024 flower CNN, which needed 30 epochs of training to reach 73.7% on 5 classes.
Foundation-model embeddings are now the default starting point for vision features, and this project
measures how far they go on the same data.

## Architecture

```mermaid
flowchart LR
    I[("Photo folder")] --> E["CLIP image encoder<br/>ViT-B/32"]
    E --> X[("Vector index<br/>512-d · cosine · float16 on disk")]
    Q["Text query<br/>'red flowers in a vase'"] --> T["CLIP text encoder"]
    T --> S{"Nearest neighbours"}
    X --> S
    S --> R["Ranked images"]
    L["Your labels<br/>'cat, dog, horse'"] --> T
    T --> Z["Zero-shot classifier<br/>prompt ensemble · softmax"]
    E --> Z
    style X fill:#0b5d63,color:#fff,stroke:#08454a
```

## Results

TensorFlow flowers (3,670 photos, 5 classes), with **the same stratified test split (547 images)** as my
[ResNet-18 → ONNX project](https://github.com/ShaikNoorulHuda/image-classifier-train-to-onnx-api), so
the numbers compare directly (`artifacts/results.json`).

| Approach | Labelled images used | Test accuracy |
|---|---|---|
| 2024 CNN trained from scratch (different 75/25 split) | ~2,750 | 73.7% |
| ResNet-18 fine-tuned head (same split) | 2,576 | 89.6% |
| **CLIP zero-shot**, one prompt | **0** | **91.8%** |
| **CLIP zero-shot**, 5-prompt ensemble | **0** | **93.8%** |
| CLIP linear probe (logistic regression on embeddings) | 2,576 | **96.2%** |

**Retrieval on the test set**

| Task | Precision |
|---|---|
| Text → image: "a photo of a {flower}", mean over 5 classes | P@10 **0.96**, P@50 0.95 |
| Image → image: 10 nearest neighbours share the query's class | P@10 0.87 |

**Free-text queries** (labels of the top 5 results):

- "a fluffy seed head blowing in the wind" → 5/5 dandelion
- "white petals with a yellow centre" → 4/5 daisy
- "red flowers in a vase" → tulips and roses, both genuinely red flowers
- "pink flowers in a garden" → a daisy/tulip mix. There is no pink class, so this shows the dataset's limits, not CLIP's.

The main confusion is roses vs tulips (P@10 0.9 each). Indexing ran at 33.8 images/s on a laptop CPU.

## Tools and technology

| Area | Technology |
|---|---|
| Embeddings | CLIP ViT-B/32 via Hugging Face `transformers`, L2-normalised 512-d vectors, GPU used when available |
| Index | Exact cosine search in numpy with `argpartition` top-k, float16 compressed storage. Swap for FAISS or pgvector beyond ~1M images |
| Zero-shot | Prompt ensembling over 5 templates, temperature-scaled softmax over user-supplied labels |
| Few-shot baseline | scikit-learn logistic-regression linear probe, C chosen on the validation split |
| Serving | FastAPI: `GET /search?q=`, `POST /search/image`, `POST /classify` (labels as form field), upload type and size checks |
| Testing | pytest with a fake colour embedder (no model download): ranking, exclusion, save/load, zero-shot, all API routes and errors |

## Run

```bash
pip install -r requirements.txt
python -m clipsearch.cli index photos/ --out artifacts/index.npz
python -m clipsearch.cli search "a sunflower against a blue sky" -k 5
python -m clipsearch.cli classify photo.jpg --labels "cat,dog,horse"
INDEX_PATH=artifacts/index.npz uvicorn clipsearch.api:app
python -m clipsearch.benchmark --data flower_photos/     # reproduces the tables above
pytest
```

## Author

**Noorulhuda Shaik**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/nooruls) · [GitHub](https://github.com/ShaikNoorulHuda)
