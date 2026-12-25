"""Local text embeddings with fastembed (ONNX - small, no GPU or PyTorch needed)."""
import os

# Quiet the HuggingFace "symlinks not supported on Windows" warning
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from functools import lru_cache  # noqa: E402

import numpy as np  # noqa: E402
from fastembed import TextEmbedding  # noqa: E402

from app import config  # noqa: E402

MODEL_NAME = "BAAI/bge-small-en-v1.5"          # 384-dim, ~130 MB, English
MODEL_CACHE = config.PROJECT_ROOT / "vectorstore" / "models"


@lru_cache(maxsize=1)
def get_model() -> TextEmbedding:
    return TextEmbedding(MODEL_NAME, cache_dir=str(MODEL_CACHE))


def embed(texts: list[str], query: bool = False) -> np.ndarray:
    """Return L2-normalised float32 vectors, so inner product == cosine similarity."""
    model = get_model()
    vectors = model.query_embed(texts) if query else model.passage_embed(texts)
    matrix = np.array(list(vectors), dtype="float32")
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix
