"""Shared ArXiv data loading and embedding-cache helpers."""

from __future__ import annotations

import re
from pathlib import Path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

DEFAULT_MODEL = "thenlper/gte-small"
DATASET_ID = "maartengr/arxiv_nlp"


def default_cache_dir() -> Path:
    """Return the experiment cache directory outside the repository."""
    return Path.home() / ".cache" / "ai-engineering-lab" / "text-clustering"


def load_arxiv_data(limit: int) -> tuple[list[str], list[str], list[str]]:
    """Load a reproducible prefix of the book's ArXiv abstracts dataset."""
    if limit < 1:
        raise ValueError("limit must be a positive integer")

    from datasets import load_dataset

    dataset = load_dataset(DATASET_ID, split="train")
    dataset = dataset.select(range(min(limit, len(dataset))))
    abstracts = list(dataset["Abstracts"])
    titles = list(dataset["Titles"])
    years = list(dataset["Years"]) if "Years" in dataset.column_names else [""] * len(dataset)
    return abstracts, titles, years


def embedding_cache_path(limit: int, model_name: str = DEFAULT_MODEL) -> Path:
    """Build a cache filename from the dataset size and embedding model."""
    safe_model_name = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)
    return default_cache_dir() / f"embeddings-{limit}-{safe_model_name}.npy"


def load_or_create_embeddings(
    abstracts: list[str],
    *,
    limit: int,
    model_name: str = DEFAULT_MODEL,
) -> np.ndarray:
    """Create document embeddings once and reuse them across both exercises."""
    import numpy as np

    cache_path = embedding_cache_path(limit, model_name)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        embeddings = np.load(cache_path)
        if embeddings.shape[0] == len(abstracts):
            print(f"Reusing cached embeddings: {cache_path}")
            return embeddings
        print("Cached embedding count does not match the dataset; regenerating.")

    from sentence_transformers import SentenceTransformer

    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        abstracts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    np.save(cache_path, embeddings)
    print(f"Cached embeddings: {cache_path}")
    return embeddings
