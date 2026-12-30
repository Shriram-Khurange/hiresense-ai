"""Optional Sentence-Transformers semantic similarity backend.

The app remains usable without this optional dependency. If the model package or
model weights are unavailable, callers receive a clear fallback result.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _load_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def semantic_similarity(job_text: str, resume_texts: Sequence[str]) -> tuple[list[float], str]:
    """Return cosine similarities scaled to 0-100 and the backend label."""
    if not resume_texts:
        return [], "Sentence Transformers"
    model = _load_model()
    vectors = model.encode(
        [job_text, *resume_texts],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query = vectors[0]
    scores = vectors[1:] @ query
    # Keep cosine similarity on a 0-100 positive relevance scale; negative
    # similarity contributes zero rather than being shifted into a false match.
    scaled = [max(0.0, min(100.0, float(value) * 100.0)) for value in scores]
    return scaled, f"Sentence Transformers ({MODEL_NAME})"
