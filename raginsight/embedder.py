"""Embedding wrapper. Models are loaded once and cached."""
from functools import lru_cache


@lru_cache(maxsize=4)
def _load(model_name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def embed(texts: list[str], model_name: str, batch_size: int = 64) -> list[list[float]]:
    model = _load(model_name)
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,   # so cosine similarity == dot product
        show_progress_bar=len(texts) > 200,
    )
    return vecs.tolist()
