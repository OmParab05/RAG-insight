"""Chunking strategies. Each returns a list of chunk dicts with stable IDs and positions."""
import re

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def fixed_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Sliding window of `size` words, stepping by size - overlap. May cut mid-sentence."""
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def sentence_chunks(text: str, size: int, overlap_sents: int) -> list[str]:
    """Pack whole sentences up to ~`size` words; carry the last `overlap_sents` sentences forward."""
    sents = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    chunks, current, count = [], [], 0
    for s in sents:
        n = len(s.split())
        if current and count + n > size:
            chunks.append(" ".join(current))
            current = current[-overlap_sents:] if overlap_sents > 0 else []
            # Drop carried-over sentences if they'd leave no room for the new one.
            while current and sum(len(x.split()) for x in current) + n > size:
                current.pop(0)
            count = sum(len(x.split()) for x in current)
        current.append(s)
        count += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_document(doc_id: str, text: str, cfg) -> list[dict]:
    if cfg.chunker == "fixed":
        pieces = fixed_chunks(text, cfg.chunk_size, cfg.overlap)
    elif cfg.chunker == "sentence":
        pieces = sentence_chunks(text, cfg.chunk_size, cfg.overlap)
    else:
        raise ValueError(f"Unknown chunker: {cfg.chunker}")
    return [
        {"chunk_id": f"{doc_id}_c{i}", "doc_id": doc_id, "position": i, "text": p}
        for i, p in enumerate(pieces)
    ]
