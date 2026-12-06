"""ChromaDB vector store. One collection per index configuration."""
import chromadb


class VectorStore:
    def __init__(self, path: str = "chroma_db"):
        self.client = chromadb.PersistentClient(path=path)

    def _col(self, name: str):
        return self.client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

    def count(self, name: str) -> int:
        return self._col(name).count()

    def reset(self, name: str):
        try:
            self.client.delete_collection(name)
        except Exception:
            pass

    def add(self, name: str, chunks: list[dict], embeddings: list[list[float]], batch: int = 500):
        col = self._col(name)
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            col.add(
                ids=[c["chunk_id"] for c in part],
                documents=[c["text"] for c in part],
                metadatas=[{"doc_id": c["doc_id"], "position": c["position"]} for c in part],
                embeddings=embeddings[i:i + batch],
            )

    def query(self, name: str, embedding: list[float], k: int) -> list[dict]:
        res = self._col(name).query(
            query_embeddings=[embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        out = []
        for rank, (cid, doc, meta, dist) in enumerate(zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ), start=1):
            out.append({
                "rank": rank,
                "chunk_id": cid,
                "doc_id": meta["doc_id"],
                "position": meta["position"],
                "text": doc,
                "score": round(1.0 - dist, 4),   # cosine distance -> similarity
            })
        return out
