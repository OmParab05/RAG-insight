"""The instrumented RAG pipeline: every stage's inputs/outputs end up in the trace."""
import time

from .chunker import chunk_document
from .embedder import embed
from .generator import generate
from .store import VectorStore
from .tracer import Tracer


class RAGPipeline:
    def __init__(self, cfg, store: VectorStore | None = None, tracer: Tracer | None = None):
        self.cfg = cfg
        self.store = store or VectorStore()
        self.tracer = tracer or Tracer()
        self.index = cfg.index_name()

    # ---------- Stage 1 + 2: ingestion, chunking, embedding, indexing ----------
    def ingest(self, docs: list[dict], rebuild: bool = False) -> int:
        if rebuild:
            self.store.reset(self.index)
        elif self.store.count(self.index) > 0:
            print(f"Index '{self.index}' already exists ({self.store.count(self.index)} chunks). "
                  f"Use --rebuild to recreate.")
            return self.store.count(self.index)

        chunks = []
        for d in docs:
            chunks.extend(chunk_document(d["doc_id"], d["text"], self.cfg))
        print(f"Chunked {len(docs)} docs into {len(chunks)} chunks. Embedding...")
        vecs = embed([c["text"] for c in chunks], self.cfg.embed_model)
        self.store.add(self.index, chunks, vecs)
        return len(chunks)

    # ---------- Stage 3 + 4: retrieval and generation, fully traced ----------
    def query(self, question: str, query_id: str | None = None,
              run_name: str | None = None, extra: dict | None = None) -> dict:
        t0 = time.perf_counter()
        q_vec = embed([question], self.cfg.embed_model)[0]
        t1 = time.perf_counter()
        retrieved = self.store.query(self.index, q_vec, self.cfg.top_k)
        t2 = time.perf_counter()
        prompt, answer = generate(question, retrieved, self.cfg)
        t3 = time.perf_counter()

        trace = {
            "query_id": query_id,
            "run_name": run_name,
            "index_name": self.index,
            "config": self.cfg.to_dict(),
            "question": question,
            "retrieved": retrieved,
            "prompt": prompt,
            "answer": answer,
            "latency_ms": {
                "embed_query": round((t1 - t0) * 1000, 1),
                "retrieve": round((t2 - t1) * 1000, 1),
                "generate": round((t3 - t2) * 1000, 1),
            },
            "scores": {},      # filled by the evaluation layer (Phase 3)
            "verdict": None,   # filled by the diagnosis step (Phase 3)
        }
        if extra:
            trace.update(extra)
        self.tracer.save(trace)
        return trace
