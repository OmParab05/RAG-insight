"""End-to-end pipeline test with a fake embedder and no LLM, so it runs instantly."""
import raginsight.pipeline as pl
from raginsight.config import PipelineConfig
from raginsight.store import VectorStore
from raginsight.tracer import Tracer

VOCAB = ["cat", "dog", "car"]
DOCS = [
    {"doc_id": "d0", "text": "The cat sat on the mat. A cat purred."},
    {"doc_id": "d1", "text": "The dog barked loudly at night."},
    {"doc_id": "d2", "text": "The car drove fast down the road."},
]


def fake_embed(texts, model_name):
    """Keyword-count vectors: enough to make retrieval deterministic in tests."""
    out = []
    for t in texts:
        v = [float(t.lower().count(w)) for w in VOCAB]
        if not any(v):
            v = [0.1, 0.1, 0.1]
        norm = sum(x * x for x in v) ** 0.5
        out.append([x / norm for x in v])
    return out


def make_pipe(tmp_path, monkeypatch):
    monkeypatch.setattr(pl, "embed", fake_embed)
    cfg = PipelineConfig(llm_provider="none", top_k=2, chunk_size=50, overlap=5)
    return pl.RAGPipeline(cfg, VectorStore(str(tmp_path / "db")), Tracer(str(tmp_path / "t.db")))


def test_ingest_is_idempotent(tmp_path, monkeypatch):
    pipe = make_pipe(tmp_path, monkeypatch)
    assert pipe.ingest(DOCS) == 3
    assert pipe.ingest(DOCS) == 3                 # second call skips, no duplicates
    assert pipe.store.count(pipe.index) == 3


def test_query_produces_complete_saved_trace(tmp_path, monkeypatch):
    pipe = make_pipe(tmp_path, monkeypatch)
    pipe.ingest(DOCS)
    trace = pipe.query("Where is the cat?", query_id="q1", run_name="unit")

    assert trace["retrieved"][0]["doc_id"] == "d0"          # right chunk ranked first
    assert len(trace["retrieved"]) == 2                     # respects top_k
    assert "Where is the cat?" in trace["prompt"]
    assert trace["answer"] == "[generation skipped]"
    assert set(trace["latency_ms"]) == {"embed_query", "retrieve", "generate"}
    assert trace["config"]["top_k"] == 2

    saved = pipe.tracer.get(trace["trace_id"])              # persisted to SQLite
    assert saved["question"] == "Where is the cat?"
    assert len(pipe.tracer.by_run("unit")) == 1
