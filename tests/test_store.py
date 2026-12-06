"""Vector store tests. Uses hand-made 3-D vectors, so no embedding model is needed."""
from raginsight.store import VectorStore

CHUNKS = [
    {"chunk_id": "d0_c0", "doc_id": "d0", "position": 0, "text": "cats"},
    {"chunk_id": "d1_c0", "doc_id": "d1", "position": 0, "text": "dogs"},
    {"chunk_id": "d2_c0", "doc_id": "d2", "position": 0, "text": "cars"},
]
VECS = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def make_store(tmp_path):
    store = VectorStore(path=str(tmp_path / "db"))
    store.add("test", CHUNKS, VECS)
    return store


def test_add_and_count(tmp_path):
    assert make_store(tmp_path).count("test") == 3


def test_query_ranks_nearest_first(tmp_path):
    res = make_store(tmp_path).query("test", [0.9, 0.1, 0.0], k=2)
    assert [r["chunk_id"] for r in res] == ["d0_c0", "d1_c0"]
    assert [r["rank"] for r in res] == [1, 2]
    assert res[0]["score"] > res[1]["score"]
    assert res[0]["doc_id"] == "d0" and res[0]["text"] == "cats"


def test_reset_clears_collection(tmp_path):
    store = make_store(tmp_path)
    store.reset("test")
    assert store.count("test") == 0