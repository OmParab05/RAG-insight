"""Trace storage tests (SQLite only, no models needed)."""
from raginsight.tracer import Tracer


def test_save_and_get_roundtrip(tmp_path):
    t = Tracer(str(tmp_path / "traces.db"))
    tid = t.save({"index_name": "idx", "run_name": "r1", "query_id": "q1", "answer": "42"})
    got = t.get(tid)
    assert got["answer"] == "42"
    assert got["trace_id"] == tid
    assert "created_at" in got


def test_by_run_filters_runs(tmp_path):
    t = Tracer(str(tmp_path / "traces.db"))
    t.save({"index_name": "idx", "run_name": "baseline", "query_id": "q1"})
    t.save({"index_name": "idx", "run_name": "baseline", "query_id": "q2"})
    t.save({"index_name": "idx", "run_name": "other", "query_id": "q3"})
    assert [x["query_id"] for x in t.by_run("baseline")] == ["q1", "q2"]


def test_missing_trace_returns_none(tmp_path):
    assert Tracer(str(tmp_path / "traces.db")).get("does-not-exist") is None
