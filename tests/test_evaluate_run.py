"""Tests for the evaluate_run script helpers and Tracer.update."""
import pytest

from raginsight.tracer import Tracer
from scripts.evaluate_run import evaluate_trace, latest_per_query

TRACE = {
    "index_name": "idx", "run_name": "r", "query_id": "q1",
    "retrieved": [{"rank": 1, "doc_id": "d2", "text": "It was held at Levi's Stadium."}],
    "gold_doc_id": "d2", "gold_answers": ["Levi's Stadium"],
    "scores": {}, "verdict": None,
}


def test_evaluate_trace_adds_sufficiency():
    t = evaluate_trace(dict(TRACE, scores={}))
    assert t["scores"]["sufficiency"]["label"] == "sufficient"


def test_evaluate_trace_keeps_existing_scores():
    t = evaluate_trace(dict(TRACE, scores={"relevance": {"score": 0.7}}))
    assert "relevance" in t["scores"] and "sufficiency" in t["scores"]


def test_latest_per_query_keeps_newest():
    old = {"trace_id": "a", "query_id": "q1", "v": 1}
    new = {"trace_id": "b", "query_id": "q1", "v": 2}
    other = {"trace_id": "c", "query_id": "q2", "v": 3}
    kept = latest_per_query([old, other, new])
    assert sorted(t["v"] for t in kept) == [2, 3]


def test_tracer_update_roundtrip(tmp_path):
    tracer = Tracer(str(tmp_path / "t.db"))
    tid = tracer.save(dict(TRACE, scores={}))
    t = evaluate_trace(tracer.get(tid))
    tracer.update(t)
    assert tracer.get(tid)["scores"]["sufficiency"]["score"] == 1.0


def test_tracer_update_unknown_id_raises(tmp_path):
    with pytest.raises(KeyError):
        Tracer(str(tmp_path / "t.db")).update({"trace_id": "nope"})
