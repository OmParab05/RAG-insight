"""Tests for the batch-run gold checks and summary maths (no models needed)."""
from scripts.run_batch import gold_checks, summarise

RETRIEVED = [
    {"rank": 1, "doc_id": "d1", "text": "The Broncos beat the Panthers."},
    {"rank": 2, "doc_id": "d7", "text": "Super Bowl 50 was held at Levi's Stadium."},
]


def test_gold_found_at_rank_two():
    chk = gold_checks(RETRIEVED, gold_doc_id="d7", answers=["Levi's Stadium"])
    assert chk == {"gold_hit": True, "gold_rank": 2, "answer_in_ctx": True}


def test_gold_missing_and_answer_absent():
    chk = gold_checks(RETRIEVED, gold_doc_id="d9", answers=["Santa Clara"])
    assert chk == {"gold_hit": False, "gold_rank": None, "answer_in_ctx": False}


def test_answer_match_is_case_insensitive():
    assert gold_checks(RETRIEVED, "d1", ["broncos"])["answer_in_ctx"] is True


def test_summarise_metrics():
    results = [
        {"gold_hit": True, "gold_rank": 1, "answer_in_ctx": True, "generate_ms": 100},
        {"gold_hit": True, "gold_rank": 2, "answer_in_ctx": False, "generate_ms": 300},
        {"gold_hit": False, "gold_rank": None, "answer_in_ctx": False, "generate_ms": 200},
        {"gold_hit": False, "gold_rank": None, "answer_in_ctx": False, "generate_ms": 200},
    ]
    s = summarise(results)
    assert s["recall_at_k"] == 0.5
    assert s["mrr"] == (1 + 0.5) / 4
    assert s["answer_in_ctx"] == 0.25
    assert s["avg_generate_ms"] == 200


def test_summarise_empty():
    assert summarise([])["n"] == 0
