"""Context sufficiency + answer-matching tests (pure Python, no models)."""
from raginsight.evaluation.sufficiency import score_sufficiency
from raginsight.evaluation.text import contains_answer, normalize_answer


def chunk(rank, doc_id, text):
    return {"rank": rank, "doc_id": doc_id, "text": text}


# ---------- answer normalisation ----------
def test_normalize_strips_case_punctuation_articles():
    assert normalize_answer("The Denver Broncos!") == "denver broncos"
    assert normalize_answer("Levi’s  Stadium") == "levi s stadium"     # curly apostrophe


def test_contains_answer_matches_whole_words_only():
    assert contains_answer("The Denver Broncos won.", ["denver broncos"])
    assert not contains_answer("The Denver Broncos won.", ["den"])
    assert contains_answer("They went 15–1 that year.", ["15–1"])


# ---------- the four sufficiency cases ----------
def test_sufficient_when_gold_chunk_has_answer():
    r = [chunk(1, "d2", "Super Bowl 50 was at Levi's Stadium."), chunk(2, "d9", "Other text.")]
    s = score_sufficiency(r, "d2", ["Levi's Stadium"])
    assert s["label"] == "sufficient" and s["score"] == 1.0 and s["gold_rank"] == 1


def test_gold_without_answer_points_to_chunking():
    r = [chunk(1, "d2", "First half of the passage, no answer here."), chunk(2, "d9", "Unrelated.")]
    s = score_sufficiency(r, "d2", ["Levi's Stadium"])
    assert s["label"] == "gold_without_answer" and s["score"] == 0.5
    assert s["gold_retrieved"] and not s["answer_in_gold_chunk"]


def test_answer_without_gold_is_only_partial():
    r = [chunk(1, "d7", "The Denver Broncos beat the Panthers."), chunk(2, "d8", "More.")]
    s = score_sufficiency(r, "d2", ["Denver Broncos"])
    assert s["label"] == "answer_without_gold" and s["score"] == 0.5
    assert s["answer_elsewhere"] and not s["gold_retrieved"]


def test_insufficient_when_nothing_relevant():
    r = [chunk(1, "d7", "Halftime show details."), chunk(2, "d8", "Ticket prices.")]
    s = score_sufficiency(r, "d2", ["1993"])
    assert s["label"] == "insufficient" and s["score"] == 0.0 and s["gold_rank"] is None


def test_gold_rank_is_best_rank_of_gold_chunks():
    r = [chunk(1, "d7", "x"), chunk(2, "d2", "no answer"), chunk(4, "d2", "answer is 1993")]
    s = score_sufficiency(r, "d2", ["1993"])
    assert s["gold_rank"] == 2 and s["label"] == "sufficient"


# ---------- missing labels ----------
def test_unknown_without_gold_labels():
    s = score_sufficiency([chunk(1, "d1", "text")])
    assert s["label"] == "unknown" and s["score"] is None


def test_gold_doc_only_falls_back_to_retrieval():
    assert score_sufficiency([chunk(1, "d1", "t")], "d1", [])["label"] == "sufficient"
    assert score_sufficiency([chunk(1, "d3", "t")], "d1", [])["label"] == "insufficient"
