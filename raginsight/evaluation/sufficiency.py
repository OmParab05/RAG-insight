"""Context sufficiency: does the retrieved context actually contain the answer?

Milestone 1 showed that a plain string match over the whole context overstates
sufficiency (98 % vs 84 % gold recall): short answers like team names also appear
in unrelated passages. So this metric separates four cases:

  label                 score  meaning
  sufficient            1.0    a retrieved chunk of the gold passage contains the answer
  gold_without_answer   0.5    gold passage retrieved, but not the chunk holding the answer
                               (points to chunking: the answer sits in an unretrieved chunk)
  answer_without_gold   0.5    answer string found only in non-gold chunks; may be
                               coincidental, to be confirmed later by NLI / LLM judge
  insufficient          0.0    neither the gold passage nor the answer was retrieved
  unknown               None   no gold labels for this query (e.g. ad-hoc questions)
"""
from .text import contains_answer

SCORES = {
    "sufficient": 1.0,
    "gold_without_answer": 0.5,
    "answer_without_gold": 0.5,
    "insufficient": 0.0,
    "unknown": None,
}


def score_sufficiency(retrieved: list[dict], gold_doc_id: str | None = None,
                      gold_answers: list[str] | None = None) -> dict:
    answers = gold_answers or []
    if not gold_doc_id and not answers:
        label = "unknown"
        return {"label": label, "score": SCORES[label], "gold_rank": None,
                "gold_retrieved": None, "answer_in_gold_chunk": None, "answer_elsewhere": None}

    gold_chunks = [c for c in retrieved if c["doc_id"] == gold_doc_id]
    other_chunks = [c for c in retrieved if c["doc_id"] != gold_doc_id]
    gold_rank = min((c["rank"] for c in gold_chunks), default=None)

    in_gold = any(contains_answer(c["text"], answers) for c in gold_chunks)
    elsewhere = any(contains_answer(c["text"], answers) for c in other_chunks)

    if not answers:                       # gold passage known, answer strings not
        label = "sufficient" if gold_chunks else "insufficient"
    elif in_gold:
        label = "sufficient"
    elif gold_chunks:
        label = "gold_without_answer"
    elif elsewhere:
        label = "answer_without_gold"
    else:
        label = "insufficient"

    return {
        "label": label,
        "score": SCORES[label],
        "gold_rank": gold_rank,
        "gold_retrieved": bool(gold_chunks),
        "answer_in_gold_chunk": in_gold,
        "answer_elsewhere": elsewhere,
    }
