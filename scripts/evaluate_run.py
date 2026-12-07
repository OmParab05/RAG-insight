"""Score every trace of a batch run and write the scores back into traces.db.

Currently computes: context sufficiency. (Relevance, faithfulness and the stage
diagnosis are added here in the next commits.)

Usage:  python -m scripts.evaluate_run --run_name baseline
        python -m scripts.evaluate_run --run_name sentence_retrieval_only
"""
import argparse
import sys
from collections import Counter

from raginsight.evaluation.sufficiency import score_sufficiency
from raginsight.tracer import Tracer

LABEL_ORDER = ["sufficient", "gold_without_answer", "answer_without_gold", "insufficient", "unknown"]


def latest_per_query(traces: list[dict]) -> list[dict]:
    """If a run name was reused, keep only the newest trace per query (traces arrive oldest first)."""
    latest = {}
    for t in traces:
        latest[t.get("query_id") or t["trace_id"]] = t
    return list(latest.values())


def evaluate_trace(trace: dict) -> dict:
    scores = trace.get("scores") or {}
    scores["sufficiency"] = score_sufficiency(
        trace["retrieved"], trace.get("gold_doc_id"), trace.get("gold_answers")
    )
    trace["scores"] = scores
    return trace


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", required=True)
    p.add_argument("--db", default="traces.db")
    args = p.parse_args()

    tracer = Tracer(args.db)
    traces = latest_per_query(tracer.by_run(args.run_name))
    if not traces:
        sys.exit(f"No traces found for run '{args.run_name}'.")

    for t in traces:
        tracer.update(evaluate_trace(t))

    suff = [t["scores"]["sufficiency"] for t in traces]
    counts = Counter(s["label"] for s in suff)
    scored = [s["score"] for s in suff if s["score"] is not None]

    print(f"\nRun '{args.run_name}': {len(traces)} traces scored\n")
    print("Context sufficiency")
    for label in LABEL_ORDER:
        if counts[label]:
            print(f"  {label:<22} {counts[label]:>3}  ({counts[label] / len(traces):.0%})")
    if scored:
        print(f"  {'mean score':<22} {sum(scored) / len(scored):.3f}")

    flagged = [t for t in traces if t["scores"]["sufficiency"]["label"] not in ("sufficient", "unknown")]
    if flagged:
        print("\nNot fully sufficient:")
        for t in flagged:
            print(f"  {t['scores']['sufficiency']['label']:<22} {t['question'][:70]}")


if __name__ == "__main__":
    main()
